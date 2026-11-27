"""Standalone CPU linear-regression experiment; never modifies PPO runs.

Compare synchronous logging to a bounded background sender with identical
synthetic data and optimizer updates. The experiment is diagnostic, not a PPO
benchmark. Usage: PYTHONPATH=src python scripts/mlflow_async_demo.py
"""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable

import numpy as np


class BackgroundMetrics:
    """Ordered bounded queue; surface sender failures and flush on close."""

    def __init__(self, write: Callable[[dict[str, float], int], None], capacity: int = 16):
        if capacity < 1:
            raise ValueError('capacity must be positive')
        self.write = write
        self.pending: queue.Queue = queue.Queue(maxsize=capacity)
        self.error: BaseException | None = None
        self.closed = False
        self.worker = threading.Thread(target=self._send, name='metrics-sender', daemon=True)
        self.worker.start()

    def _send(self):
        while True:
            item = self.pending.get()
            try:
                if item is None:
                    return
                if self.error is None:
                    try:
                        self.write(*item)
                    except Exception as exc:
                        self.error = exc
            finally:
                self.pending.task_done()

    def _check(self):
        if self.error is not None:
            raise RuntimeError('background metrics write failed') from self.error

    def log(self, values: dict[str, float], step: int):
        if self.closed:
            raise RuntimeError('sender is closed')
        self._check()
        self.pending.put((dict(values), int(step)))
        self._check()

    def close(self):
        if not self.closed:
            self.closed = True
            self.pending.put(None)
            self.pending.join()
            self.worker.join()
        self._check()


def train(write: Callable[[dict[str, float], int], None], *, asynchronous: bool, steps: int = 12):
    """Fit identical synthetic linear models, returning training and flush times."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1024, 8))
    y = x @ np.arange(8) + .1
    weights = np.zeros(8)
    sender = BackgroundMetrics(write) if asynchronous else None
    started = time.perf_counter()
    try:
        for step in range(steps):
            error = x @ weights - y
            loss = float(np.mean(error ** 2))
            weights -= .05 * (2 / len(x)) * (x.T @ error)
            metrics = {'demo/loss': loss, 'demo/weight_norm': float(np.linalg.norm(weights))}
            if sender is None:
                write(metrics, step)
            else:
                sender.log(metrics, step)
        train_seconds = time.perf_counter() - started
    finally:
        if sender is not None:
            sender.close()
    return {'weights': weights, 'train_seconds': train_seconds,
            'total_seconds': time.perf_counter() - started}


def main():
    import mlflow
    from mlflow.entities import Metric
    from mlflow.tracking import MlflowClient

    uri = 'http://127.0.0.1:5000'
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name('robotaxi-tracking-diagnostics')
    eid = experiment.experiment_id if experiment else client.create_experiment('robotaxi-tracking-diagnostics')
    for mode in ('sync', 'async'):
        run = client.create_run(eid, tags={'mlflow.runName': f'cpu-linear-{mode}'})
        rid = run.info.run_id
        def write(values, step):
            stamp = int(time.time() * 1000)
            batch = [Metric(k, v, stamp, step) for k, v in values.items()]
            client.log_batch(rid, metrics=batch)
        try:
            result = train(write, asynchronous=mode == 'async')
            client.set_terminated(rid, 'FINISHED')
        except Exception:
            client.set_terminated(rid, 'FAILED')
            raise
        histories = {k: client.get_metric_history(rid, k) for k in ('demo/loss', 'demo/weight_norm')}
        assert all(len(v) == 12 for v in histories.values()), 'missing stored metrics'
        print(mode, 'run', rid, 'training_seconds', result['train_seconds'],
              'including_flush_seconds', result['total_seconds'], 'stored', len(histories['demo/loss']), flush=True)


if __name__ == '__main__':
    main()
