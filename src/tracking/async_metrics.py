"""Bounded, ordered MLflow metric writer with explicit failure propagation.

Batches preserve each metric's original step and timestamp. flush/close wait for
all enqueued writes; a failed write makes the writer fail closed. This module
uses MlflowClient with an explicit run ID, not thread-local active-run state.
"""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import Mapping

from mlflow.entities import Metric


class AsyncMetrics:
    def __init__(self, client, run_id: str, *, capacity: int = 64, max_batch_metrics: int = 1000):
        if capacity <= 0 or max_batch_metrics <= 0:
            raise ValueError('capacity and max_batch_metrics must be positive')
        self.client = client
        self.run_id = run_id
        self.max_batch_metrics = max_batch_metrics
        self.queue = queue.Queue(maxsize=capacity)
        self.failure = None
        self.closed = False
        self.thread = threading.Thread(target=self._worker, name='mlflow-metrics', daemon=True)
        self.thread.start()

    def _check(self):
        if self.failure is not None:
            raise RuntimeError('asynchronous MLflow metric write failed') from self.failure

    def log(self, metrics: Mapping[str, float], step: int):
        if self.closed:
            raise RuntimeError('asynchronous MLflow metric writer is closed')
        self._check()
        values = dict(metrics)
        self.queue.put((values, int(step), int(time.time() * 1000)))
        self._check()

    def _worker(self):
        while True:
            item = self.queue.get()
            items = [item]
            try:
                if item is None:
                    return
                # Drain already queued updates without waiting. Keep each queue
                # item atomic and stay within MLflow's metric-per-batch limit.
                count = len(item[0])
                while count < self.max_batch_metrics:
                    try:
                        next_item = self.queue.get_nowait()
                    except queue.Empty:
                        break
                    items.append(next_item)
                    if next_item is None:
                        break
                    count += len(next_item[0])
                if self.failure is None:
                    metrics = [Metric(key, float(value), timestamp, step)
                               for batch in items if batch is not None
                               for values, step, timestamp in [batch]
                               for key, value in values.items()]
                    # A single input item may exceed the server limit.
                    for start in range(0, len(metrics), self.max_batch_metrics):
                        self.client.log_batch(self.run_id, metrics=metrics[start:start + self.max_batch_metrics])
                if items[-1] is None:
                    return
            except Exception as exc:
                self.failure = exc
                if items[-1] is None:
                    return
            finally:
                for _ in items:
                    self.queue.task_done()

    def flush(self):
        self.queue.join()
        self._check()

    def close(self):
        if not self.closed:
            self.closed = True
            self.queue.put(None)
            self.queue.join()
            self.thread.join()
        self._check()
