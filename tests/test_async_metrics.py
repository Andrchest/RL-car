import threading
import time
import pytest
from tracking.async_metrics import AsyncMetrics


class Client:
    def __init__(self): self.batches = []
    def log_batch(self, run_id, metrics): self.batches.append((run_id, list(metrics)))


def test_all_steps_and_values_saved_in_order_and_flush():
    client = Client()
    writer = AsyncMetrics(client, 'run-1', capacity=2, max_batch_metrics=3)
    for step in range(10):
        writer.log({'loss': float(step), 'speed': 2.}, step)
    writer.close()
    rows = [(run, m.key, m.value, m.step) for run, batch in client.batches for m in batch]
    assert [(step, val) for _, key, val, step in rows if key == 'loss'] == [(i, float(i)) for i in range(10)]
    assert len(rows) == 20 and all(run == 'run-1' for run, *_ in rows)
    assert all(len(batch) <= 3 for _, batch in client.batches)
    with pytest.raises(RuntimeError, match='closed'):
        writer.log({'loss': 1.}, 11)


def test_send_failure_surfaces_at_flush_and_close():
    class Failing:
        def log_batch(self, run_id, metrics): raise OSError('unavailable')
    writer = AsyncMetrics(Failing(), 'run')
    writer.log({'a': 1.}, 1)
    with pytest.raises(RuntimeError, match='write failed'):
        writer.flush()
    with pytest.raises(RuntimeError, match='write failed'):
        writer.close()
    assert not writer.thread.is_alive()


def test_flush_waits_for_inflight_network():
    started, release = threading.Event(), threading.Event()
    class Delayed:
        def log_batch(self, run_id, metrics):
            started.set()
            assert release.wait(3)
    writer = AsyncMetrics(Delayed(), 'run')
    writer.log({'x': 1.}, 1)
    assert started.wait(2)
    done = threading.Event()
    waiter = threading.Thread(target=lambda: (writer.flush(), done.set()))
    waiter.start()
    assert not done.wait(.05)
    release.set()
    assert done.wait(2)
    waiter.join()
    writer.close()
