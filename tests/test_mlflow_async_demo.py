import time
import numpy as np
import pytest
from scripts.mlflow_async_demo import BackgroundMetrics, train


def test_background_preserves_all_metrics_and_training_result():
    sync, async_rows = [], []
    first = train(lambda values, step: sync.append((step, values)), asynchronous=False, steps=8)
    second = train(lambda values, step: async_rows.append((step, values)), asynchronous=True, steps=8)
    np.testing.assert_array_equal(first['weights'], second['weights'])
    assert sync == async_rows
    assert [step for step, _ in async_rows] == list(range(8))


def test_background_propagates_writer_error_and_closes():
    def fail(values, step):
        raise ValueError('server unavailable')
    sender = BackgroundMetrics(fail, capacity=1)
    try:
        sender.log({'loss': 1.}, 0)
    except RuntimeError:
        pass
    with pytest.raises(RuntimeError, match='background metrics write failed'):
        sender.close()
    assert not sender.worker.is_alive()


def test_background_returns_before_slow_writes_but_flush_waits():
    def slow(values, step): time.sleep(.05)
    result = train(slow, asynchronous=True, steps=4)
    assert result['total_seconds'] >= .18
    assert result['train_seconds'] < result['total_seconds'] - .1
