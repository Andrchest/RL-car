import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from algorithms.cpu_spawn import cpu_child_environment


def _environment():
    import jax
    return os.environ.get('JAX_PLATFORMS'), os.environ.get('CUDA_VISIBLE_DEVICES'), jax.default_backend()


def test_spawned_pool_inherits_cpu_only_and_parent_environment_restored(monkeypatch):
    monkeypatch.setenv('JAX_PLATFORMS', 'original-value')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'original-gpu')
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        with cpu_child_environment():
            future = pool.submit(_environment)
        assert future.result(timeout=30) == ('cpu', '', 'cpu')
    assert os.environ['JAX_PLATFORMS'] == 'original-value'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'original-gpu'


def test_environment_restored_on_error(monkeypatch):
    monkeypatch.delenv('JAX_PLATFORMS', raising=False)
    try:
        with cpu_child_environment():
            raise RuntimeError('boom')
    except RuntimeError:
        pass
    assert 'JAX_PLATFORMS' not in os.environ
