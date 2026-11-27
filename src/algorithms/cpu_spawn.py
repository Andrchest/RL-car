"""Constrain spawned map-generation children to CPU before Python imports main.

Spawn imports the parent's main module before invoking its target. Setting JAX
configuration inside the target is therefore too late if main initializes JAX.
"""
from contextlib import contextmanager
import os
import threading

_lock = threading.Lock()


@contextmanager
def cpu_child_environment():
    with _lock:
        names = ('JAX_PLATFORMS', 'CUDA_VISIBLE_DEVICES')
        old = {name: os.environ.get(name) for name in names}
        try:
            os.environ['JAX_PLATFORMS'] = 'cpu'
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            yield
        finally:
            for name, value in old.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
