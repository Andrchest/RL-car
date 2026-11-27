"""Minimal importable policy used by ``scripts/mlflow_smoke.py``.

Why this file exists: MLflow pickles the pyfunc wrapper with ``cloudpickle``, and
the ``forward`` callable is stored *by reference* to its defining module.
Anything defined in ``__main__`` (i.e. inside a script run as
``python scripts/foo.py``) is pickled by value and breaks when the model is
loaded in another process.  Keep every policy class and every ``forward`` you
log here or in ``src/algorithms/``.

A real Stage 2 policy replaces this: the only requirements are ``eqx.Module``
(a pytree, so ``eqx.tree_serialise_leaves`` works) and a
``forward(module, batch) -> (n, 2)`` function.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

OBS_SIZE = 43


class TinyPolicy(eqx.Module):
    """Linear observation -> (throttle, steering) map."""

    w: jnp.ndarray

    def __init__(self, key, obs_size: int = OBS_SIZE):
        self.w = 0.05 * jax.random.uniform(key, (obs_size, 2), minval=-1.0, maxval=1.0)

    def __call__(self, obs: jnp.ndarray) -> jnp.ndarray:
        return jnp.tanh(self.w.T @ obs)


def forward(module, batch) -> np.ndarray:
    """``(n, obs_size) -> (n, 2)`` NumPy in / NumPy out (the pyfunc contract)."""
    rows = [np.asarray(module(jnp.asarray(row, dtype=jnp.float32))) for row in np.asarray(batch)]
    return np.stack(rows)
