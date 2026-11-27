"""Importable deterministic PPO inference model for the MLflow pyfunc wrapper."""
from __future__ import annotations
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from .normalization import normalize


class InferencePolicy(eqx.Module):
    actor: eqx.nn.MLP
    normalizer: object
    clip: float = eqx.field(static=True)

    def __init__(self, actor, normalizer, clip=10.0):
        self.actor = actor
        self.normalizer = normalizer
        self.clip = clip

    def __call__(self, observation):
        normalized, _ = normalize(self.normalizer, observation, clip=self.clip)
        return jnp.tanh(self.actor(normalized))


def forward(module, batch):
    """MLflow pyfunc contract: float32 (N,43) observations -> (N,2)."""
    data = np.asarray(batch, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] != 43:
        raise ValueError('expected observation batch shape (N, 43)')
    if not np.isfinite(data).all():
        raise ValueError('nonfinite observation supplied to inference')
    return np.asarray(jax.vmap(module)(jnp.asarray(data)), dtype=np.float32)
