"""Batched running observation moments, independent of the environment.

Nonfinite inputs are reported and never merged into moments. Normalization
preserves nonfinite inputs, so the training loop can stop rather than silently
inventing an observation.
"""
from __future__ import annotations
import equinox as eqx
import jax
import jax.numpy as jnp


class RunningStats(eqx.Module):
    count: jax.Array
    mean: jax.Array
    m2: jax.Array

    @classmethod
    def create(cls, size=43):
        return cls(count=jnp.asarray(0, jnp.int32), mean=jnp.zeros(size, jnp.float32),
                   m2=jnp.zeros(size, jnp.float32))


def update_stats(stats, observations, mask=None):
    x = jnp.asarray(observations, jnp.float32).reshape(-1, stats.mean.shape[0])
    valid = jnp.ones((x.shape[0],), dtype=jnp.bool_) if mask is None else jnp.asarray(mask, jnp.bool_).reshape(-1)
    bad = jnp.sum((~jnp.isfinite(x)) & valid[:, None])
    n = jnp.sum(valid).astype(jnp.int32)
    clean = jnp.where(valid[:, None], x, 0.)
    batch_mean = jnp.sum(clean, axis=0) / jnp.maximum(n, 1)
    batch_m2 = jnp.sum(jnp.where(valid[:, None], jnp.square(x - batch_mean), 0.), axis=0)
    total = stats.count + n
    delta = batch_mean - stats.mean
    denominator = jnp.maximum(total, 1).astype(jnp.float32)
    mean = stats.mean + delta * n / denominator
    m2 = stats.m2 + batch_m2 + jnp.square(delta) * stats.count * n / denominator
    accept = (bad == 0) & (n > 0)
    result = RunningStats(count=jnp.where(accept, total, stats.count),
                          mean=jnp.where(accept, mean, stats.mean),
                          m2=jnp.where(accept, m2, stats.m2))
    return result, bad


def normalize(stats, observations, clip=10.0, epsilon=1e-8):
    x = jnp.asarray(observations, jnp.float32)
    variance = jnp.where(stats.count > 1, stats.m2 / jnp.maximum(stats.count, 1),
                         jnp.ones_like(stats.mean))
    raw = (x - stats.mean) * jax.lax.rsqrt(variance + epsilon)
    normalized = jnp.clip(raw, -clip, clip)
    finite = jnp.isfinite(raw)
    wheel = jnp.abs(x[..., 39:43]).reshape(-1)
    return normalized, {'nonfinite_count': jnp.sum(~jnp.isfinite(x)),
                        'clip_fraction': jnp.mean((jnp.abs(raw) > clip).astype(jnp.float32)),
                        'max_abs_normalized': jnp.max(jnp.where(finite, jnp.abs(normalized), 0)),
                        'wheel_omega_abs_p95': jnp.percentile(wheel, 95),
                        'wheel_omega_abs_max': jnp.max(wheel)}
