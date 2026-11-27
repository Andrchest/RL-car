import numpy as np
import jax
import jax.numpy as jnp
from algorithms.normalization import RunningStats, update_stats, normalize


def test_running_stats_batches_match_combined():
    data = jnp.arange(129, dtype=jnp.float32).reshape(3, 43)
    initial = RunningStats.create(43)
    a, _ = update_stats(initial, data[:1])
    a, _ = update_stats(a, data[1:])
    b, _ = update_stats(initial, data)
    np.testing.assert_allclose(a.mean, b.mean, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(a.m2, b.m2, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(normalize(a, data)[0], normalize(b, data)[0], rtol=1e-6, atol=1e-5)


def test_nonfinite_not_silently_absorbed():
    initial = RunningStats.create(43)
    observations = jnp.zeros((2, 43)).at[0, 39].set(jnp.nan)
    stats, bad = update_stats(initial, observations)
    assert int(bad) == 1
    assert int(stats.count) == 0
    output, metrics = normalize(stats, observations)
    assert int(metrics['nonfinite_count']) == 1
    assert not np.isfinite(np.asarray(output)[0, 39])


def test_masked_stats_ignore_padding_and_preserve_empty():
    stats = RunningStats.create(43)
    observations = jnp.stack([jnp.ones(43), jnp.full(43, jnp.nan)])
    updated, bad = update_stats(stats, observations, jnp.array([True, False]))
    assert int(bad) == 0 and int(updated.count) == 1
    np.testing.assert_allclose(updated.mean, np.ones(43))
    unchanged, bad = update_stats(updated, observations, jnp.array([False, False]))
    assert int(bad) == 0 and int(unchanged.count) == 1
    np.testing.assert_allclose(unchanged.mean, updated.mean)


def test_normalization_jit_and_clipping():
    stats = RunningStats.create(43)
    x = jnp.full((2, 43), 100., jnp.float32)
    output, metrics = jax.jit(normalize)(stats, x)
    assert output.dtype == jnp.float32
    assert np.max(np.abs(output)) <= 10
    assert float(metrics['clip_fraction']) == 1
