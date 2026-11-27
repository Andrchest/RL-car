import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import optax
import pytest
from algorithms.ppo import ActorCritic
from algorithms.normalization import RunningStats, update_stats
from algorithms.checkpoint import save_checkpoint, load_checkpoint


def test_adaptive_large_counters_and_streak_roundtrip(tmp_path):
    state = (np.asarray(3_000_000_000, np.int64), np.asarray([3, 1, 0, 0], np.int64))
    path = tmp_path / 'adaptive.eqx'
    save_checkpoint(path, state, {'checkpoint_state_version': 3})
    restored, _ = load_checkpoint(path, state)
    assert int(restored[0]) == 3_000_000_000
    np.testing.assert_array_equal(restored[1], [3, 1, 0, 0])


def test_full_checkpoint_roundtrip_and_resume(tmp_path):
    model = ActorCritic(jax.random.PRNGKey(1), hidden_width=16)
    optimizer = optax.adam(1e-3)
    params = eqx.filter(model, eqx.is_inexact_array)
    opt = optimizer.init(params)
    grads = jax.tree_util.tree_map(jnp.ones_like, params)
    updates, opt = optimizer.update(grads, opt, params)
    model = eqx.apply_updates(model, updates)
    normalizer, _ = update_stats(RunningStats.create(), jnp.ones((3, 43)))
    state = (model, opt, normalizer, jax.random.PRNGKey(5), jnp.int32(8), jnp.array([1., 2.]))
    config = {'hidden_width': 16, 'num_envs': 2}
    path = tmp_path / 'checkpoint.bin'
    save_checkpoint(path, state, config)
    restored, metadata = load_checkpoint(path, state, expected_config=config)
    assert metadata == config
    for a, b in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(restored)):
        if eqx.is_array(a): np.testing.assert_array_equal(a, b)
    next_a, _ = optimizer.update(grads, state[1], eqx.filter(state[0], eqx.is_inexact_array))
    next_b, _ = optimizer.update(grads, restored[1], eqx.filter(restored[0], eqx.is_inexact_array))
    for a, b in zip(jax.tree_util.tree_leaves(next_a), jax.tree_util.tree_leaves(next_b)):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match='configuration'):
        load_checkpoint(path, state, expected_config={'hidden_width': 256})
    path.write_bytes(b'broken')
    with pytest.raises(ValueError, match='not an IAEML'):
        load_checkpoint(path, state)
