import jax
import jax.numpy as jnp
import numpy as np
import pytest

from algorithms.mixed_curriculum import initial_mixed_curriculum, update_mixed_curriculum, softmax_level_probabilities


def test_softmax_probabilities_are_smooth_masked_and_have_floors():
    ema = jnp.array([.9702, .9945, .9427, .9350, .9239])
    probabilities = jax.jit(softmax_level_probabilities)(ema, jnp.int32(4))
    logits = (1 - np.asarray(ema)) / .03
    weights = np.exp(logits - logits.max()); weights /= weights.sum()
    np.testing.assert_allclose(probabilities, .05 + .75 * weights, rtol=1e-6)
    assert np.all(np.asarray(probabilities) >= .05)
    partially_open = jax.jit(softmax_level_probabilities)(ema, jnp.int32(2))
    np.testing.assert_allclose(partially_open[3:], 0.)
    assert float(partially_open.sum()) == pytest.approx(1.)
    np.testing.assert_allclose(softmax_level_probabilities(ema, jnp.int32(0)), [1, 0, 0, 0, 0])


def test_softmax_update_unlocks_and_keeps_legacy_mode_unchanged():
    s = initial_mixed_curriculum()
    update = jax.jit(lambda s, d, l, g: update_mixed_curriculum(s, d, l, g, softmax_sampling=True))
    s = update(s, jnp.ones(512, bool), jnp.zeros(512, jnp.int32), jnp.ones(512, bool))
    assert int(s.highest_unlocked) == 1
    np.testing.assert_allclose(s.probabilities, softmax_level_probabilities(s.ema, s.highest_unlocked))
    assert float(s.probabilities[0]) >= .05
    assert float(s.probabilities[1]) > .05



def test_first_episode_initializes_ema_then_applies_decay():
    state = initial_mixed_curriculum()
    update = jax.jit(update_mixed_curriculum)
    state = update(state, jnp.array([True, True]), jnp.array([0, 0]), jnp.array([False, True]))
    assert int(state.episodes[0]) == 2
    assert float(state.ema[0]) == pytest.approx(.01)
    np.testing.assert_allclose(state.probabilities, [1, 0, 0, 0, 0])


def test_unlock_only_at_group_boundary_and_boost_failure_without_relocking():
    state = initial_mixed_curriculum()
    update = jax.jit(update_mixed_curriculum)
    state = update(state, jnp.ones(511, bool), jnp.zeros(511, jnp.int32), jnp.ones(511, bool))
    assert int(state.highest_unlocked) == 0
    state = update(state, jnp.ones(1, bool), jnp.zeros(1, jnp.int32), jnp.ones(1, bool))
    assert int(state.highest_unlocked) == 1
    np.testing.assert_allclose(state.probabilities, [.05, .95, 0, 0, 0], rtol=1e-5)
    # Old L0 fails; the current level has not completed the 100 episodes required to unlock.
    state = update(state, jnp.ones(512, bool), jnp.zeros(512, jnp.int32), jnp.zeros(512, bool))
    assert int(state.highest_unlocked) == 1
    deficit = max(0., (.85 - float(state.ema[0])) / .85)
    assert float(state.probabilities[0]) == pytest.approx(.05 + .95 * deficit / (1 + deficit))
    assert float(state.probabilities[1]) == pytest.approx(.95 / (1 + deficit))
    assert float(state.probabilities.sum()) == pytest.approx(1.)
    state = update(state, jnp.ones(512, bool), jnp.ones(512, jnp.int32), jnp.ones(512, bool))
    assert int(state.highest_unlocked) == 2
    assert np.all(np.asarray(state.probabilities[:2]) >= .05 - 1e-6)
    np.testing.assert_array_equal(state.probabilities[3:], [0, 0])


def test_high_ema_does_not_unlock_with_fewer_than_100_level_episodes():
    state = initial_mixed_curriculum()._replace(
        highest_unlocked=jnp.int32(1), probabilities=jnp.array([.05, .95, 0., 0., 0.]))
    levels = jnp.concatenate([jnp.ones(99, jnp.int32), jnp.zeros(413, jnp.int32)])
    state = jax.jit(update_mixed_curriculum)(state, jnp.ones(512, bool), levels, jnp.ones(512, bool))
    assert int(state.episodes[1]) == 99
    assert float(state.ema[1]) == pytest.approx(1.)
    assert int(state.highest_unlocked) == 1
    state = jax.jit(update_mixed_curriculum)(state, jnp.ones(512, bool),
        jnp.ones(512, jnp.int32), jnp.ones(512, bool))
    assert int(state.highest_unlocked) == 2


def test_crossing_multiple_groups_and_simultaneous_lane_order():
    state = initial_mixed_curriculum()
    update = jax.jit(update_mixed_curriculum)
    state = update(state, jnp.ones(1025, bool), jnp.zeros(1025, jnp.int32), jnp.ones(1025, bool))
    assert int(state.completed_total) == 1025
    assert int(state.recalculations) == 2
    assert int(state.highest_unlocked) == 1
