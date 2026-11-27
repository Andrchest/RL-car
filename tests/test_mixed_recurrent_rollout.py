from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from algorithms.mixed_curriculum import initial_mixed_curriculum
from algorithms.mixed_recurrent_rollout import collect_mixed_recurrent_rollout
from algorithms.normalization import RunningStats
from algorithms.recurrent_ppo import RecurrentActorCritic


class ToyState(NamedTuple):
    t: jax.Array
    goal_reached: jax.Array
    episode_return: jax.Array
    collision_count: jax.Array
    sim_time: jax.Array


def test_clean_curriculum_excludes_contacted_goal_and_timeout():
    def observe(wrapped):
        return jnp.full((43,), wrapped[0].t, dtype=jnp.float32)
    def step(wrapped, action, level):
        s, seed = wrapped
        # Two goals (one contacted), then a clean timeout.
        result = ToyState(s.t + 1, seed != 2, s.episode_return, s.collision_count, s.t + 1)
        return observe((result, seed)), (result, seed), jnp.float32(0), jnp.bool_(True), seed == 2
    s = ToyState(jnp.zeros(3), jnp.zeros(3, bool), jnp.zeros(3), jnp.array([0, 1, 0]), jnp.zeros(3))
    states = (s, jnp.arange(3))
    pool = (jax.tree_util.tree_map(lambda x: x[:1], s), jnp.array([0]))
    model = RecurrentActorCritic(jax.random.PRNGKey(0), hidden_size=8)
    carry, data = collect_mixed_recurrent_rollout(step, observe, states, jax.vmap(observe)(states),
        model.initial_state((3,)), jnp.ones(3, bool), jnp.zeros(3, jnp.int32), initial_mixed_curriculum(),
        pool, jnp.zeros(5, jnp.int32), jnp.ones(5, jnp.int32), jax.random.PRNGKey(1), model,
        RunningStats.create(), 1, 1, .99, clean_success=True)
    np.testing.assert_array_equal(data['episode_clean_goal'][0], [True, False, False])
    assert int(carry[5].episodes[0]) == 3
    assert float(carry[5].ema[0]) == pytest.approx(.99 ** 2)


def test_mixed_reset_per_lane_levels_and_continuation():
    def observe(wrapped):
        return jnp.full((43,), wrapped[0].t, dtype=jnp.float32)
    def step(wrapped, action, level):
        s, seed = wrapped
        t = s.t + 1
        done = t >= 3
        new = ToyState(t, done, s.episode_return + level + 1, s.collision_count, t)
        return observe((new, seed)), (new, seed), jnp.asarray(level + 1, jnp.float32), done, jnp.bool_(False)
    pool_states = ToyState(jnp.zeros(8), jnp.zeros(8, bool), jnp.zeros(8), jnp.zeros(8), jnp.zeros(8))
    pool = (pool_states, jnp.arange(8, dtype=jnp.int32) + 10)
    offsets = jnp.array([0, 2, 5, 6, 7], jnp.int32)
    lengths = jnp.array([2, 3, 1, 1, 1], jnp.int32)
    states = (ToyState(jnp.array([2., 0.]), jnp.zeros(2, bool), jnp.zeros(2), jnp.zeros(2), jnp.zeros(2)),
              jnp.array([42, 43], jnp.int32))
    model = RecurrentActorCritic(jax.random.PRNGKey(0), hidden_size=8)
    curriculum = initial_mixed_curriculum()._replace(highest_unlocked=jnp.int32(1),
        probabilities=jnp.array([0., 1., 0., 0., 0.]))
    args = (step, observe, states, jax.vmap(observe)(states), model.initial_state((2,)),
            jnp.zeros(2, bool), jnp.array([0, 1], jnp.int32), curriculum,
            pool, offsets, lengths, jax.random.PRNGKey(1), model, RunningStats.create(), 2, 1, .99)
    carry, data = collect_mixed_recurrent_rollout(*args)
    assert bool(data['done'][0, 0]) and not bool(data['done'][0, 1])
    np.testing.assert_array_equal(data['level'][0], [0, 1])
    np.testing.assert_array_equal(data['level'][1], [1, 1])
    np.testing.assert_array_equal(data['reward'][0], [1, 2])
    assert int(data['episode_map_index'][0, 0]) == 42
    assert bool(data['episode_starts'][1, 0]) and not bool(data['episode_starts'][1, 1])
    np.testing.assert_allclose(data['memory_h'][1, 0], 0.)
    assert np.any(np.abs(np.asarray(data['memory_h'][1, 1])) > 1e-7)
    assert int(carry[4][0]) == 1
    assert 12 <= int(carry[0][1][0]) <= 14
    assert float(data['terminal_obs'][0, 0, 0]) == 3
    assert int(carry[5].episodes[0]) == 1
    # Continue the same live lanes through a new rollout without global reset.
    next_carry, next_data = collect_mixed_recurrent_rollout(
        step, observe, *carry[:6], pool, offsets, lengths,
        carry[6], model, RunningStats.create(), 1, 1, .99)
    np.testing.assert_array_equal(next_data['level'][0], [1, 1])
    assert not bool(next_data['episode_starts'][0, 0])
    assert bool(next_data['done'][0, 1])
    assert int(next_carry[5].episodes[1]) == 1
