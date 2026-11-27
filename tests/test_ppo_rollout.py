from dataclasses import replace
import numpy as np
import jax
import jax.numpy as jnp

from algorithms.rollout import repeat_step, batch_reset, robotaxi_step, collect_rollout
from algorithms.ppo import ActorCritic
from algorithms.normalization import RunningStats
from env.robotaxi import RobotaxiEnv, RobotaxiParams
from helpers import make_map, make_env


def synthetic_step(state, action):
    new = state + 1
    return new.astype(jnp.float32), new, new.astype(jnp.float32), new >= 2, jnp.asarray(False)


def test_repeat_preserves_terminal_and_discount():
    result = jax.jit(lambda s: repeat_step(synthetic_step, s, jnp.float32(0), jnp.array([0.]), 3, .729))(jnp.array(0))
    assert int(result.state) == 2
    assert int(result.steps) == 2
    assert bool(result.done) and not bool(result.truncated)
    np.testing.assert_allclose(result.reward, 1 + .9 * 2, rtol=1e-6)
    np.testing.assert_allclose(result.discount, .9 ** 2, rtol=1e-6)
    assert int(result.observation) == 2


def test_batched_resets_use_pool_without_touching_live():
    pool = jnp.array([10, 20, 30, 40])
    current = jnp.array([1, 2, 3])
    states, indices, _ = batch_reset(current, jnp.array([True, False, True]), pool, jax.random.PRNGKey(9))
    assert states[1] == 2
    assert states[0] == pool[indices[0]] and states[2] == pool[indices[2]]
    assert np.all((indices >= 0) & (indices < len(pool)))


def test_scan_preserves_terminal_observations_across_reset():
    def observe(state):
        return jnp.full((43,), state, dtype=jnp.float32)
    def step(state, action):
        new = state + 1
        return observe(new), new, jnp.float32(1), new >= 2, jnp.bool_(False)
    model = ActorCritic(jax.random.PRNGKey(0), hidden_width=16)
    states = jnp.array([0, 1], dtype=jnp.int32)
    obs = jax.vmap(observe)(states)
    pool = jnp.array([0, 0, 0], dtype=jnp.int32)
    run = jax.jit(lambda s, o, k: collect_rollout(step, observe, s, o, pool, k, model,
                      RunningStats.create(), 2, 3, .729))
    (final_states, _, _), data = run(states, obs, jax.random.PRNGKey(8))
    assert data['obs'].shape == (2, 2, 43)
    assert data['action'].shape == (2, 2, 2)
    np.testing.assert_array_equal(data['steps'][0], [2, 1])
    np.testing.assert_array_equal(data['terminal_obs'][0, :, 0], [2, 2])
    np.testing.assert_array_equal(data['raw_obs'][1, :, 0], [0, 0])
    np.testing.assert_array_equal(final_states, [0, 0])
    np.testing.assert_allclose(data['reward'][0], [1.9, 1.], rtol=1e-6)


def test_budgeted_rollout_exact_steps_and_padding():
    def observe(state): return jnp.full((43,), state, dtype=jnp.float32)
    def step(state, action):
        new = state + 1
        return observe(new), new, jnp.float32(1), new >= 2, jnp.bool_(False)
    model = ActorCritic(jax.random.PRNGKey(0), hidden_width=16)
    states = jnp.array([0, 1, 0], dtype=jnp.int32)
    obs = jax.vmap(observe)(states)
    pool = jnp.array([0], dtype=jnp.int32)
    run = jax.jit(lambda budget: collect_rollout(step, observe, states, obs, pool,
        jax.random.PRNGKey(8), model, RunningStats.create(), 4, 3, .729, remaining_budget=budget))
    for budget in (1, 2, 7, 13):
        (_, _, _), data = run(jnp.int32(budget))
        assert int(data['steps'].sum()) == budget
        np.testing.assert_array_equal(data['valid'], data['steps'] > 0)
        assert np.all(np.asarray(data['steps']) <= 3)


def test_real_vectorized_scan_timeout_reset():
    params = replace(RobotaxiParams(), max_episode_steps=1)
    _, initial = make_env(make_map(), params)
    states = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), initial)
    pool = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), initial)
    def observe(state):
        return RobotaxiEnv.get_observation(state, params)[0].as_vector()
    obs = jax.vmap(observe)(states)
    model = ActorCritic(jax.random.PRNGKey(1), hidden_width=16)
    run = jax.jit(lambda states, obs, key: collect_rollout(
        lambda state, action: robotaxi_step(state, action, params), observe,
        states, obs, pool, key, model, RunningStats.create(), 1, 3, .999))
    (reset, reset_obs, _), data = run(states, obs, jax.random.PRNGKey(2))
    assert data['done'].shape == (1, 2)
    assert np.all(data['done']) and np.all(data['truncated'])
    np.testing.assert_array_equal(data['steps'], [[1, 1]])
    np.testing.assert_array_equal(reset.time, [0, 0])
    np.testing.assert_allclose(reset_obs, obs, atol=1e-6)
    assert np.all(np.isfinite(data['terminal_obs']))


def test_real_timeout_returns_terminal_observation():
    params = replace(RobotaxiParams(), max_episode_steps=1)
    _, state = make_env(make_map(), params)
    obs, new_state, _, done, truncated = robotaxi_step(state, jnp.zeros(2), params)
    assert bool(done) and bool(truncated)
    assert obs.shape == (43,)
    result = repeat_step(lambda s, a: robotaxi_step(s, a, params), state, obs, jnp.zeros(2), 3, .999)
    assert int(result.steps) == 1 and bool(result.truncated)
    np.testing.assert_allclose(result.observation, obs, rtol=1e-6, atol=1e-6)
    assert int(new_state.time) == int(result.state.time) == 1
