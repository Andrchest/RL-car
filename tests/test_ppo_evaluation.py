from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
from algorithms.evaluation import evaluate
from env.robotaxi import RobotaxiParams
from helpers import make_map, make_env


def test_deterministic_evaluation_keeps_timeout_and_real_return():
    params = replace(RobotaxiParams(), max_episode_steps=1)
    _, state = make_env(make_map(), params)
    states = jax.tree_util.tree_map(lambda a: jnp.stack([a, a]), state)
    policy = lambda obs: jnp.zeros((2,), dtype=jnp.float32)
    result = jax.jit(lambda states: evaluate(policy, states, params))(states)
    np.testing.assert_array_equal(result['steps'], [1, 1])
    assert np.all(result['completed']) and not np.any(result['goal_reached'])
    assert np.isnan(result['time_to_goal']).all()
    np.testing.assert_allclose(result['mean_speed'], 0., atol=1e-6)
    np.testing.assert_allclose(result['episode_return'], -2 / 60, atol=1e-5)
