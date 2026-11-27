import sys
from pathlib import Path
import jax
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ppo_random_baseline import random_evaluate
from algorithms.map_pool import build_pool
from env.robotaxi import RobotaxiParams


def test_random_baseline_reproducible_on_fixed_seed():
    params = RobotaxiParams(max_episode_steps=6, max_episode_time=.1)
    states = build_pool([0], [200000], params, split='test').states
    keys = jax.random.split(jax.random.PRNGKey(12345), 1)
    first = random_evaluate(states, keys, params)
    second = random_evaluate(states, keys, params)
    for name in first:
        np.testing.assert_equal(np.asarray(first[name]), np.asarray(second[name]))
    assert bool(first['completed'][0])
