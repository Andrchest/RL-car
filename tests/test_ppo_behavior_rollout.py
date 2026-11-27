import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from algorithms.behavior_rollout import trace_episode
from env.maps.generator import generate_map
from env.robotaxi import RobotaxiEnv, RobotaxiParams


def test_behavior_trace_stops_at_terminal_and_repeats_action():
    params = RobotaxiParams(max_episode_steps=5, max_episode_time=5 / 60)
    _, state = RobotaxiEnv.init_params(None, generate_map(seed=12, difficulty=0), params=params)
    policy = lambda obs: jnp.array([obs[32], .2])
    end, trace = eqx.filter_jit(trace_episode)(policy, state, params)
    assert int(end.time) == 5
    np.testing.assert_allclose(np.asarray(trace['throttle'][:3]), float(trace['throttle'][0]))
    assert len(trace['contact_count']) == 5
    assert np.isfinite(np.asarray(trace['contact_impulse'])).all()
