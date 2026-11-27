"""Environment API tests (spec section 15.2-15.4, 17)."""

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from env.maps.schema import Obstacle
from env.robotaxi import DONE_GOAL, DONE_RUNNING, DONE_TIMEOUT, RobotaxiEnv, RobotaxiParams

from helpers import Rollout, act, make_env, make_map

DT = 1.0 / 60.0

REQUIRED_INFO_KEYS = {
    "reward", "reward_terms", "done_reason", "truncated", "goal_reached",
    "min_goal_distance", "goal_distance", "goal_position", "goal_radius",
    "x", "y", "heading", "speed", "v_long", "v_lat", "yaw_rate",
    "acc_long", "acc_lat", "steering_angle", "wheel_steering_angles",
    "wheel_omega", "wheel_rotation", "wheel_slip_ratio", "wheel_slip_angle",
    "wheel_forces", "tire_saturation", "lidar_distance", "lidar_directions",
    "collision_count", "last_collision_impulse", "contact_count",
    "penetration", "time", "sim_time", "episode_return",
}


def _one_step(params, state, action=(0.0, 0.0)):
    return RobotaxiEnv.step(None, state, act(*action), params)


# --------------------------------------------------------------------------- #
# API contract
# --------------------------------------------------------------------------- #
def test_step_return_contract():
    params, state = make_env(make_map())
    obs, new_state, reward, done, info = _one_step(params, state, (0.5, 0.0))
    assert obs.as_vector().shape == (43,)
    assert obs.as_vector().dtype == jnp.float32
    assert jnp.asarray(reward).shape == ()
    assert jnp.asarray(done).dtype == jnp.bool_
    assert isinstance(info, dict)
    assert REQUIRED_INFO_KEYS <= set(info)
    assert float(new_state.vehicle.x) > float(state.vehicle.x)   # action applied
    assert float(new_state.time) == 1.0


def test_observation_size_matches_the_parameter_object():
    params, _ = make_env(make_map())
    assert RobotaxiEnv.observation_size(params) == params.observation.size == 43


def test_reset_returns_the_initial_state():
    params, state = make_env(make_map())
    obs, reset_state = RobotaxiEnv.reset(None, params, state)
    assert obs.as_vector().shape == (43,)
    assert float(reset_state.time) == 0.0
    assert jnp.allclose(reset_state.vehicle.position, state.vehicle.position)
    # resetting twice gives bit-identical observations
    obs2, _ = RobotaxiEnv.reset(jax.random.PRNGKey(1), params, state)
    assert np.array_equal(np.asarray(obs.as_vector()), np.asarray(obs2.as_vector()))


def test_reset_without_init_state_is_an_error():
    params, _ = make_env(make_map())
    with pytest.raises(ValueError):
        RobotaxiEnv.reset(None, params, None)


def test_initial_speed_is_applied():
    params, state = make_env(make_map(), initial_speed=7.5)
    assert float(state.vehicle.v_long) == pytest.approx(7.5, rel=1e-6)
    obs, _ = RobotaxiEnv.get_observation(state, params)
    assert float(obs.as_vector()[35]) == pytest.approx(7.5 / 15.0, abs=1e-5)


def test_map_is_part_of_the_state_not_the_params():
    params, state = make_env(make_map(goal=(40.0, 20.0)))
    _, other = make_env(make_map(goal=(60.0, 60.0)))
    assert float(state.map.goal_position[0]) == 40.0
    assert float(other.map.goal_position[0]) == 60.0
    # stepping a state does not need the map in the params
    obs, new_state, *_ = _one_step(params, state)
    assert float(new_state.map.goal_position[0]) == 40.0


# --------------------------------------------------------------------------- #
# Termination semantics
# --------------------------------------------------------------------------- #
def test_goal_terminates_the_episode_with_a_bonus():
    params, state = make_env(make_map(goal=(40.0, 20.0)))
    roll = Rollout(params, state).step(act(0.6, 0.0), n=600)
    assert roll.done
    assert int(roll.info["done_reason"]) == DONE_GOAL
    assert bool(roll.info["truncated"]) is False
    assert bool(roll.info["goal_reached"]) is True
    terms = roll.info["reward_terms"]
    assert float(terms["goal_bonus"]) == 100.0
    assert float(roll.rewards[-1]) == pytest.approx(sum(float(v) for v in terms.values()))


def test_timeout_is_a_truncation_without_a_bonus():
    params, state = make_env(make_map(), params=RobotaxiParams(max_episode_steps=10))
    roll = Rollout(params, state).step(act(0.2, 0.0), n=40)
    assert len(roll.rewards) == 10
    assert roll.done
    assert int(roll.info["done_reason"]) == DONE_TIMEOUT
    assert bool(roll.info["truncated"]) is True
    assert bool(roll.info["goal_reached"]) is False
    assert max(roll.rewards) < 0.0            # no completion bonus
    time_terms = sum(float(info["reward_terms"]["time"]) for info in roll.infos)
    assert time_terms == pytest.approx(-2.0 * 10 * DT, abs=1e-5)


def test_episode_time_limit_truncates():
    params, state = make_env(make_map(), params=RobotaxiParams(max_episode_time=0.05))
    roll = Rollout(params, state).step(act(0.2, 0.0), n=40)
    assert roll.done
    assert int(roll.info["done_reason"]) == DONE_TIMEOUT
    assert float(roll.info["sim_time"]) == pytest.approx(3 * DT, abs=1e-6)


def test_state_is_frozen_and_reward_is_zero_after_done():
    params, state = make_env(make_map(goal=(40.0, 20.0)))
    roll = Rollout(params, state).step(act(0.6, 0.0), n=600)
    assert roll.done
    frozen_at = np.asarray(roll.state.vehicle.position)
    frozen_time = float(roll.state.time)
    frozen_return = float(roll.state.episode_return)
    for _ in range(10):
        _, roll.state, reward, done, info = _one_step(params, roll.state, (1.0, 1.0))
        assert float(reward) == 0.0
        assert bool(done) is True
        assert int(info["done_reason"]) == DONE_GOAL
    assert np.allclose(np.asarray(roll.state.vehicle.position), frozen_at)
    assert float(roll.state.time) == frozen_time
    assert float(roll.state.episode_return) == frozen_return


def test_done_reason_is_none_while_running():
    params, state = make_env(make_map())
    _, _, _, done, info = _one_step(params, state, (0.5, 0.0))
    assert bool(done) is False
    assert int(info["done_reason"]) == DONE_RUNNING


# --------------------------------------------------------------------------- #
# JAX integration
# --------------------------------------------------------------------------- #
def test_step_is_jittable_and_matches_eager():
    params, state = make_env(make_map())
    action = act(0.7, 0.2)
    _, jit_state, jit_reward, _, _ = RobotaxiEnv.step(None, state, action, params)
    with jax.disable_jit():
        _, eager_state, eager_reward, _, _ = RobotaxiEnv.step.__wrapped__(
            None, state, action, params)
    assert np.allclose(np.asarray(jit_state.vehicle.position),
                       np.asarray(eager_state.vehicle.position), atol=1e-5)
    assert float(jit_reward) == pytest.approx(float(eager_reward), abs=1e-5)


def test_vmap_over_a_batch_of_states():
    params, state = make_env(make_map())
    batch = jax.tree_util.tree_map(
        lambda v: jnp.stack([v, v, v]), state)
    actions = jnp.stack([act(1.0, 0.0), act(0.0, 0.0), act(-1.0, 0.5)])
    obs, new_states, rewards, dones, infos = jax.vmap(
        lambda s, a: RobotaxiEnv.step(None, s, a, params))(batch, actions)
    assert jax.vmap(lambda o: o.as_vector())(obs).shape == (3, 43)
    assert rewards.shape == (3,)
    assert dones.shape == (3,)
    assert np.all(np.isfinite(np.asarray(rewards)))
    assert float(rewards[0]) > float(rewards[1])     # progress vs idle
    assert np.asarray(new_states.vehicle.x)[0] > np.asarray(new_states.vehicle.x)[2]


def test_switching_maps_does_not_retrace_the_step():
    params, state_a = make_env(make_map())
    _one_step(params, state_a)
    size_before = RobotaxiEnv.step._cache_size()
    _, state_b = make_env(make_map(goal=(90.0, 90.0),
                                   obstacles=(Obstacle(50.0, 50.0),)))
    _one_step(params, state_b)
    _one_step(params, state_b)
    assert RobotaxiEnv.step._cache_size() == size_before


def test_load_map_into_state_resets_the_episode():
    params, state = make_env(make_map(goal=(40.0, 20.0)))
    roll = Rollout(params, state).step(act(0.6, 0.0), n=120)
    assert float(roll.state.time) > 0.0
    new_state = RobotaxiEnv.load_map_into_state(roll.state,
                                                make_map(goal=(60.0, 60.0), start=(30.0, 30.0)))
    assert float(new_state.time) == 0.0
    assert float(new_state.map.goal_position[0]) == 60.0
    assert jnp.allclose(new_state.vehicle.position, jnp.asarray([30.0, 30.0]))
    obs, _, reward, done, _ = _one_step(params, new_state)
    assert obs.as_vector().shape == (43,)
    assert bool(done) is False
    assert float(reward) == pytest.approx(-2.0 * DT)


def test_init_params_from_file_roundtrip(tmp_path):
    from env.maps.generator import generate_map
    from env.maps.serialization import save_map

    spec = generate_map(seed=7, difficulty=1)
    path = tmp_path / "map.json"
    save_map(spec, path)
    params, state = RobotaxiEnv.init_params_from_file(path)
    assert float(state.map.goal_position[0]) == pytest.approx(spec.goal.x)
    obs, _ = RobotaxiEnv.get_observation(state, params)
    assert obs.as_vector().shape == (43,)


# --------------------------------------------------------------------------- #
# Long run
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_full_budget_episode_stays_healthy():
    """A whole 60 s episode with a circling policy ends by truncation."""
    params, state = make_env(make_map(300.0, 300.0, goal=(150.0, 150.0)))
    roll = Rollout(params, state)
    for _ in range(params.max_episode_steps + 5):
        roll.step(act(0.4, 0.55), n=1)
        if roll.done:
            break
    assert roll.done
    assert int(roll.info["done_reason"]) == DONE_TIMEOUT
    assert float(roll.info["sim_time"]) == pytest.approx(params.max_episode_time, abs=0.05)
    assert bool(roll.state.vehicle.is_finite())
    assert np.all(np.isfinite(np.asarray(roll.rewards)))
