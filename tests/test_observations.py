"""Observation tests (spec section 15.1)."""

import equinox as eqx
import numpy as np
import pytest
import jax.numpy as jnp

from env.maps.schema import MAX_OBSTACLES, Obstacle
from env.robotaxi import RobotaxiEnv
from env.sensors.observations import NUM_LIDAR_RAYS, OBSERVATION_SIZE

from helpers import act, make_env, make_map


def _obs(params, state):
    obs, diag = RobotaxiEnv.get_observation(state, params)
    return obs, np.asarray(obs.as_vector()), diag


def test_observation_vector_size_and_dtype():
    params, state = make_env(make_map())
    obs, vec, _ = _obs(params, state)
    assert vec.shape == (OBSERVATION_SIZE,) == (43,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    assert params.observation.size == OBSERVATION_SIZE
    # as_vector must never fail on zero-dimensional components
    assert obs.as_vector().shape == (43,)


def test_lidar_is_normalised():
    params, state = make_env(make_map(obstacles=(Obstacle(60.0, 20.0),)))
    _, vec, _ = _obs(params, state)
    lidar = vec[:NUM_LIDAR_RAYS]
    assert np.all(lidar >= 0.0) and np.all(lidar <= 1.0)


def test_lidar_detects_the_nearest_circle():
    params, state = make_env(make_map(obstacles=(Obstacle(30.0, 20.0),)))
    _, vec, diag = _obs(params, state)
    # ray 0 points along +x (the heading); centre 10 m away, radius 1 -> hit at 9 m
    assert float(diag["lidar_distance"][0]) == pytest.approx(9.0, abs=1e-3)
    assert float(vec[0]) == pytest.approx(9.0 / 20.0, abs=1e-4)


def test_lidar_detects_the_arena_boundary():
    params, state = make_env(make_map(60.0, 60.0, start=(20.0, 20.0, 0.0)))
    _, _, diag = _obs(params, state)
    # forward wall at x = 60 is 40 m away -> clipped to the 20 m sensor range
    assert float(diag["lidar_distance"][0]) == pytest.approx(20.0)
    params2, state2 = make_env(make_map(60.0, 60.0, start=(30.0, 20.0, 0.0)))
    _, _, diag2 = _obs(params2, state2)
    # backward wall at x = 0 is now 30 m away -> clipped, but the left wall is 20 m
    assert float(diag2["lidar_distance"][16]) == pytest.approx(20.0)


@pytest.mark.parametrize("dx,dy,expected_cos,expected_sin", [
    (10.0, 0.0, 1.0, 0.0),
    (0.0, 10.0, 0.0, 1.0),
    (-10.0, 0.0, -1.0, 0.0),
    (0.0, -10.0, 0.0, -1.0),
    (10.0, 10.0, np.cos(np.pi / 4), np.sin(np.pi / 4)),
])
def test_goal_bearing(dx, dy, expected_cos, expected_sin):
    params, state = make_env(make_map(200.0, 200.0, start=(50.0, 50.0, 0.0),
                                      goal=(50.0 + dx, 50.0 + dy)))
    _, vec, _ = _obs(params, state)
    assert vec[33] == pytest.approx(expected_cos, abs=1e-5)
    assert vec[34] == pytest.approx(expected_sin, abs=1e-5)


def test_goal_bearing_is_relative_to_the_heading():
    params, state = make_env(make_map(200.0, 200.0, start=(50.0, 50.0, np.pi / 2),
                                      goal=(60.0, 50.0)))
    _, vec, _ = _obs(params, state)
    # goal to the right of a car facing +y -> cos = 0, sin = -1
    assert vec[33] == pytest.approx(0.0, abs=1e-5)
    assert vec[34] == pytest.approx(-1.0, abs=1e-5)


def test_rays_rotate_with_the_heading():
    params, state = make_env(make_map(200.0, 200.0, start=(50.0, 50.0, 0.0),
                                      obstacles=(Obstacle(60.0, 50.0),)))
    _, _, diag0 = _obs(params, state)
    assert float(diag0["lidar_distance"][0]) == pytest.approx(9.0, abs=1e-3)

    rotated = eqx.tree_at(lambda s: s.vehicle.heading, state,
                          jnp.asarray(np.pi / 2, dtype=jnp.float32))
    _, _, diag1 = _obs(params, rotated)
    # after a 90 degree left turn the obstacle is no longer straight ahead
    assert float(diag1["lidar_distance"][0]) > 15.0
    # ray 24 points along -x, i.e. at the obstacle now
    assert float(diag1["lidar_distance"][24]) == pytest.approx(9.0, abs=1e-2)


def test_inactive_obstacles_are_not_perceived():
    params, state = make_env(make_map(obstacles=(Obstacle(30.0, 20.0),)))
    _, vec_before, _ = _obs(params, state)

    # Fill unused capacity slots with obstacles right next to the car: they must
    # be masked out, so the observation cannot change.
    map_arrays = state.map
    phantom = jnp.tile(jnp.asarray([22.0, 20.0], dtype=jnp.float32),
                       (MAX_OBSTACLES, 1))
    positions = jnp.where(map_arrays.obstacle_active[:, None],
                          map_arrays.obstacle_positions, phantom)
    patched = eqx.tree_at(lambda s: s.map.obstacle_positions, state, positions)
    _, vec_after, _ = _obs(params, patched)
    assert np.allclose(vec_before, vec_after)


def test_observation_is_translation_invariant():
    """The agent sees relative geometry only (no absolute world coordinates)."""
    params_a, state_a = make_env(make_map(200.0, 200.0, start=(50.0, 50.0, 0.3),
                                          goal=(90.0, 70.0),
                                          obstacles=(Obstacle(70.0, 60.0),)))
    params_b, state_b = make_env(make_map(300.0, 300.0, start=(150.0, 150.0, 0.3),
                                          goal=(190.0, 170.0),
                                          obstacles=(Obstacle(170.0, 160.0),)))
    _, vec_a, _ = _obs(params_a, state_a)
    _, vec_b, _ = _obs(params_b, state_b)
    assert np.allclose(vec_a, vec_b, atol=1e-5)


def test_ego_observation_components():
    params, state = make_env(make_map(), initial_speed=6.0)
    obs, vec, _ = _obs(params, state)
    assert vec[35] == pytest.approx(6.0 / 15.0, abs=1e-5)   # v_long
    assert vec[36] == pytest.approx(0.0, abs=1e-5)          # v_lat
    assert vec[37] == pytest.approx(0.0, abs=1e-5)          # yaw rate
    assert vec[38] == pytest.approx(0.0, abs=1e-5)          # steering
    assert np.allclose(vec[39:43],
                       np.asarray(state.vehicle.wheel_omega) * 0.28 / 15.0,
                       atol=1e-5)


def test_observation_stays_finite_while_driving():
    params, state = make_env(make_map(obstacles=(Obstacle(60.0, 20.0),)))
    for _ in range(300):
        obs, state, reward, done, info = RobotaxiEnv.step(
            None, state, act(1.0, 0.3), params)
        vec = np.asarray(obs.as_vector())
        assert np.all(np.isfinite(vec))
        assert vec.shape == (43,)
        if bool(done):
            break
