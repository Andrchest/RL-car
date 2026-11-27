"""Reverse driving (spec section B).

The action space is unchanged: ``[longitudinal_command, steering]`` with both
components in ``[-1, 1]``.  What changed is the semantics of a negative
longitudinal command: it brakes while the car still moves forward and becomes
traction once the car is (nearly) stopped.  These tests pin that behaviour down,
including the wheel spin sign and the reverse speed limit.
"""

from __future__ import annotations

import numpy as np
import pytest

from env.maps.schema import Obstacle
from env.robotaxi import RobotaxiParams
from env.vehicle.params import VehicleParams

from helpers import Rollout, act, make_env, make_map, box_depth


def big_map(obstacles=(), start=(200.0, 200.0, 0.0)):
    return make_map(width=400.0, height=400.0, start=start,
                    goal=(380.0, float(start[1])), obstacles=obstacles)


def params_with(**vehicle_overrides) -> RobotaxiParams:
    base = RobotaxiParams()
    return RobotaxiParams(vehicle=base.vehicle.with_overrides(**vehicle_overrides),
                          collision=base.collision, reward=base.reward,
                          observation=base.observation, dt=base.dt,
                          substeps=base.substeps,
                          max_episode_time=base.max_episode_time,
                          max_episode_steps=base.max_episode_steps)


# --------------------------------------------------------------------------- #
# 1. from rest
# --------------------------------------------------------------------------- #
def test_reverse_starts_from_zero_speed():
    params, state = make_env(big_map())
    roll = Rollout(params, state).step(act(-1.0, 0.0), n=120)
    v = np.asarray([info["v_long"] for info in roll.infos], dtype=float)
    assert v[0] < 0.0                                  # moves backwards at once
    assert v.min() < -1.0                              # and keeps accelerating
    xs = np.asarray([p[0] for p in roll.positions])
    assert np.all(np.diff(xs) <= 0.0)                   # position goes backwards
    assert roll.state.vehicle.is_finite()


# --------------------------------------------------------------------------- #
# 2./3. direction changes
# --------------------------------------------------------------------------- #
def test_braking_then_reversing_is_continuous():
    params, state = make_env(big_map())
    roll = Rollout(params, state).step(act(1.0, 0.0), n=300)
    assert float(roll.state.vehicle.v_long) > 10.0

    roll.step(act(-1.0, 0.0), n=420)
    v = np.asarray([info["v_long"] for info in roll.infos], dtype=float)
    assert v.min() < -3.0                              # reversed
    assert np.abs(np.diff(v)).max() < 0.2              # no instantaneous flip
    # monotone deceleration until the sign change: no oscillation around zero
    crossings = np.sum(np.diff(np.sign(v)) != 0)
    assert crossings == 1


def test_reversing_then_driving_forward_is_continuous():
    params, state = make_env(big_map())
    roll = Rollout(params, state).step(act(-1.0, 0.0), n=240)
    assert float(roll.state.vehicle.v_long) < -3.0

    roll.step(act(1.0, 0.0), n=420)
    v = np.asarray([info["v_long"] for info in roll.infos], dtype=float)
    assert v.max() > 3.0
    assert np.abs(np.diff(v)).max() < 0.2
    assert np.sum(np.diff(np.sign(v)) != 0) == 1


# --------------------------------------------------------------------------- #
# 4./5. steering while reversing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("steer,sign", [(1.0, -1.0), (-1.0, 1.0)])
def test_steering_works_while_reversing(steer, sign):
    """Reversing inverts the steering response -- as it does in a real car.

    Kinematically the yaw rate is ``v * tan(delta) / L``, so with ``v < 0`` a
    positive wheel angle turns the car the other way.  This falls out of the
    dynamics; nothing is special-cased for reverse.
    """
    params, state = make_env(big_map())
    roll = Rollout(params, state).step(act(-0.8, steer), n=180)
    yaw = np.asarray(roll.yaw_rates[1:], dtype=float)
    assert np.abs(yaw).max() > 0.05
    assert np.sign(np.mean(yaw)) == pytest.approx(sign)
    # the rear of the car swings: the heading changes in the reverse direction of
    # travel while the car keeps moving backwards
    assert float(roll.state.vehicle.v_long) < -1.0


def test_reversing_with_released_steering_goes_straight():
    params, state = make_env(big_map())
    roll = Rollout(params, state).step(act(-0.8, 0.0), n=240)
    headings = np.asarray(roll.headings, dtype=float)
    ys = np.asarray([p[1] for p in roll.positions], dtype=float)
    assert np.abs(headings - headings[0]).max() < 1e-3
    assert np.abs(ys - ys[0]).max() < 1e-3
    assert float(roll.state.vehicle.v_long) < -1.0


# --------------------------------------------------------------------------- #
# 6. low friction
# --------------------------------------------------------------------------- #
def test_reverse_with_low_friction_still_moves_and_stays_finite():
    params = params_with(tire_friction=0.4)
    params, state = make_env(big_map(), params=params)
    roll = Rollout(params, state).step(act(-1.0, 0.0), n=240)
    assert float(roll.state.vehicle.v_long) < -0.5
    assert roll.state.vehicle.is_finite()
    # a slippery surface needs more slip: the rear wheels spin faster than the
    # rolling relation would give
    omega = float(np.asarray(roll.state.vehicle.wheel_omega[2]))
    rolling = float(roll.state.vehicle.v_long) / VehicleParams().wheel_radius
    assert omega < rolling - 1.0


# --------------------------------------------------------------------------- #
# 7. escaping a dead end (the practical reason for the reverse gear)
# --------------------------------------------------------------------------- #
def test_reverse_gets_the_car_out_of_a_dead_end():
    # nose against an obstacle: no room ahead, room behind
    obstacle = Obstacle(203.0, 200.0)
    params, state = make_env(big_map(obstacles=(obstacle,)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=180)
    contact_x = float(roll.state.vehicle.x)
    assert int(roll.info["collision_count"]) > 0

    roll.step(act(-1.0, 0.0), n=240)
    assert float(roll.state.vehicle.x) < contact_x - 3.0
    assert box_depth(params, roll.state.vehicle, (obstacle.x, obstacle.y)) < 0.0
    assert roll.state.vehicle.is_finite()


def test_reverse_away_from_a_wall():
    # the goal is off the driving line, otherwise the episode would end (and
    # freeze) at the goal before the reversal is tested
    params, state = make_env(make_map(width=200.0, height=200.0,
                                      start=(100.0, 100.0, 0.0),
                                      goal=(180.0, 20.0)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=600)   # into the far wall
    wall_x = float(roll.state.vehicle.x)
    roll.step(act(-1.0, 0.0), n=180)
    assert float(roll.state.vehicle.x) < wall_x - 2.0
    assert roll.max_penetration <= 1e-3


# --------------------------------------------------------------------------- #
# 8. speed limits
# --------------------------------------------------------------------------- #
def test_reverse_speed_is_limited():
    params, state = make_env(big_map())
    roll = Rollout(params, state).step(act(-1.0, 0.0), n=900)
    v = np.asarray([info["v_long"] for info in roll.infos], dtype=float)
    limit = RobotaxiParams().vehicle.max_reverse_speed
    assert v.min() >= -limit - 1e-3
    assert v.min() < -limit + 0.05            # it really saturates at the limit
    assert float(roll.state.vehicle.speed) <= limit + 1e-3


def test_reverse_speed_limit_is_configurable():
    params = params_with(max_reverse_speed=2.0)
    params, state = make_env(big_map(), params=params)
    roll = Rollout(params, state).step(act(-1.0, 0.0), n=600)
    assert float(roll.state.vehicle.v_long) == pytest.approx(-2.0, abs=1e-3)


def test_forward_speed_limit_is_unchanged():
    params, state = make_env(big_map())
    roll = Rollout(params, state).step(act(1.0, 0.0), n=900)
    assert float(roll.state.vehicle.v_long) <= RobotaxiParams().vehicle.max_speed + 1e-3


# --------------------------------------------------------------------------- #
# 9. wheels
# --------------------------------------------------------------------------- #
def test_wheel_spin_sign_and_rotation_follow_the_direction():
    params, state = make_env(big_map())
    roll = Rollout(params, state).step(act(-1.0, 0.0), n=180)
    omega = np.asarray(roll.state.vehicle.wheel_omega, dtype=float)
    assert np.all(omega < 0.0)                          # all four spin backwards
    rear, front = omega[2:], omega[:2]
    assert np.all(np.abs(rear) > np.abs(front))         # RWD: driven wheels spin more

    # the user-visible rotation angle decreases in reverse (it is stored modulo
    # 2*pi, so unwrap before comparing)
    raw = np.asarray([info["wheel_rotation"] for info in roll.infos], dtype=float)
    unwrapped = np.unwrap(raw[:, 2])
    assert unwrapped[-1] < unwrapped[0]

    forward = Rollout(params, state).step(act(1.0, 0.0), n=120)
    assert np.all(np.asarray(forward.state.vehicle.wheel_omega) > 0.0)
    unwrapped_fwd = np.unwrap(np.asarray([info["wheel_rotation"][2]
                                         for info in forward.infos], dtype=float))
    assert unwrapped_fwd[-1] > unwrapped_fwd[0]


# --------------------------------------------------------------------------- #
# 10. numerics
# --------------------------------------------------------------------------- #
def test_no_nan_when_switching_direction_repeatedly():
    params, state = make_env(big_map())
    roll = Rollout(params, state).step(act(1.0, 1.0), n=60)
    for throttle in (-1.0, 1.0, -1.0, 1.0, 0.0, -0.5, 0.5):
        roll.step(act(throttle, 0.5), n=45)
        assert roll.state.vehicle.is_finite()
        assert abs(float(roll.state.vehicle.v_long)) <= 15.5
        assert abs(float(roll.state.vehicle.yaw_rate)) < 10.0


def test_action_space_is_still_two_dimensional():
    from env.vehicle.steering import clip_action
    import jax.numpy as jnp

    assert clip_action(jnp.asarray([0.3, -0.2])).shape == (2,)
    assert np.allclose(clip_action(jnp.asarray([5.0, -5.0])), [1.0, -1.0])
    # a third component is ignored, not accepted as a new command channel
    assert np.allclose(clip_action(jnp.asarray([0.3, -0.2, 0.9])), [0.3, -0.2])


# --------------------------------------------------------------------------- #
# sensors while reversing (spec 5.3)
# --------------------------------------------------------------------------- #
def test_observation_while_reversing_is_consistent():
    """Reversing must not corrupt the sensors: geometry stays heading-relative."""
    from env.maps.schema import Obstacle as _Obstacle
    from env.robotaxi import RobotaxiEnv
    from env.vehicle.state import VehicleState

    spec = make_map(width=200.0, height=200.0, start=(100.0, 100.0, 0.0),
                    goal=(150.0, 100.0),
                    obstacles=(_Obstacle(120.0, 100.0),))
    params, state = RobotaxiEnv.init_params(None, spec)
    standing = np.asarray(RobotaxiEnv.get_observation(state, params)[0].as_vector())

    vehicle = VehicleState.create(x=100.0, y=100.0, heading=0.0, v_long=-4.0)
    reversed_state = state.__class__(
        vehicle=vehicle, map=state.map, time=state.time,
        sim_time=state.sim_time, prev_goal_distance=state.prev_goal_distance,
        goal_reached=state.goal_reached, episode_return=state.episode_return,
        collision_count=state.collision_count,
        last_collision_impulse=state.last_collision_impulse)
    reversing = np.asarray(
        RobotaxiEnv.get_observation(reversed_state, params)[0].as_vector())

    assert reversing.shape == (43,)
    assert np.allclose(standing[:32], reversing[:32])        # LiDAR unchanged
    assert np.allclose(standing[32:35], reversing[32:35])    # goal block unchanged
    assert not np.allclose(standing[35:37], reversing[35:37])  # ego velocity differs
    # a real reverse rollout keeps the observation finite and the goal in view
    params2, state2 = make_env(big_map())
    roll = Rollout(params2, state2).step(act(-1.0, 0.3), n=120)
    obs = np.asarray(RobotaxiEnv.get_observation(roll.state, params2)[0].as_vector())
    assert np.all(np.isfinite(obs))
    assert np.all(obs[:32] >= 0.0) and np.all(obs[:32] <= 1.0)


def test_sensors_do_not_leak_obstacles_beyond_the_lidar_range():
    from env.maps.schema import Obstacle as _Obstacle
    from env.robotaxi import RobotaxiEnv

    def obs(obstacles):
        spec = make_map(width=200.0, height=200.0, start=(100.0, 100.0, 0.0),
                        goal=(150.0, 100.0), obstacles=obstacles)
        params, state = RobotaxiEnv.init_params(None, spec)
        return np.asarray(RobotaxiEnv.get_observation(state, params)[0].as_vector())

    base = obs((_Obstacle(120.0, 100.0),))
    # 40 m away, i.e. twice the 20 m sensor range: the agent must not see it
    far = obs((_Obstacle(120.0, 100.0), _Obstacle(100.0, 140.0)))
    assert np.allclose(base, far)
