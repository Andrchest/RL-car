"""Steering geometry and actuator tests (Ackermann, rate limit, clipping)."""

import numpy as np
import pytest
import jax.numpy as jnp

from env.vehicle.params import VehicleParams
from env.vehicle.steering import (ackermann_angles, clip_action, target_steering_angle,
                                  update_steering, wheel_steering_angles)

from helpers import Rollout, act, make_env, make_map

PARAMS = VehicleParams()


def test_ackermann_inner_wheel_turns_more_left():
    left, right = np.asarray(ackermann_angles(jnp.asarray(0.3), PARAMS))
    assert left > right > 0.0


def test_ackermann_inner_wheel_turns_more_right():
    left, right = np.asarray(ackermann_angles(jnp.asarray(-0.3), PARAMS))
    assert right < left < 0.0
    assert abs(right) > abs(left)


def test_ackermann_is_zero_at_zero_and_symmetric():
    left, right = np.asarray(ackermann_angles(jnp.asarray(0.0), PARAMS))
    assert left == pytest.approx(0.0, abs=1e-9)
    assert right == pytest.approx(0.0, abs=1e-9)
    l2, r2 = np.asarray(ackermann_angles(jnp.asarray(0.25), PARAMS))
    l3, r3 = np.asarray(ackermann_angles(jnp.asarray(-0.25), PARAMS))
    # Mirroring the turn swaps which wheel is the inner one.
    assert np.allclose([l3, r3], [-r2, -l2], atol=1e-6)


def test_ackermann_matches_the_geometric_radius():
    """The centre angle must produce the expected turn radius L/tan(delta)."""
    delta = 0.2
    left, right = np.asarray(ackermann_angles(jnp.asarray(delta), PARAMS))
    radius = PARAMS.wheelbase / np.tan(delta)
    # inner (left) wheel radius and outer (right) wheel radius
    assert radius - PARAMS.track_width / 2 == pytest.approx(
        PARAMS.wheelbase / np.tan(left), rel=1e-6)
    assert radius + PARAMS.track_width / 2 == pytest.approx(
        PARAMS.wheelbase / np.tan(right), rel=1e-6)


def test_rear_wheels_never_steer():
    angles = np.asarray(wheel_steering_angles(jnp.asarray(0.4), PARAMS))
    assert angles[2] == pytest.approx(0.0)
    assert angles[3] == pytest.approx(0.0)
    assert angles[0] != 0.0 and angles[1] != 0.0


def test_ackermann_is_finite_at_extreme_angles():
    for value in (-1.5, -0.55, 0.0, 0.55, 1.5):
        angles = np.asarray(ackermann_angles(jnp.asarray(value), PARAMS))
        assert np.all(np.isfinite(angles))
        assert np.all(np.abs(angles) < np.pi / 2)


def test_action_clipping_and_nan_handling():
    assert np.allclose(np.asarray(clip_action(jnp.asarray([5.0, -5.0]))), [1.0, -1.0])
    assert np.allclose(np.asarray(clip_action(jnp.asarray([jnp.nan, 0.5]))), [0.0, 0.5])
    assert np.allclose(np.asarray(clip_action(jnp.asarray([0.2]))), [0.2, 0.0])


def test_target_angle_uses_max_steering_angle():
    assert float(target_steering_angle(jnp.asarray(1.0), PARAMS)) == pytest.approx(
        PARAMS.max_steering_angle)
    assert float(target_steering_angle(jnp.asarray(-0.5), PARAMS)) == pytest.approx(
        -0.5 * PARAMS.max_steering_angle)


def test_rate_limit_caps_the_change_per_step():
    dt = 1.0 / 60.0
    current = jnp.asarray(0.0)
    target = jnp.asarray(PARAMS.max_steering_angle)
    new = update_steering(current, target, dt, PARAMS)
    assert float(new) == pytest.approx(PARAMS.steering_rate * dt, rel=1e-5)
    # repeatedly applying it converges to the target and never overshoots
    for _ in range(60):
        current = update_steering(current, target, dt, PARAMS)
    assert float(current) == pytest.approx(PARAMS.max_steering_angle, rel=1e-5)


def test_steering_angle_never_exceeds_the_limit_in_a_rollout():
    params, state = make_env(make_map(), initial_speed=5.0)
    roll = Rollout(params, state).step(act(1.0, 1.0), n=180)
    angles = [abs(float(info["steering_angle"])) for info in roll.infos]
    assert max(angles) <= PARAMS.max_steering_angle + 1e-6
    # the wheel angles follow the Ackermann relation at the last step
    last = np.asarray(roll.info["wheel_steering_angles"])
    assert abs(last[0]) > abs(last[1]) > 0.0
    assert last[2] == pytest.approx(0.0) and last[3] == pytest.approx(0.0)
