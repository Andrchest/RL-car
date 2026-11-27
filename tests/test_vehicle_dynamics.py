"""Vehicle dynamics tests (spec section 13)."""

import numpy as np
import pytest
import jax.numpy as jnp

from env.robotaxi import RobotaxiParams
from env.vehicle.params import VehicleParams
from env.vehicle.state import VehicleState
from env.vehicle.tires import tire_forces

from helpers import Rollout, act, make_env, make_map

DT = 1.0 / 60.0


def _params(**vehicle_overrides) -> RobotaxiParams:
    base = RobotaxiParams()
    if vehicle_overrides:
        return RobotaxiParams(vehicle=base.vehicle.with_overrides(**vehicle_overrides))
    return base


# --------------------------------------------------------------------------- #
# 13.1 vehicle at rest
# --------------------------------------------------------------------------- #
def test_vehicle_at_rest_does_not_drift():
    params, state = make_env(make_map())
    roll = Rollout(params, state).step(act(0.0, 0.0), n=600)   # 10 s
    start = np.array([state.vehicle.x, state.vehicle.y])
    drift = float(np.linalg.norm(np.asarray(roll.state.vehicle.position) - start))
    assert drift < 1e-3
    assert float(roll.state.vehicle.speed) < 1e-6
    assert bool(roll.state.vehicle.is_finite())


def test_steering_in_place_does_not_move_the_car():
    params, state = make_env(make_map())
    roll = Rollout(params, state).step(act(0.0, 1.0), n=120)
    assert float(roll.state.vehicle.speed) < 1e-6
    # the wheels do turn, the body does not
    assert abs(float(roll.state.vehicle.steering_angle)) > 0.4


# --------------------------------------------------------------------------- #
# 13.2 acceleration
# --------------------------------------------------------------------------- #
def test_acceleration_increases_speed_and_moves_forward():
    params, state = make_env(make_map())
    roll = Rollout(params, state).step(act(1.0, 0.0), n=60)
    v = float(roll.state.vehicle.v_long)
    assert 1.0 < v < params.vehicle.max_speed
    assert float(roll.state.vehicle.x) > 20.0
    assert abs(float(roll.state.vehicle.y) - 20.0) < 1e-3     # straight line
    assert np.all(np.asarray(roll.state.vehicle.wheel_omega[2:]) > 1.0)  # rear spins
    assert bool(roll.state.vehicle.is_finite())


def test_acceleration_is_finite_and_monotonic():
    params, state = make_env(make_map())
    roll = Rollout(params, state).step(act(1.0, 0.0), n=300)
    speeds = np.asarray(roll.speeds)
    assert np.all(np.isfinite(speeds))
    assert np.all(np.diff(speeds) > -1e-4)
    assert speeds[-1] > speeds[10]


def test_full_throttle_respects_speed_limit():
    params, state = make_env(make_map())
    roll = Rollout(params, state).step(act(1.0, 0.0), n=900)
    assert float(roll.state.vehicle.speed) <= params.vehicle.max_speed + 1e-3


# --------------------------------------------------------------------------- #
# 13.3 coasting
# --------------------------------------------------------------------------- #
def test_coasting_slows_down_gradually():
    params, state = make_env(make_map())
    roll = Rollout(params, state).step(act(1.0, 0.0), n=300)
    v_before = float(roll.state.vehicle.v_long)
    roll.step(act(0.0, 0.0), n=120)          # 2 s of coasting
    v_after = float(roll.state.vehicle.v_long)
    assert v_after < v_before                  # resistance acts
    assert v_after > 0.6 * v_before            # but does not stop instantly


# --------------------------------------------------------------------------- #
# 13.4 braking
# --------------------------------------------------------------------------- #
def test_opposing_command_decelerates_then_reverses_smoothly():
    """Replaces the pre-reverse ``test_braking_stops_the_car_without_reversing``.

    That test asserted "negative throttle never produces negative velocity",
    which is exactly the behaviour the reverse gear requirement removes.  The
    equivalent property now is: the same command brakes, and the velocity
    crosses zero *continuously* instead of flipping sign in one step.
    """
    params, state = make_env(make_map())
    roll = Rollout(params, state).step(act(1.0, 0.0), n=300)
    v_before = float(roll.state.vehicle.v_long)
    roll.step(act(-1.0, 0.0), n=60)
    v_mid = float(roll.state.vehicle.v_long)
    assert v_mid < v_before                       # the command brakes first

    roll.step(act(-1.0, 0.0), n=240)
    speeds = np.asarray([info["v_long"] for info in roll.infos], dtype=float)
    jumps = np.abs(np.diff(speeds))
    assert jumps.max() < 0.15                     # no instantaneous sign flip
    assert speeds.min() < -0.5                    # it did end up reversing
    assert bool(roll.state.vehicle.is_finite())


def test_releasing_the_throttle_after_reversing_stops_the_car():
    """Replaces ``test_no_reverse_creep_after_stopping`` (see above).

    The concern of the original test -- a braked wheel creeping -- is kept, but
    now the car is first reversed and then released, and it has to coast to a
    standstill without drifting in either direction.
    """
    params, state = make_env(make_map())
    roll = Rollout(params, state).step(act(-1.0, 0.0), n=180)
    assert float(roll.state.vehicle.v_long) < -1.0
    roll.step(act(0.0, 0.0), n=900)               # 15 s idling
    assert abs(float(roll.state.vehicle.v_long)) < 1e-3
    assert np.all(np.abs(np.asarray(roll.state.vehicle.wheel_omega)) < 1e-3)
    settled_at = np.asarray(roll.state.vehicle.position)
    roll.step(act(0.0, 0.0), n=300)               # 5 more seconds
    drift = float(np.linalg.norm(np.asarray(roll.state.vehicle.position) - settled_at))
    assert drift < 1e-3


# --------------------------------------------------------------------------- #
# 13.5 steering (behaviour; geometry is in test_steering.py)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("steer,sign", [(1.0, 1.0), (-1.0, -1.0)])
def test_steering_turns_the_car(steer, sign):
    params, state = make_env(make_map(), initial_speed=5.0)
    roll = Rollout(params, state).step(act(0.3, steer), n=120)
    heading_change = float(roll.state.vehicle.heading) - float(state.vehicle.heading)
    assert sign * heading_change > 0.2
    assert sign * float(roll.state.vehicle.yaw_rate) > 0.1


def test_steering_is_continuous():
    params, state = make_env(make_map(), initial_speed=5.0)
    roll = Rollout(params, state)
    changes = []
    for i in range(1, 11):
        roll.step(act(0.3, i / 10.0), n=1)
        changes.append(float(roll.state.vehicle.steering_angle))
    diffs = np.diff(changes)
    assert np.all(diffs >= -1e-6)
    assert np.all(diffs < 0.05)               # no jumps


# --------------------------------------------------------------------------- #
# 13.6 inertia
# --------------------------------------------------------------------------- #
def test_yaw_rate_persists_after_releasing_the_wheel():
    params, state = make_env(make_map(), initial_speed=6.0)
    roll = Rollout(params, state).step(act(0.3, 1.0), n=90)
    yaw_before = abs(float(roll.state.vehicle.yaw_rate))
    roll.step(act(0.3, 0.0), n=1)
    yaw_after_one = abs(float(roll.state.vehicle.yaw_rate))
    assert yaw_after_one > 0.5 * yaw_before        # not a switch
    roll.step(act(0.3, 0.0), n=120)
    assert abs(float(roll.state.vehicle.yaw_rate)) < yaw_before


def test_lateral_velocity_is_not_zeroed_instantly():
    params, state = make_env(make_map(), initial_speed=8.0)
    roll = Rollout(params, state).step(act(0.3, 1.0), n=120)
    v_lat = abs(float(roll.state.vehicle.v_lat))
    assert v_lat > 1e-3


# --------------------------------------------------------------------------- #
# 13.7 tyre friction
# --------------------------------------------------------------------------- #
def test_lower_friction_reduces_lateral_force():
    params_hi = _params(tire_friction=0.9)
    params_lo = _params(tire_friction=0.4)
    results = {}
    for name, params in (("hi", params_hi), ("lo", params_lo)):
        _, state = make_env(make_map(), params=params, initial_speed=10.0)
        roll = Rollout(params, state).step(act(0.5, 1.0), n=120)
        results[name] = (abs(float(roll.state.vehicle.yaw_rate)),
                         np.max(np.abs(np.asarray(roll.info["tire_saturation"]))))
    assert results["lo"][0] < results["hi"][0], results
    # the low-friction car saturates its tyres earlier
    assert results["lo"][1] >= results["hi"][1] - 1e-6


def test_friction_circle_is_respected():
    p = VehicleParams()
    kappa = jnp.array([0.5, -0.5, 1.0, -2.0])
    alpha = jnp.array([0.3, -0.3, 0.0, 1.0])
    f = tire_forces(kappa, alpha, p)
    magnitude = jnp.hypot(f["fx"], f["fy"])
    assert np.all(np.asarray(magnitude) <= p.max_tire_force + 1e-3)


def test_zero_slip_produces_zero_force():
    p = VehicleParams()
    zeros = jnp.zeros((4,))
    f = tire_forces(zeros, zeros, p)
    assert float(jnp.max(jnp.abs(f["fx"]))) < 1e-6
    assert float(jnp.max(jnp.abs(f["fy"]))) < 1e-6


def test_drive_force_is_limited_by_the_friction_circle():
    """Full throttle from rest must not produce more force than mu * Fz allows."""
    params, state = make_env(make_map())
    roll = Rollout(params, state).step(act(1.0, 0.0), n=30)
    forces = np.asarray(roll.info["wheel_forces"])
    per_wheel = np.linalg.norm(forces, axis=1)
    assert np.all(per_wheel <= params.vehicle.max_tire_force + 1.0)


# --------------------------------------------------------------------------- #
# 13.8 numerical stability
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_long_random_soak_is_stable():
    import jax
    params, state = make_env(make_map(400.0, 400.0))
    key = jax.random.PRNGKey(0)
    max_speed = 0.0
    max_steer = 0.0
    for i in range(10000):
        key, k = jax.random.split(key)
        action = jax.random.uniform(k, (2,), minval=-1.0, maxval=1.0)
        _, state, reward, done, info = _step(params, state, action)
        assert np.isfinite(float(reward))
        max_speed = max(max_speed, float(state.vehicle.speed))
        max_steer = max(max_steer, abs(float(state.vehicle.steering_angle)))
        if i % 1000 == 0:
            assert bool(state.vehicle.is_finite())
    assert bool(state.vehicle.is_finite())
    assert max_speed <= params.vehicle.max_speed + 1e-3
    assert max_steer <= params.vehicle.max_steering_angle + 1e-6
    assert np.all(np.isfinite(np.asarray(state.vehicle.wheel_omega)))


def _step(params, state, action):
    from env.robotaxi import RobotaxiEnv
    return RobotaxiEnv.step(None, state, action, params)
