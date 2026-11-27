"""Vehicle dynamics: substep integration of the four-wheel model.

One call to :func:`simulate_step` performs one *external* simulation step
(``dt = 1/60 s``) as ``substeps`` physics substeps of ``dt/substeps`` each, with
collision resolution after every substep.  The substep loop is a plain Python
loop over a *static* count, so it is unrolled at trace time and the whole step
is a single jitted computation.

Integration order inside a substep (semi-implicit Euler):

1. update the steering angle towards its command (rate limited),
2. Ackermann angles for the four wheels,
3. contact-point velocities -> slip -> tyre forces (friction circle),
4. wheel torques (drive on the rear axle, brake on all four) -> wheel spin,
5. body force/torque sums -> accelerations (including the body-frame
   Coriolis terms ``+w*v_lat`` and ``-w*v_long``),
6. resistances (rolling + aero) applied as a velocity decrement that can never
   reverse the motion,
7. speed limit,
8. pose integration with the *new* velocities,
9. collision impulses and depenetration.
"""

from __future__ import annotations

from typing import Tuple

import equinox as eqx
import jax
import jax.numpy as jnp

from ..maps.jax_adapter import MapArrays
from . import collisions as collisions_mod
from .collisions import CollisionParams
from .params import VehicleParams
from .state import VehicleState
from .steering import (clip_action, update_steering, wheel_steering_angles)
from .tires import contact_velocities, slip_quantities, tire_forces, \
    forces_in_body_frame, yaw_torque, wheel_positions

#: Which wheels receive drive torque (rear axle, RWD).
REAR_MASK = jnp.array([0.0, 0.0, 1.0, 1.0], dtype=jnp.float32)
#: Which wheels receive brake torque.
ALL_WHEELS = jnp.ones((4,), dtype=jnp.float32)


def longitudinal_mode(velocity_long: jnp.ndarray, throttle: jnp.ndarray,
                      params: VehicleParams) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Split the longitudinal command into ``(brake_command, drive_command)``.

    The action is a single signed command: positive drives forward, negative
    drives backward.  A command that *opposes* the current motion brakes first
    and only becomes traction once the car is nearly stopped, which is what
    makes ``+10 m/s`` plus ``-1`` decelerate to zero **before** reversing
    instead of flipping the sign of the velocity.

    ``direction_hysteresis`` (m/s) is the band around zero in which the mode is
    allowed to switch; without it a command opposite to a nearly-zero velocity
    would chatter between braking and driving every substep.
    """
    moving_forward = velocity_long > params.direction_hysteresis
    moving_backward = velocity_long < -params.direction_hysteresis
    wants_forward = throttle > 0.0
    opposing = jnp.where(wants_forward, moving_backward, moving_forward)
    brake_command = jnp.where(opposing, jnp.abs(throttle), 0.0)
    drive_command = jnp.where(opposing, 0.0, throttle)
    return brake_command, drive_command


def wheel_torques(state: VehicleState, throttle: jnp.ndarray,
                  params: VehicleParams, dt: float
                  ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Drive + brake torque per wheel (N m) and a "braking" flag.

    ``drive_command`` is signed: the rear wheels receive a negative torque in
    reverse, so wheel speed, slip and tyre force all work the same way in both
    directions.

    Braking may only *reduce* the wheel speed: the torque is clipped to the value
    that stops the wheel within this substep, so a braked wheel never starts
    spinning the other way on its own.
    """
    throttle = jnp.clip(throttle, -1.0, 1.0)
    brake_command, drive_command = longitudinal_mode(state.v_long, throttle,
                                                     params)
    drive = drive_command * params.max_drive_torque * REAR_MASK
    brake_mag = brake_command * params.max_brake_torque * ALL_WHEELS
    stop = jnp.abs(state.wheel_omega) * params.wheel_inertia / dt
    brake = -jnp.sign(state.wheel_omega) * jnp.minimum(brake_mag, stop)
    return drive + brake, brake_command > 0.0


def integrate_wheel_omega(state: VehicleState, slip: dict, torque: jnp.ndarray,
                          params: VehicleParams, dt: float,
                          wheel_substeps: int = 8) -> tuple:
    """Integrate wheel spin and return the same mean forces for the body.

    The wheel time constant (``I / (mu Fz r)`` ~ 0.5 ms) is an order of
    magnitude shorter than the body one, so a single explicit Euler update at
    ``dt/4`` oscillates at low speed.  Sub-cycling the *wheel* equation (not the
    body) is the standard remedy and keeps the update explicit and cheap.
    """
    h = dt / float(wheel_substeps)
    v_long_w = slip["v_long_w"]
    denom = jnp.maximum(jnp.abs(v_long_w), params.slip_speed_eps)
    def cycle(carry, _):
        omega, sum_fx, sum_fy = carry
        kappa = (omega * params.wheel_radius - v_long_w) / denom
        forces = tire_forces(kappa, slip["alpha"], params)
        omega = omega + (torque - forces["fx"] * params.wheel_radius) / \
            params.wheel_inertia * h
        return (omega, sum_fx + forces["fx"], sum_fy + forces["fy"]), None

    zero = jnp.zeros_like(state.wheel_omega)
    (omega, sum_fx, sum_fy), _ = jax.lax.scan(
        cycle, (state.wheel_omega, zero, zero), None, length=wheel_substeps)
    return omega, sum_fx / wheel_substeps, sum_fy / wheel_substeps


def resistance(velocity_long: jnp.ndarray, velocity_lat: jnp.ndarray,
               params: VehicleParams, dt: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Rolling + aero resistance as a velocity decrement (never reverses motion)."""
    speed = jnp.hypot(velocity_long, velocity_lat)
    force = params.rolling_resistance * params.mass * params.gravity + \
        params.drag_coefficient * speed * speed
    dv = force * dt / params.mass
    factor = jnp.maximum(1.0 - dv / jnp.maximum(speed, 1e-6), 0.0)
    # At (numerically) zero speed the factor is irrelevant: the velocity is
    # already zero, so no force can be generated.
    factor = jnp.where(speed > 1e-5, factor, 1.0)
    return velocity_long * factor, velocity_lat * factor


def substep_physics(state: VehicleState, action: jnp.ndarray,
                    params: VehicleParams, dt: float) -> Tuple[VehicleState, dict]:
    """One physics substep without collision handling."""
    action = clip_action(action)
    throttle = action[0]
    steering_cmd = action[1]

    # 1. steering actuator
    target = steering_cmd * params.max_steering_angle
    steering = update_steering(state.steering_angle, target, dt, params)
    state = eqx.tree_at(lambda s: s.steering_angle, state, steering)

    # 2. wheel geometry
    angles = wheel_steering_angles(steering, params)
    positions = wheel_positions(params)

    # 3-4. slips, tyre forces, wheel spin
    slip = slip_quantities(state, positions, angles, params)
    forces = tire_forces(slip["kappa"], slip["alpha"], params)
    torque, braking = wheel_torques(state, throttle, params, dt)
    omega, mean_fx, mean_fy = integrate_wheel_omega(state, slip, torque, params, dt)
    # A brake can only *remove* rotational energy: it must never reverse a
    # wheel.  Without this clamp the tyre reaction torque of a locked wheel
    # winds the wheel up in the opposite direction and the car creeps forward
    # instead of standing still after braking.  It must not be applied while
    # *driving* (forward or reverse) -- there the drive torque is supposed to
    # take the wheel through zero.
    reversed_sign = (jnp.sign(omega) != jnp.sign(state.wheel_omega)) & \
        (jnp.abs(state.wheel_omega) > 1e-6) & (jnp.abs(omega) > 1e-6)
    omega = jnp.where(braking & reversed_sign, 0.0, omega)
    state = eqx.tree_at(lambda s: s.wheel_omega, state, omega)

    # 5. body force and yaw torque
    forces_body = forces_in_body_frame(mean_fx, mean_fy, angles)
    total = jnp.sum(forces_body, axis=0)
    mz = yaw_torque(forces_body, positions)

    acc_long = total[0] / params.mass + state.yaw_rate * state.v_lat
    acc_lat = total[1] / params.mass - state.yaw_rate * state.v_long
    acc_yaw = mz / params.inertia_z

    v_long = state.v_long + acc_long * dt
    v_lat = state.v_lat + acc_lat * dt
    yaw_rate = state.yaw_rate + acc_yaw * dt

    # 6. resistances
    v_long, v_lat = resistance(v_long, v_lat, params, dt)

    # 7. speed limits (safety envelope, not the primary physics)
    #    Forward and reverse have separate limits; the asymmetric clamp keeps
    #    the sign of the longitudinal velocity, so it can never flip the
    #    direction of travel.
    v_long = jnp.clip(v_long, -params.max_reverse_speed, params.max_forward_speed)
    speed = jnp.hypot(v_long, v_lat)
    scale = jnp.where(speed > params.max_speed, params.max_speed / speed, 1.0)
    v_long = v_long * scale
    v_lat = v_lat * scale

    # 8. pose
    heading = state.heading + yaw_rate * dt
    cos_h, sin_h = jnp.cos(heading), jnp.sin(heading)
    x = state.x + (v_long * cos_h - v_lat * sin_h) * dt
    y = state.y + (v_long * sin_h + v_lat * cos_h) * dt

    rotation = jnp.mod(state.wheel_rotation + state.wheel_omega * dt,
                       2.0 * jnp.pi)

    new_state = VehicleState(
        x=x, y=y, heading=heading, v_long=v_long, v_lat=v_lat,
        yaw_rate=yaw_rate, steering_angle=steering, wheel_omega=omega,
        wheel_rotation=rotation,
    )
    diag = {
        "acc_long": acc_long,
        "acc_lat": acc_lat,
        "acc_yaw": acc_yaw,
        "kappa": slip["kappa"],
        "alpha": slip["alpha"],
        "fx": mean_fx,
        "fy": mean_fy,
        "slip": forces["slip"],
        "saturation": forces["utilization"],
        "wheel_steering_angles": angles,
        "wheel_positions": positions,
        "forces_body": forces_body,
        "wheel_torque": torque,
        "wheel_contact_speed": slip["v_long_w"],
        "braking": braking,
    }
    return new_state, diag


def simulate_step(state: VehicleState, action: jnp.ndarray, map_arrays: MapArrays,
                  params: VehicleParams, cp: CollisionParams,
                  dt: float, substeps: int) -> Tuple[VehicleState, dict]:
    """One external step: ``substeps`` physics substeps with collisions."""
    sub_dt = dt / float(substeps)
    last: dict = {}
    total_contacts = jnp.asarray(0, dtype=jnp.int32)
    max_impulse = jnp.asarray(0.0, dtype=jnp.float32)
    max_penetration = jnp.asarray(0.0, dtype=jnp.float32)
    max_contact_penetration = jnp.asarray(0.0, dtype=jnp.float32)
    representative = None
    # Distance to the goal is sampled on *every* substep so that crossing the
    # goal between substeps can never be lost (spec: termination must not be
    # missed between physics steps).
    min_goal_distance = jnp.linalg.norm(state.position - map_arrays.goal_position)

    for _ in range(int(substeps)):
        state, last = substep_physics(state, action, params, sub_dt)
        state, cdiag = collisions_mod.resolve(state, map_arrays, params, cp)
        total_contacts = total_contacts + cdiag["contact_count"]
        choose = (cdiag["impulse"] > max_impulse) | ((total_contacts == cdiag["contact_count"]) & (cdiag["contact_count"] > 0))
        if representative is None:
            representative = cdiag
        else:
            representative = jax.tree_util.tree_map(
                lambda old, new: jnp.where(choose, new, old), representative, cdiag)
        max_impulse = jnp.maximum(max_impulse, cdiag["impulse"])
        max_penetration = jnp.maximum(max_penetration, cdiag["penetration"])
        max_contact_penetration = jnp.maximum(max_contact_penetration, cdiag["max_penetration"])
        min_goal_distance = jnp.minimum(
            min_goal_distance,
            jnp.linalg.norm(state.position - map_arrays.goal_position))
        last = dict(last)
        last.update(
            contact_normals=representative["contact_normals"],
            contact_points=representative["contact_points"],
            contact_depths=representative["contact_depths"],
            contact_active=representative["contact_active"],
            residual_contact_count=cdiag["residual_contact_count"],
            residual_penetration=cdiag["penetration"],
            penetration=max_penetration,
            max_contact_penetration=max_contact_penetration,
        )

    last = dict(last)
    last["intra_step_contacts"] = total_contacts
    last["impulse"] = max_impulse
    last["min_goal_distance"] = min_goal_distance
    return state, last
