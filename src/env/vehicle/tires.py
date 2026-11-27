"""Tyre model: contact-point kinematics, slip, and force with a friction circle.

Model (documented simplification, see ``docs/PHYSICS.md``)
---------------------------------------------------------
1. The contact point of wheel ``i`` moves with
   ``v = (v_long - yaw_rate * y_w, v_lat + yaw_rate * x_w)`` in the body frame.
2. That velocity is rotated into the wheel frame by the wheel's own steering
   angle.
3. Slip ratio and slip angle use regularised denominators so that they stay
   finite at standstill::

       kappa = (omega * r - v_long_w) / max(|v_long_w|, slip_speed_eps)
       alpha = atan2(v_lat_w, max(|v_long_w|, slip_speed_eps))

4. Both slips are normalised by their peak values and combined into one slip
   magnitude ``s = hypot(kappa / kappa_peak, -alpha / alpha_peak)``.  The force
   magnitude is ``mu * Fz * min(s, 1)`` and its direction is the (negative)
   slip direction.  This gives the linear tyre in the small-slip regime, a
   saturation at the friction limit, and an *elliptical* friction circle for
   combined slip in one expression -- no clamps fighting each other.

Vertical load is the constant ``m g / 4``; no load transfer is modelled in v1.
"""

from __future__ import annotations

import jax.numpy as jnp

from .params import VehicleParams
from .state import VehicleState


def wheel_positions(params: VehicleParams) -> jnp.ndarray:
    """``(4, 2)`` wheel positions in the body frame (FL, FR, RL, RR)."""
    half_l = 0.5 * params.wheelbase
    half_t = 0.5 * params.track_width
    return jnp.array([
        [half_l, half_t],
        [half_l, -half_t],
        [-half_l, half_t],
        [-half_l, -half_t],
    ], dtype=jnp.float32)


def contact_velocities(state: VehicleState,
                       positions: jnp.ndarray) -> jnp.ndarray:
    """``(4, 2)`` velocity of each contact point, in the body frame."""
    x_w = positions[:, 0]
    y_w = positions[:, 1]
    v_x = state.v_long - state.yaw_rate * y_w
    v_y = state.v_lat + state.yaw_rate * x_w
    return jnp.stack([v_x, v_y], axis=1)


def slip_quantities(state: VehicleState, positions: jnp.ndarray,
                    wheel_angles: jnp.ndarray,
                    params: VehicleParams) -> dict:
    """Longitudinal/lateral wheel velocities plus slip ratio and slip angle."""
    v = contact_velocities(state, positions)
    c = jnp.cos(wheel_angles)
    s = jnp.sin(wheel_angles)
    v_long_w = c * v[:, 0] + s * v[:, 1]
    v_lat_w = -s * v[:, 0] + c * v[:, 1]

    denom = jnp.maximum(jnp.abs(v_long_w), params.slip_speed_eps)
    surface_speed = state.wheel_omega * params.wheel_radius
    kappa = (surface_speed - v_long_w) / denom
    alpha = jnp.arctan2(v_lat_w, denom)
    return {
        "v_long_w": v_long_w,
        "v_lat_w": v_lat_w,
        "kappa": kappa,
        "alpha": alpha,
        "surface_speed": surface_speed,
    }


def tire_forces(kappa: jnp.ndarray, alpha: jnp.ndarray,
                params: VehicleParams) -> dict:
    """Wheel-frame tyre forces ``(4,)`` acting **on the car**, plus diagnostics."""
    sx = kappa / params.kappa_peak
    sy = -alpha / params.alpha_peak
    slip = jnp.hypot(sx, sy)

    limit = params.max_tire_force                       # mu * Fz
    magnitude = limit * jnp.minimum(slip, 1.0)
    inv = magnitude / jnp.maximum(slip, 1e-6)

    fx = inv * sx
    fy = inv * sy
    return {
        "fx": fx,
        "fy": fy,
        "slip": slip,                                    # normalised slip magnitude
        "utilization": jnp.minimum(slip, 1.0),            # fraction of mu*Fz in use
        "saturated": slip >= 1.0,
    }


def forces_in_body_frame(fx_wheel: jnp.ndarray, fy_wheel: jnp.ndarray,
                         wheel_angles: jnp.ndarray) -> jnp.ndarray:
    """Rotate per-wheel tyre forces from the wheel frame into the body frame."""
    c = jnp.cos(wheel_angles)
    s = jnp.sin(wheel_angles)
    fx = c * fx_wheel - s * fy_wheel
    fy = s * fx_wheel + c * fy_wheel
    return jnp.stack([fx, fy], axis=1)


def yaw_torque(forces_body: jnp.ndarray, positions: jnp.ndarray) -> jnp.ndarray:
    """``Mz = sum(x_w * Fy - y_w * Fx)`` about the centre of mass."""
    return jnp.sum(positions[:, 0] * forces_body[:, 1] -
                   positions[:, 1] * forces_body[:, 0])
