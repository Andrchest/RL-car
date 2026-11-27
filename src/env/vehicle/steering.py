"""Steering: action clipping, actuator slew rate and Ackermann geometry.

The control input is a *target* for the front-wheel centre angle, not an
instantaneous angle.  The actuator moves towards it at ``steering_rate`` rad/s,
which is what makes the car feel like it has a steering rack instead of a
switch.

Ackermann geometry
------------------
With wheelbase ``L`` and track width ``T``, a centre angle ``delta`` corresponds
to a curvature ``k = tan(delta) / L``.  A wheel mounted at lateral offset
``y_w`` (+left) travels on a circle of radius ``R - y_w`` where ``R = 1 / k``,
so its own angle is::

    delta_w = atan2(tan(delta), 1 - y_w * tan(delta) / L)

For a left turn (``delta > 0``) the left wheel (``y_w = +T/2``) has the larger
angle -- the inner wheel turns more, as required.  The ``atan2`` form never
divides by zero and stays in ``(-pi/2, pi/2)`` even for absurd inputs, so no
special case at ``delta == 0`` is needed.
"""

from __future__ import annotations

import jax.numpy as jnp

from .params import VehicleParams

#: Wheel index convention used everywhere: FL, FR, RL, RR.
WHEEL_NAMES = ("front_left", "front_right", "rear_left", "rear_right")
#: Lateral offsets (body frame, +left) per wheel; longitudinal comes from the wheelbase.
WHEEL_LATERAL_SIGN = (1.0, -1.0, 1.0, -1.0)
FRONT_WHEELS = jnp.array([True, True, False, False])


def clip_action(action: jnp.ndarray) -> jnp.ndarray:
    """Clip a raw action to ``[-1, 1]`` and replace non-finite values by zero."""
    a = jnp.asarray(action, dtype=jnp.float32).reshape(-1)
    if a.shape[0] < 2:
        a = jnp.concatenate([a, jnp.zeros((2 - a.shape[0],), dtype=jnp.float32)])
    a = jnp.where(jnp.isfinite(a), a, 0.0)
    return jnp.clip(a[:2], -1.0, 1.0)


def throttle_brake(action: jnp.ndarray) -> jnp.ndarray:
    return clip_action(action)[0]


def steering_input(action: jnp.ndarray) -> jnp.ndarray:
    return clip_action(action)[1]


def target_steering_angle(steering: jnp.ndarray, params: VehicleParams) -> jnp.ndarray:
    """Map the ``[-1, 1]`` steering command to a target centre angle (rad)."""
    return jnp.clip(jnp.asarray(steering, dtype=jnp.float32), -1.0, 1.0) * \
        params.max_steering_angle


def update_steering(current: jnp.ndarray, target: jnp.ndarray, dt: float,
                    params: VehicleParams) -> jnp.ndarray:
    """Move the actual steering angle towards ``target`` at a bounded rate."""
    delta = jnp.clip(target - current, -params.steering_rate * dt,
                     params.steering_rate * dt)
    return jnp.clip(current + delta, -params.max_steering_angle,
                    params.max_steering_angle)


def ackermann_angles(center_angle: jnp.ndarray,
                     params: VehicleParams) -> jnp.ndarray:
    """Front-left and front-right steering angles for a centre angle.

    Centre angles beyond the feasible range (curvature radius smaller than half
    the track width) are clamped: the Ackermann construction degenerates there
    and would return wheel angles above 90 degrees.  The actuator limit
    (``max_steering_angle`` = 0.55 rad) never reaches this range, so the clamp is
    a numerical guard, not a driving restriction.
    """
    max_feasible = jnp.arctan(0.8 * params.wheelbase / (0.5 * params.track_width))
    center_angle = jnp.clip(center_angle, -max_feasible, max_feasible)
    tan_d = jnp.tan(center_angle)
    half_track = 0.5 * params.track_width
    denom_left = 1.0 - half_track * tan_d / params.wheelbase
    denom_right = 1.0 + half_track * tan_d / params.wheelbase
    # Keep the denominators away from zero: an extremely tight geometric turn
    # degenerates to a 90 degree wheel instead of exploding.
    eps = 1e-3
    left = jnp.arctan2(tan_d, jnp.where(jnp.abs(denom_left) < eps,
                                        jnp.sign(denom_left + eps) * eps, denom_left))
    right = jnp.arctan2(tan_d, jnp.where(jnp.abs(denom_right) < eps,
                                         jnp.sign(denom_right + eps) * eps, denom_right))
    return jnp.stack([left, right])


def wheel_steering_angles(center_angle: jnp.ndarray,
                          params: VehicleParams) -> jnp.ndarray:
    """Steering angle of all four wheels (rear wheels never turn)."""
    front = ackermann_angles(center_angle, params)
    return jnp.concatenate([front, jnp.zeros((2,), dtype=jnp.float32)])
