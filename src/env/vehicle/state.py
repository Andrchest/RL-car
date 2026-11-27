"""Physical state of the vehicle (the only thing the dynamics integrates)."""

from __future__ import annotations

from typing import Tuple

import equinox as eqx
import jax
import jax.numpy as jnp

NUM_WHEELS = 4


class VehicleState(eqx.Module):
    """Rigid body state plus the four independently rotating wheels.

    Everything is ``float32``; scalars are 0-d arrays so that the whole object is
    a valid JAX pytree (``jit`` / ``vmap`` / ``tree_map`` friendly).
    """

    x: jnp.ndarray              # world position (m)
    y: jnp.ndarray
    heading: jnp.ndarray        # rad, CCW from +x
    v_long: jnp.ndarray         # body-frame longitudinal velocity (m/s)
    v_lat: jnp.ndarray          # body-frame lateral velocity (m/s, +left)
    yaw_rate: jnp.ndarray       # rad/s
    steering_angle: jnp.ndarray  # actual front wheel centre angle (rad)
    wheel_omega: jnp.ndarray    # (4,) angular velocity (rad/s)
    wheel_rotation: jnp.ndarray  # (4,) integrated rotation angle (rad, visual)

    # -- constructors ------------------------------------------------------ #
    @staticmethod
    def create(x: float = 0.0, y: float = 0.0, heading: float = 0.0,
               v_long: float = 0.0, v_lat: float = 0.0, yaw_rate: float = 0.0,
               steering_angle: float = 0.0,
               wheel_omega: jnp.ndarray | None = None) -> "VehicleState":
        omega = (jnp.zeros((NUM_WHEELS,), dtype=jnp.float32) if wheel_omega is None
                 else jnp.asarray(wheel_omega, dtype=jnp.float32))
        return VehicleState(
            x=jnp.asarray(x, dtype=jnp.float32),
            y=jnp.asarray(y, dtype=jnp.float32),
            heading=jnp.asarray(heading, dtype=jnp.float32),
            v_long=jnp.asarray(v_long, dtype=jnp.float32),
            v_lat=jnp.asarray(v_lat, dtype=jnp.float32),
            yaw_rate=jnp.asarray(yaw_rate, dtype=jnp.float32),
            steering_angle=jnp.asarray(steering_angle, dtype=jnp.float32),
            wheel_omega=omega,
            wheel_rotation=jnp.zeros((NUM_WHEELS,), dtype=jnp.float32),
        )

    # -- derived quantities ------------------------------------------------ #
    @property
    def position(self) -> jnp.ndarray:
        return jnp.stack([self.x, self.y])

    @property
    def speed(self) -> jnp.ndarray:
        return jnp.hypot(self.v_long, self.v_lat)

    @property
    def velocity_world(self) -> jnp.ndarray:
        c, s = jnp.cos(self.heading), jnp.sin(self.heading)
        return jnp.stack([c * self.v_long - s * self.v_lat,
                          s * self.v_long + c * self.v_lat])

    def as_diagnostics(self) -> dict:
        return {
            "x": self.x, "y": self.y, "heading": self.heading,
            "v_long": self.v_long, "v_lat": self.v_lat,
            "yaw_rate": self.yaw_rate, "steering_angle": self.steering_angle,
            "speed": self.speed,
            "wheel_omega": self.wheel_omega,
            "wheel_rotation": self.wheel_rotation,
        }

    def is_finite(self) -> jnp.ndarray:
        leaves = jax.tree_util.tree_leaves(self)
        return jnp.all(jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in leaves]))


def world_to_body(vec: jnp.ndarray, heading: jnp.ndarray) -> jnp.ndarray:
    """Rotate a world vector into the body frame."""
    c, s = jnp.cos(heading), jnp.sin(heading)
    return jnp.stack([c * vec[0] + s * vec[1], -s * vec[0] + c * vec[1]])


def body_to_world(vec: jnp.ndarray, heading: jnp.ndarray) -> jnp.ndarray:
    """Rotate a body vector into the world frame."""
    c, s = jnp.cos(heading), jnp.sin(heading)
    return jnp.stack([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]])
