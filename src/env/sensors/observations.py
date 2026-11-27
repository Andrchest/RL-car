"""Observation assembly: LiDAR + goal GPS + ego motion.

The vector is fixed at **43** floats for the default 32-ray configuration::

    index 0..31   lidar[32]                 distances / max_range, in [0, 1]
    index 32      goal_distance             distance / goal_distance_scale
    index 33..34  goal_direction            cos, sin of the bearing relative to heading
    index 35..36  body_velocity             v_long / speed_scale, v_lat / speed_scale
    index 37      yaw_rate                  yaw_rate / yaw_rate_scale
    index 38      steering_angle            steering_angle / max_steering_angle
    index 39..42  wheel_angular_velocity    omega * r / speed_scale (4 wheels)

Every component is explicitly one-dimensional so ``as_vector`` can never hit the
original environment's "zero-dimensional arrays cannot be concatenated" bug.

Normalisation constants are part of the observation contract: an RL agent trained
with them expects the same scales later, so they are frozen in
:class:`ObservationParams` instead of being hidden in the formulas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import equinox as eqx
import jax.numpy as jnp

from ..maps.jax_adapter import MapArrays
from ..vehicle.params import VehicleParams
from ..vehicle.state import VehicleState
from . import lidar as lidar_mod

NUM_LIDAR_RAYS = 32
OBSERVATION_SIZE = NUM_LIDAR_RAYS + 1 + 2 + 2 + 1 + 1 + 4  # == 43


@dataclass(frozen=True)
class ObservationParams:
    """Sensor configuration and normalisation scales."""

    num_rays: int = NUM_LIDAR_RAYS
    lidar_max_range: float = 20.0
    goal_distance_scale: float = 50.0
    speed_scale: float = 15.0
    yaw_rate_scale: float = 3.0
    steering_scale: float = 0.55

    @property
    def size(self) -> int:
        return self.num_rays + 11


class Observation(eqx.Module):
    """Structured observation; :meth:`as_vector` gives the flat agent input."""

    lidar: jnp.ndarray
    goal_distance: jnp.ndarray
    goal_direction: jnp.ndarray
    body_velocity: jnp.ndarray
    yaw_rate: jnp.ndarray
    steering_angle: jnp.ndarray
    wheel_angular_velocity: jnp.ndarray

    def as_vector(self) -> jnp.ndarray:
        return jnp.concatenate([
            jnp.atleast_1d(self.lidar).reshape(-1),
            jnp.atleast_1d(self.goal_distance).reshape(-1),
            jnp.atleast_1d(self.goal_direction).reshape(-1),
            jnp.atleast_1d(self.body_velocity).reshape(-1),
            jnp.atleast_1d(self.yaw_rate).reshape(-1),
            jnp.atleast_1d(self.steering_angle).reshape(-1),
            jnp.atleast_1d(self.wheel_angular_velocity).reshape(-1),
        ]).astype(jnp.float32)


def build(vehicle: VehicleState, map_arrays: MapArrays, vehicle_params: VehicleParams,
          params: ObservationParams) -> Tuple[Observation, Dict[str, jnp.ndarray]]:
    """Assemble the observation plus raw (unnormalised) diagnostics."""
    scan = lidar_mod.cast(vehicle.position, vehicle.heading, map_arrays,
                          params.num_rays, params.lidar_max_range)

    delta = map_arrays.goal_position - vehicle.position
    distance = jnp.linalg.norm(delta)
    bearing = jnp.arctan2(delta[1], delta[0]) - vehicle.heading
    direction = jnp.stack([jnp.cos(bearing), jnp.sin(bearing)])

    speed_scale = max(params.speed_scale, 1e-6)
    obs = Observation(
        lidar=scan["normalised"],
        goal_distance=jnp.atleast_1d(distance / params.goal_distance_scale),
        goal_direction=direction,
        body_velocity=jnp.stack([vehicle.v_long / speed_scale,
                                 vehicle.v_lat / speed_scale]),
        yaw_rate=jnp.atleast_1d(vehicle.yaw_rate / params.yaw_rate_scale),
        steering_angle=jnp.atleast_1d(vehicle.steering_angle /
                                      max(params.steering_scale, 1e-6)),
        wheel_angular_velocity=vehicle.wheel_omega * vehicle_params.wheel_radius /
        speed_scale,
    )
    diagnostics = {
        "lidar_distance": scan["distance"],
        "lidar_directions": scan["directions"],
        "goal_distance": distance,
        "goal_bearing": bearing,
    }
    return obs, diagnostics
