"""``RobotaxiEnv`` — the Assignment 1 environment.

It subclasses the original :class:`env.base.BaseEnv` and keeps its method
contract (``init_params`` / ``reset`` / ``step`` / ``get_observation``) but
replaces the point-mass transition with the four-wheel vehicle model, removes
the "collision ends the episode" rule, and adds observations, rewards and
episode bookkeeping.

State layout
------------
Everything that changes per step lives in :class:`RobotaxiState` (a pytree):
the vehicle state, the map arrays, the episode counters and the latched
``goal_reached`` flag.  The map is *dynamic* data, so switching maps never
recompiles the step (only the small frozen config in :class:`RobotaxiParams` is
a static ``jax.jit`` argument).

Contract of ``step``
--------------------
``(observation, new_state, reward, done, info)`` — the same tuple order as
``BaseEnv.step``.  ``done`` is true on goal arrival and on timeout; the timeout
case is also flagged as ``info["truncated"] = True``.  Collisions use an OBB;
there is no swept CCD guarantee for arbitrary configurations.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Dict, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp

from .base import BaseEnv
from .maps.jax_adapter import MapArrays, to_arrays
from .maps.schema import GOAL_RADIUS, MapSpec
from .rewards import RewardParams, compute as compute_reward
from .sensors.observations import Observation, ObservationParams, build as build_obs
from .vehicle.collisions import CollisionParams
from .vehicle.dynamics import simulate_step
from .vehicle.params import VehicleParams
from .vehicle.state import VehicleState

#: Reason codes reported in ``info["done_reason"]``.
DONE_RUNNING = 0
DONE_GOAL = 1
DONE_TIMEOUT = 2


@dataclass(frozen=True)
class RobotaxiParams:
    """Frozen configuration: the only static argument of the jitted step."""

    vehicle: VehicleParams = field(default_factory=VehicleParams)
    collision: CollisionParams = field(default_factory=CollisionParams)
    reward: RewardParams = field(default_factory=RewardParams)
    observation: ObservationParams = field(default_factory=ObservationParams)
    #: External simulation step (s).  The physics runs ``substeps`` times per step.
    dt: float = 1.0 / 60.0
    substeps: int = 4
    #: Episode limits.  60 s at 60 Hz == 3600 steps.
    max_episode_time: float = 60.0
    max_episode_steps: int = 3600

    def with_reward_mode(self, mode: str | int) -> "RobotaxiParams":
        return replace(self, reward=self.reward.with_mode(mode))


class RobotaxiState(eqx.Module):
    """Full environment state (pytree)."""

    vehicle: VehicleState
    map: MapArrays
    #: Step counter (int) and physical time (s, float).
    time: jnp.ndarray
    sim_time: jnp.ndarray
    #: Distance to the goal at the end of the previous step (reward shaping).
    prev_goal_distance: jnp.ndarray
    #: Latched: the goal has been reached during this episode.
    goal_reached: jnp.ndarray
    #: Accumulated reward (telemetry convenience; not used by physics).
    episode_return: jnp.ndarray
    collision_count: jnp.ndarray
    last_collision_impulse: jnp.ndarray


def _initial_state(map_arrays: MapArrays,
                   initial_speed: float = 0.0,
                   vehicle_params: VehicleParams = VehicleParams()) -> RobotaxiState:
    start = map_arrays.start_pose
    vehicle = VehicleState.create(
        x=start[0], y=start[1], heading=start[2], v_long=initial_speed,
        wheel_omega=jnp.full((4,), initial_speed / vehicle_params.wheel_radius))
    distance = jnp.linalg.norm(vehicle.position - map_arrays.goal_position)
    return RobotaxiState(
        vehicle=vehicle,
        map=map_arrays,
        time=jnp.asarray(0, dtype=jnp.int32),
        sim_time=jnp.asarray(0.0, dtype=jnp.float32),
        prev_goal_distance=jnp.asarray(distance, dtype=jnp.float32),
        goal_reached=jnp.asarray(False),
        episode_return=jnp.asarray(0.0, dtype=jnp.float32),
        collision_count=jnp.asarray(0, dtype=jnp.int32),
        last_collision_impulse=jnp.asarray(0.0, dtype=jnp.float32),
    )


class RobotaxiEnv(BaseEnv):
    """Four-wheel vehicle environment built on top of :class:`BaseEnv`."""

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @staticmethod
    def init_params(key: Any = None, map_spec: Optional[MapSpec] = None,
                    params: Optional[RobotaxiParams] = None,
                    initial_speed: float = 0.0,
                    **overrides: Any) -> Tuple[RobotaxiParams, RobotaxiState]:
        """Build ``(params, init_state)`` for a map.

        ``key`` is accepted for API compatibility with :class:`BaseEnv`; the
        environment itself is deterministic and does not consume randomness
        (stochasticity belongs to the map generator or to a future RL layer).
        """
        if map_spec is None:
            raise ValueError("init_params requires a MapSpec (or use "
                             "RobotaxiEnv.init_params_from_file)")
        if params is None:
            params = RobotaxiParams(**overrides)
        elif overrides:
            params = replace(params, **overrides)
        map_arrays = to_arrays(map_spec)
        return params, _initial_state(map_arrays, initial_speed, params.vehicle)

    @staticmethod
    def init_params_from_file(path: Any, params: Optional[RobotaxiParams] = None,
                              initial_speed: float = 0.0,
                              **overrides: Any
                              ) -> Tuple[RobotaxiParams, RobotaxiState]:
        from .maps.serialization import load_map
        return RobotaxiEnv.init_params(key=None, map_spec=load_map(path),
                                       params=params, initial_speed=initial_speed,
                                       **overrides)

    @staticmethod
    def load_map_into_state(state: RobotaxiState, map_spec: MapSpec,
                            initial_speed: float = 0.0,
                            vehicle_params: VehicleParams = VehicleParams()) -> RobotaxiState:
        """Replace the map (and reset the episode) without recompiling."""
        return _initial_state(to_arrays(map_spec), initial_speed, vehicle_params)

    # ------------------------------------------------------------------ #
    # BaseEnv-compatible API
    # ------------------------------------------------------------------ #
    @staticmethod
    @partial(jax.jit, static_argnames=("params",))
    def reset(key: Any, params: RobotaxiParams,
              init_state: Optional[RobotaxiState] = None
              ) -> Tuple[Observation, RobotaxiState]:
        """Return the observation and the (unchanged) initial state."""
        if init_state is None:
            raise ValueError("reset requires an init_state (see init_params); "
                             "the map lives in the state, not in params")
        obs, _ = RobotaxiEnv.get_observation(init_state, params)
        return obs, init_state

    @staticmethod
    @partial(jax.jit, static_argnames=("params",))
    def step(key: Any, env_state: RobotaxiState, action: jnp.ndarray,
             params: RobotaxiParams
             ) -> Tuple[Observation, RobotaxiState, jnp.ndarray, jnp.ndarray,
                        Dict[str, Any]]:
        """Advance the simulation by one external step."""
        # An episode that already finished must not keep simulating or paying
        # reward until the caller resets it.
        time_up_before = (env_state.time >= params.max_episode_steps) | \
            (env_state.sim_time >= params.max_episode_time - 1e-3)
        frozen = env_state.goal_reached | time_up_before

        vehicle, diag = simulate_step(
            env_state.vehicle, action, env_state.map, params.vehicle,
            params.collision, params.dt, params.substeps)

        # A terminated episode must not keep moving, so freeze the physical
        # state as soon as the goal/time limit is hit.
        vehicle = jax.tree_util.tree_map(
            lambda old, new: jnp.where(frozen, old, new),
            env_state.vehicle, vehicle)
        diag = dict(diag)
        for name in ("intra_step_contacts", "impulse", "penetration",
                     "max_contact_penetration", "residual_penetration",
                     "residual_contact_count", "contact_active", "contact_depths"):
            diag[name] = jnp.where(frozen, jnp.zeros_like(diag[name]), diag[name])

        min_distance = jnp.where(frozen, env_state.prev_goal_distance,
                                 diag["min_goal_distance"])
        goal_now = min_distance < env_state.map.goal_radius
        goal_reached = env_state.goal_reached | (goal_now & ~frozen)

        new_time = jnp.where(frozen, env_state.time, env_state.time + 1).astype(jnp.int32)
        new_sim_time = jnp.where(frozen, env_state.sim_time,
                                 env_state.sim_time + params.dt)
        timeout_now = ((new_time >= params.max_episode_steps) |
                       (new_sim_time >= params.max_episode_time - 1e-3)) & ~goal_reached

        start_distance = jnp.linalg.norm(env_state.vehicle.position - env_state.map.goal_position)
        end_distance = jnp.linalg.norm(vehicle.position - env_state.map.goal_position)
        contacts = (diag["intra_step_contacts"] > 0) & ~frozen
        reward, terms = compute_reward(
            start_distance, end_distance, goal_now,
            frozen, params.reward, params.dt, contacts,
            (env_state.collision_count > 0) | contacts, goal_reached | timeout_now)
        reward = jnp.where(frozen, 0.0, reward)

        collision_count = env_state.collision_count + contacts.astype(jnp.int32)
        last_impulse = jnp.where(contacts > 0, diag["impulse"],
                                 env_state.last_collision_impulse)

        new_state = RobotaxiState(
            vehicle=vehicle,
            map=env_state.map,
            time=new_time,
            sim_time=new_sim_time,
            prev_goal_distance=jnp.where(frozen, env_state.prev_goal_distance,
                                         end_distance).astype(jnp.float32),
            goal_reached=goal_reached,
            episode_return=(env_state.episode_return + reward).astype(jnp.float32),
            collision_count=collision_count,
            last_collision_impulse=last_impulse.astype(jnp.float32),
        )

        done = goal_reached | timeout_now
        obs, obs_diag = RobotaxiEnv.get_observation(new_state, params)

        info = RobotaxiEnv._build_info(new_state, params, obs_diag, diag, terms,
                                       reward, done, goal_now, timeout_now)
        return obs, new_state, reward, done, info

    @staticmethod
    @partial(jax.jit, static_argnames=("params",))
    def get_observation(env_state: RobotaxiState, params: RobotaxiParams
                        ) -> Tuple[Observation, Dict[str, jnp.ndarray]]:
        """Agent observation (43 floats) and raw sensor diagnostics."""
        return build_obs(env_state.vehicle, env_state.map, params.vehicle,
                         params.observation)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def observation_size(params: RobotaxiParams) -> int:
        return params.observation.size

    @staticmethod
    def _build_info(state: RobotaxiState, params: RobotaxiParams,
                    obs_diag: Dict[str, jnp.ndarray], diag: Dict[str, jnp.ndarray],
                    terms: Dict[str, jnp.ndarray], reward: jnp.ndarray,
                    done: jnp.ndarray, goal_now: jnp.ndarray,
                    timeout_now: jnp.ndarray) -> Dict[str, Any]:
        vehicle = state.vehicle
        reason = jnp.where(state.goal_reached, DONE_GOAL,
                           jnp.where(done, DONE_TIMEOUT, DONE_RUNNING)).astype(jnp.int32)
        return {
            # episode bookkeeping
            "time": state.time,
            "sim_time": state.sim_time,
            "reward": reward,
            "episode_return": state.episode_return,
            "reward_terms": terms,
            "done_reason": reason,
            "truncated": timeout_now,
            "goal_reached": state.goal_reached,
            "goal_distance": obs_diag["goal_distance"],
            "min_goal_distance": diag["min_goal_distance"],
            # vehicle telemetry
            "x": vehicle.x,
            "y": vehicle.y,
            "heading": vehicle.heading,
            "speed": vehicle.speed,
            "v_long": vehicle.v_long,
            "v_lat": vehicle.v_lat,
            "yaw_rate": vehicle.yaw_rate,
            "steering_angle": vehicle.steering_angle,
            "wheel_omega": vehicle.wheel_omega,
            "wheel_rotation": vehicle.wheel_rotation,
            "acc_long": diag["acc_long"],
            "acc_lat": diag["acc_lat"],
            "wheel_slip_ratio": diag["kappa"],
            "wheel_slip_angle": diag["alpha"],
            "wheel_forces": diag["forces_body"],
            "wheel_steering_angles": diag["wheel_steering_angles"],
            "tire_saturation": diag["saturation"],
            # collisions
            "collision_count": state.collision_count,
            "last_collision_impulse": state.last_collision_impulse,
            "contact_normals": diag["contact_normals"],
            "contact_points": diag["contact_points"],
            "contact_depths": diag["contact_depths"],
            "contact_active": diag["contact_active"],
            "contact_count": diag["intra_step_contacts"],
            "contact_occurred": diag["intra_step_contacts"] > 0,
            "contact_impulse": diag["impulse"],
            "residual_contact_count": diag["residual_contact_count"],
            "penetration": diag["penetration"],
            "max_contact_penetration": diag["max_contact_penetration"],
            "residual_penetration": diag["residual_penetration"],
            # sensors (debug)
            "lidar_distance": obs_diag["lidar_distance"],
            "lidar_directions": obs_diag["lidar_directions"],
            "goal_bearing": obs_diag["goal_bearing"],
            # map (debug overlay)
            "goal_position": state.map.goal_position,
            "goal_radius": state.map.goal_radius,
        }
