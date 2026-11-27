"""Simulation sessions for the browser simulator.

All physics lives here, in JAX; the browser only sends two floats per frame and
draws whatever it receives.  There is no physics in JavaScript.

A session owns:

* the ``MapSpec`` (so the map can be swapped without a new session),
* the ``RobotaxiParams`` (reward mode, sensors, vehicle),
* the ``RobotaxiState`` (the dynamic state, map included),
* a short trail of past poses for the canvas overlay.

Sessions are kept in a process-local registry guarded by a lock; the simulator
is a single-user local tool, so no persistence is needed.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import jax.numpy as jnp

from env.maps.schema import MapSpec
from env.maps.serialization import to_dict
from env.maps.validation import validate_map
from env.robotaxi import DONE_GOAL, DONE_RUNNING, DONE_TIMEOUT, RobotaxiEnv, RobotaxiParams

#: How many past poses the canvas trail keeps.
TRAIL_LENGTH = 600


def _f(value: Any) -> float:
    return float(np.asarray(value))


def _lf(values: Any) -> List[float]:
    return np.asarray(values).astype(float).ravel().tolist()


@dataclass
class SimSession:
    """One running simulation (its own map, state and configuration)."""

    session_id: str
    spec: MapSpec
    params: RobotaxiParams
    state: Any
    reward_mode: str = "stage1"
    trail: List[Tuple[float, float]] = field(default_factory=list)
    last_info: Dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ------------------------------------------------------------------ #
    # Construction / reconfiguration
    # ------------------------------------------------------------------ #
    @classmethod
    def create(cls, spec: MapSpec, reward_mode: str = "stage1",
               initial_speed: float = 0.0,
               base: Optional[RobotaxiParams] = None) -> "SimSession":
        params = base if base is not None else RobotaxiParams()
        params = params.with_reward_mode(reward_mode)
        params, state = RobotaxiEnv.init_params(None, spec, params=params,
                                                initial_speed=initial_speed)
        # Warm up the jitted step so the first browser frame is not a compile stall.
        RobotaxiEnv.step(None, state, jnp.zeros((2,), dtype=jnp.float32), params)
        session = cls(session_id=uuid.uuid4().hex[:12], spec=spec, params=params,
                      state=state, reward_mode=reward_mode)
        session._reset_trail()
        return session

    def set_map(self, spec: MapSpec, initial_speed: float = 0.0) -> None:
        with self.lock:
            self.spec = spec
            self.state = RobotaxiEnv.load_map_into_state(self.state, spec,
                                                         initial_speed=initial_speed,
                                                         vehicle_params=self.params.vehicle)
            self._reset_trail()

    def set_reward_mode(self, mode: str) -> None:
        with self.lock:
            self.params = self.params.with_reward_mode(mode)
            self.reward_mode = self.params.reward.name
            self.state = RobotaxiEnv.load_map_into_state(self.state, self.spec)

    def set_initial_speed(self, speed: float) -> None:
        with self.lock:
            self.state = RobotaxiEnv.load_map_into_state(self.state, self.spec,
                                                         initial_speed=speed,
                                                         vehicle_params=self.params.vehicle)
            self._reset_trail()

    # ------------------------------------------------------------------ #
    # Simulation
    # ------------------------------------------------------------------ #
    def reset(self) -> Dict[str, Any]:
        with self.lock:
            _, self.state = RobotaxiEnv.reset(None, self.params, self._fresh_state())
            self._reset_trail()
            return self.snapshot()

    def step(self, throttle: float, steering: float, count: int = 1) -> Dict[str, Any]:
        if not 1 <= count <= 16:
            raise ValueError("step count must be between 1 and 16")
        with self.lock:
            action = jnp.asarray([float(throttle), float(steering)],
                                 dtype=jnp.float32)
            rewards = []
            for _ in range(count):
                obs, self.state, reward, done, info = RobotaxiEnv.step(
                    None, self.state, action, self.params)
                rewards.append(_f(reward))
                self.last_info = dict(info)
                self.trail.append((_f(self.state.vehicle.x), _f(self.state.vehicle.y)))
                if bool(done):
                    break
            if len(self.trail) > TRAIL_LENGTH:
                del self.trail[:-TRAIL_LENGTH]
            payload = self.snapshot(obs=obs, reward=reward, done=done, info=info)
            payload["step_rewards"] = rewards
            payload["steps_executed"] = len(rewards)
            return payload

    def _fresh_state(self) -> Any:
        _, state = RobotaxiEnv.init_params(None, self.spec, params=self.params)
        return state

    def _reset_trail(self) -> None:
        self.trail = [(_f(self.state.vehicle.x), _f(self.state.vehicle.y))]

    # ------------------------------------------------------------------ #
    # Serialisation for the frontend
    # ------------------------------------------------------------------ #
    def snapshot(self, obs: Any = None, reward: Any = None, done: Any = None,
                 info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = self.params
        if obs is None:
            obs, obs_diag = RobotaxiEnv.get_observation(self.state, params)
        else:
            _, obs_diag = RobotaxiEnv.get_observation(self.state, params)
        info = info if info is not None else {}
        vehicle = self.state.vehicle
        payload: Dict[str, Any] = {
            "session_id": self.session_id,
            "reward_mode": self.reward_mode,
            "time": int(self.state.time),
            "sim_time": _f(self.state.sim_time),
            "observation": _lf(obs.as_vector()),
            "vehicle": {
                "x": _f(vehicle.x), "y": _f(vehicle.y), "heading": _f(vehicle.heading),
                "speed": _f(vehicle.speed), "v_long": _f(vehicle.v_long),
                "v_lat": _f(vehicle.v_lat), "yaw_rate": _f(vehicle.yaw_rate),
                "steering_angle": _f(vehicle.steering_angle),
                "wheel_omega": _lf(vehicle.wheel_omega),
                "wheel_rotation": _lf(vehicle.wheel_rotation),
                "wheel_steering_angles": _lf(info["wheel_steering_angles"])
                if "wheel_steering_angles" in info else [0.0, 0.0, 0.0, 0.0],
                "wheel_forces": _lf(info["wheel_forces"]) if "wheel_forces" in info
                else [0.0] * 8,
            },
            "lidar": {
                # The rays are cast from the vehicle centre (= centre of mass) in
                # ``sensors.lidar.cast(vehicle.position, ...)``.  The origin is
                # sent with the payload so the canvas cannot draw the rays from
                # anywhere else (the nose, the rear axle, ...).
                "origin": [_f(vehicle.x), _f(vehicle.y)],
                "distance": _lf(obs_diag["lidar_distance"]),
                # (num_rays, 2) unit vectors, one [cos, sin] pair per ray
                "directions": np.asarray(obs_diag["lidar_directions"],
                                         dtype=float).reshape(-1, 2).tolist(),
                "max_range": params.observation.lidar_max_range,
            },
            "goal": {
                "x": _f(self.state.map.goal_position[0]),
                "y": _f(self.state.map.goal_position[1]),
                "radius": _f(self.state.map.goal_radius),
            },
            "body": {
                "length": self.params.vehicle.body_length,
                "width": self.params.vehicle.body_width,
                "wheelbase": self.params.vehicle.wheelbase,
                "track_width": self.params.vehicle.track_width,
                "wheel_radius": self.params.vehicle.wheel_radius,
            },
            "collision_count": int(self.state.collision_count),
            "episode_return": _f(self.state.episode_return),
            "goal_reached": bool(self.state.goal_reached),
            "trail": [[round(x, 3), round(y, 3)] for x, y in self.trail[-TRAIL_LENGTH:]],
        }
        if reward is not None:
            payload["reward"] = _f(reward)
        payload["done"] = bool(done) if done is not None else bool(
            self.state.goal_reached)
        payload["done_reason"] = int(info.get("done_reason", DONE_RUNNING)) if info else (
            DONE_GOAL if bool(self.state.goal_reached) else DONE_RUNNING)
        payload["truncated"] = bool(info.get("truncated", False)) if info else False
        if info:
            payload["reward_terms"] = {k: _f(v) for k, v in info["reward_terms"].items()}
            payload["telemetry"] = {
                "acc_long": _f(info["acc_long"]), "acc_lat": _f(info["acc_lat"]),
                "slip_ratio": _lf(info["wheel_slip_ratio"]),
                "slip_angle": _lf(info["wheel_slip_angle"]),
                "tire_saturation": _lf(info["tire_saturation"]),
                "penetration": _f(info["penetration"]),
                "max_contact_penetration": _f(info["max_contact_penetration"]),
                "contact_count": int(info["contact_count"]),
                "contact_occurred": bool(info["contact_occurred"]),
                "contact_impulse": _f(info["contact_impulse"]),
                "contact_points": np.asarray(info["contact_points"],
                                             dtype=float).reshape(-1, 2).tolist(),
                "contact_normals": np.asarray(info["contact_normals"],
                                              dtype=float).reshape(-1, 2).tolist(),
                "contact_active": np.asarray(
                    info["contact_active"]).astype(bool).reshape(-1).tolist(),
                "last_collision_impulse": _f(info["last_collision_impulse"]),
                "goal_distance": _f(info["goal_distance"]),
            }
        return payload

    def map_payload(self) -> Dict[str, Any]:
        return map_payload(self.spec)


class SessionRegistry:
    """Process-local session store."""

    def __init__(self, max_sessions: int = 32) -> None:
        self._sessions: Dict[str, SimSession] = {}
        self._lock = threading.Lock()
        self._max = max_sessions

    def create(self, spec: MapSpec, reward_mode: str = "stage1",
               initial_speed: float = 0.0) -> SimSession:
        session = SimSession.create(spec, reward_mode=reward_mode,
                                    initial_speed=initial_speed)
        with self._lock:
            if len(self._sessions) >= self._max:
                oldest = next(iter(self._sessions))
                self._sessions.pop(oldest, None)
            self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> SimSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        return session

    def drop(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def ids(self) -> List[str]:
        with self._lock:
            return list(self._sessions)


#: Done-reason names exposed to the UI.
DONE_REASON_NAMES = {DONE_RUNNING: "running", DONE_GOAL: "goal", DONE_TIMEOUT: "timeout"}


def map_payload(spec: MapSpec) -> Dict[str, Any]:
    """Map JSON plus the arena outline, so the browser never re-derives geometry."""
    payload = to_dict(spec)
    payload["outline"] = [[float(x), float(y)] for x, y in spec.arena.points]
    return payload


def validation_payload(spec: MapSpec) -> Dict[str, Any]:
    """Validation report as a JSON-safe dict."""
    return validate_map(spec).to_dict()
