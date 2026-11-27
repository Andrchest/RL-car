"""Shared fixtures for the RobotaxiEnv test-suite."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from env.maps.schema import Arena, Goal, MapSpec, Obstacle, Pose
from env.robotaxi import RobotaxiEnv, RobotaxiParams


def make_map(width: float = 200.0, height: float = 200.0,
             start=(20.0, 20.0, 0.0), goal=(180.0, 20.0),
             obstacles=(), arena: Arena | None = None) -> MapSpec:
    """A big empty arena by default, so tests are not limited by walls."""
    arena = arena if arena is not None else Arena.rectangle(width, height)
    goal_kwargs = goal if isinstance(goal, tuple) else (goal[0], goal[1])
    start = tuple(start) + ((0.0,) if len(tuple(start)) == 2 else ())
    return MapSpec(
        seed=0,
        difficulty=0,
        arena=arena,
        start=Pose(float(start[0]), float(start[1]), float(start[2])),
        goal=Goal(float(goal_kwargs[0]), float(goal_kwargs[1])),
        obstacles=tuple(obstacles),
    )


def make_env(spec: MapSpec, params: RobotaxiParams | None = None,
             initial_speed: float = 0.0):
    return RobotaxiEnv.init_params(None, spec, params=params,
                                   initial_speed=initial_speed)


def act(throttle: float, steering: float) -> jnp.ndarray:
    return jnp.asarray([throttle, steering], dtype=jnp.float32)


class Rollout:
    """Small helper that records trajectories and rewards of a rollout."""

    def __init__(self, params: RobotaxiParams, state):
        self.params = params
        self.state = state
        self.positions: list[tuple[float, float]] = [tuple(np.asarray(state.vehicle.position))]
        self.speeds: list[float] = [float(state.vehicle.speed)]
        self.headings: list[float] = [float(state.vehicle.heading)]
        self.yaw_rates: list[float] = [float(state.vehicle.yaw_rate)]
        self.rewards: list[float] = []
        self.infos: list[dict] = []
        self.done = False
        self.info: dict = {}

    def step(self, action, n: int = 1):
        a = jnp.asarray(action, dtype=jnp.float32)
        for _ in range(n):
            obs, self.state, reward, done, info = RobotaxiEnv.step(
                None, self.state, a, self.params)
            self.rewards.append(float(reward))
            self.infos.append(info)
            self.info = info
            self.positions.append(tuple(np.asarray(self.state.vehicle.position)))
            self.speeds.append(float(self.state.vehicle.speed))
            self.headings.append(float(self.state.vehicle.heading))
            self.yaw_rates.append(float(self.state.vehicle.yaw_rate))
            self.done = bool(done)
            if self.done:
                break
        return self

    @property
    def return_(self) -> float:
        return float(sum(self.rewards))

    @property
    def max_penetration(self) -> float:
        return max((float(info["penetration"]) for info in self.infos), default=0.0)


def distance_to_obstacles(state, obstacles) -> np.ndarray:
    p = np.asarray(state.vehicle.position)
    return np.asarray([np.linalg.norm(p - np.asarray([o.x, o.y])) for o in obstacles])


def box_depth(params, pose, center, radius: float = 1.0) -> float:
    """Penetration of a disc into the vehicle collision box (>0 = overlapping).

    ``pose`` is ``(x, y, heading)`` or a vehicle state.  Used by the collision
    tests, which must check the *box* rather than the retired disc proxy.
    """
    from env.vehicle.collisions import disc_depth
    from env.vehicle.state import VehicleState

    if hasattr(pose, "heading"):
        state = pose
    else:
        x, y, heading = tuple(pose)[:3] if len(tuple(pose)) >= 3 else (pose[0], pose[1], 0.0)
        state = VehicleState.create(x=float(x), y=float(y), heading=float(heading))
    return float(disc_depth(state, params.vehicle,
                            jnp.asarray(center, dtype=jnp.float32), radius))
