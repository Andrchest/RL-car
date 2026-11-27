#!/usr/bin/env python3
"""Run headless simulations: a policy drives the JAX environment, we report metrics.

Policies
--------
``path``      pure pursuit along the A* disc-reachable route (default)
``pcontroller``  turn towards the goal, throttle proportional to distance
``random``    uniformly random actions (stress test)
``idle``      never touch the pedals

Examples
--------
    python scripts/run_simulation.py --level 1 --seed 0
    python scripts/run_simulation.py --level 3 --seed 7 --policy pcontroller
    python scripts/run_simulation.py --map examples/maps/detour.json --record demo.json
    python scripts/run_simulation.py --serve            # browser simulator

``--record`` writes the same JSON format the browser downloads, so a headless run
and a browser recording can be compared frame by frame.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from env.maps.generator import generate_map  # noqa: E402
from env.maps.presets import PRESET_NAMES  # noqa: E402
from env.maps.schema import MapSpec  # noqa: E402
from env.maps.serialization import load_map, save_map  # noqa: E402
from env.maps.validation import plan_path, validate_map  # noqa: E402
from env.robotaxi import DONE_GOAL, DONE_TIMEOUT, RobotaxiEnv, RobotaxiParams  # noqa: E402

POLICIES = ("path", "pcontroller", "random", "idle")


# --------------------------------------------------------------------------- #
# Policies (pure NumPy, deterministic given the map)
# --------------------------------------------------------------------------- #
class PurePursuitPolicy:
    """Follow an A* route with a lookahead point and a speed governor.

    The controller is deliberately simple (it is a baseline, not a solution):
    it tracks a point ``lookahead`` metres further along the route, slows down
    when the bearing error grows, and backs straight out for a moment when it
    stops making progress (which is what happens after clipping an obstacle).
    """

    def __init__(self, path: np.ndarray, cruise: float = 5.5,
                 lookahead_min: float = 2.5, reverse_steps: int = 25):
        if path is None or len(path) == 0:
            raise SystemExit("empty path")
        self.path = np.asarray(path, dtype=np.float64)
        self.cruise = cruise
        self.lookahead_min = lookahead_min
        self.reverse_steps = reverse_steps
        self.stuck = 0
        self.recover = 0

    def __call__(self, vehicle) -> Tuple[float, float]:
        x, y = float(vehicle.x), float(vehicle.y)
        heading = float(vehicle.heading)
        speed = float(vehicle.v_long)

        if self.recover > 0:
            self.recover -= 1
            return -1.0, 0.0

        self.stuck = self.stuck + 1 if abs(speed) < 0.25 else 0
        if self.stuck > 40:
            self.stuck = 0
            self.recover = self.reverse_steps
            return -1.0, 0.0

        index = int(np.argmin(np.hypot(self.path[:, 0] - x, self.path[:, 1] - y)))
        lookahead = max(self.lookahead_min, 0.9 * abs(speed))
        target = self.path[-1]
        for point in self.path[index:]:
            if float(np.hypot(point[0] - x, point[1] - y)) >= lookahead:
                target = point
                break

        bearing = np.arctan2(target[1] - y, target[0] - x) - heading
        bearing = (bearing + np.pi) % (2.0 * np.pi) - np.pi
        steering = float(np.clip(bearing * 1.8, -1.0, 1.0))

        target_speed = self.cruise * max(0.35, 1.0 - 0.55 * abs(bearing))
        error = target_speed - speed
        throttle = float(np.clip(1.8 * error if error > 0 else 2.4 * error,
                                 -1.0, 1.0))
        return throttle, steering


def pure_pursuit(vehicle, path: np.ndarray, lookahead: float = 3.0) -> Tuple[float, float]:
    """Stateless variant, kept for interactive experiments."""
    return PurePursuitPolicy(path)(vehicle)


def pcontroller(vehicle, goal: np.ndarray, gain: float = 1.6) -> Tuple[float, float]:
    x = float(vehicle.x)
    y = float(vehicle.y)
    heading = float(vehicle.heading)
    bearing = np.arctan2(goal[1] - y, goal[0] - x) - heading
    bearing = (bearing + np.pi) % (2.0 * np.pi) - np.pi
    distance = float(np.hypot(goal[0] - x, goal[1] - y))
    steering = float(np.clip(bearing * gain, -1.0, 1.0))
    throttle = float(np.clip(distance / 6.0 - 0.4 * abs(bearing), -1.0, 1.0))
    return throttle, steering


def make_policy(name: str, spec: MapSpec, seed: int = 0):
    if name == "path":
        # Ask for a route with real elbow room: the tracker is not a racing line,
        # so the 0.1 m clearance used by map validation would clip obstacles.
        path = plan_path(spec, clearance=1.2)
        if path is None:
            raise SystemExit("the map has no disc-reachable path; pick another seed")
        return PurePursuitPolicy(path, cruise=4.0)
    if name == "pcontroller":
        goal = np.asarray([spec.goal.x, spec.goal.y])
        return lambda vehicle: pcontroller(vehicle, goal)
    if name == "idle":
        return lambda vehicle: (0.0, 0.0)
    if name == "random":
        rng = np.random.default_rng(seed)
        return lambda vehicle: (float(rng.uniform(-1, 1)),
                                float(rng.uniform(-0.7, 0.7)))
    raise SystemExit(f"unknown policy {name!r}; choose from {POLICIES}")


# --------------------------------------------------------------------------- #
# Rollout
# --------------------------------------------------------------------------- #
def rollout(spec: MapSpec, policy_name: str, reward_mode: str = "stage1",
            max_steps: Optional[int] = None, seed: int = 0,
            verbose: bool = True) -> Dict[str, Any]:
    params = RobotaxiParams().with_reward_mode(reward_mode)
    params, state = RobotaxiEnv.init_params(None, spec, params=params)
    policy = make_policy(policy_name, spec, seed=seed)
    steps = max_steps if max_steps is not None else params.max_episode_steps

    frames: List[Dict[str, float]] = []
    rewards: List[float] = []
    speeds: List[float] = []
    max_penetration = 0.0
    collisions = 0
    done = False
    reason = 0
    step_times: List[float] = []
    for _ in range(steps):
        tick = time.perf_counter()
        # The policy works on host memory; a single device_get per step keeps the
        # measured cost honest instead of paying one sync per telemetry field.
        host = jax.device_get({"vehicle": state.vehicle,
                               "return": state.episode_return})
        throttle, steering = policy(host["vehicle"])
        action = jnp.asarray([throttle, steering], dtype=jnp.float32)
        _, state, reward, done, info = RobotaxiEnv.step(None, state, action, params)
        scalars = jax.device_get({"reward": reward, "done": done,
                                  "collisions": info["collision_count"],
                                  "penetration": info["penetration"],
                                  "reason": info["done_reason"],
                                  "speed": state.vehicle.speed})
        frames.append({"step": len(frames), "throttle": float(throttle),
                       "steering": float(steering)})
        rewards.append(float(scalars["reward"]))
        speeds.append(float(scalars["speed"]))
        collisions = int(scalars["collisions"])
        max_penetration = max(max_penetration, float(scalars["penetration"]))
        reason = int(scalars["reason"])
        if verbose and len(frames) % 600 == 0:
            print(f"  step {len(frames):5d}  x={float(host['vehicle'].x):7.2f} "
                  f"y={float(host['vehicle'].y):7.2f} "
                  f"v={float(host['vehicle'].speed):5.2f} "
                  f"return={float(host['return']):8.2f}")
        step_times.append(time.perf_counter() - tick)
        if bool(scalars["done"]):
            break
    # the first step includes XLA compilation; steady state is what matters
    compile_s = step_times[0] if step_times else 0.0
    steady = np.asarray(step_times[1:]) if len(step_times) > 1 else np.asarray([0.0])
    elapsed = float(np.sum(steady))

    summary = {
        "map": {"seed": spec.seed, "difficulty": spec.difficulty,
                "arena": spec.arena.kind, "obstacles": len(spec.obstacles)},
        "policy": policy_name,
        "reward_mode": reward_mode,
        "steps": len(frames),
        "sim_time": float(state.sim_time),
        "episode_return": float(state.episode_return),
        "goal_reached": bool(state.goal_reached),
        "done_reason": reason,
        "collisions": collisions,
        "max_penetration": max_penetration,
        "max_speed": max(speeds) if speeds else 0.0,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "wall_clock_s": elapsed + compile_s,
        "compile_s": compile_s,
        "ms_per_step": 1000.0 * float(np.median(steady)),
        "ms_per_step_p95": 1000.0 * float(np.percentile(steady, 95)),
        "final_position": [float(state.vehicle.x), float(state.vehicle.y)],
        "final_goal_distance": float(np.hypot(
            float(state.vehicle.x) - spec.goal.x,
            float(state.vehicle.y) - spec.goal.y)),
    }
    summary["frames"] = frames
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    rows = [
        ("map", f"seed {summary['map']['seed']} level {summary['map']['difficulty']} "
                f"({summary['map']['arena']}, {summary['map']['obstacles']} obstacles)"),
        ("policy", summary["policy"]),
        ("reward mode", summary["reward_mode"]),
        ("steps", summary["steps"]),
        ("simulated time", f"{summary['sim_time']:.2f} s"),
        ("episode return", f"{summary['episode_return']:.2f}"),
        ("goal reached", summary["goal_reached"]),
        ("done reason", {0: "running", 1: "goal", 2: "timeout"}[summary["done_reason"]]),
        ("collisions", summary["collisions"]),
        ("max penetration", f"{summary['max_penetration']:.4f} m"),
        ("max / mean speed", f"{summary['max_speed']:.2f} / {summary['mean_speed']:.2f} m/s"),
        ("final goal distance", f"{summary['final_goal_distance']:.2f} m"),
        ("wall clock", f"{summary['wall_clock_s']:.2f} s "
                       f"(first step {summary['compile_s'] * 1000:.0f} ms = compile)"),
        ("cost", f"{summary['ms_per_step']:.2f} ms/step median, "
                 f"{summary['ms_per_step_p95']:.2f} ms p95"),
    ]
    width = max(len(k) for k, _ in rows)
    print()
    for key, value in rows:
        print(f"  {key.ljust(width)}  {value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=int, default=1, help="difficulty 0..4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--map", type=Path, default=None,
                        help="load a map JSON instead of generating one")
    parser.add_argument("--policy", choices=POLICIES, default="path")
    parser.add_argument("--reward-mode", choices=("stage1", "stage2"), default="stage1")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--record", type=Path, default=None,
                        help="write the demo JSON (actions + metadata)")
    parser.add_argument("--json", type=Path, default=None,
                        help="write the full summary as JSON")
    parser.add_argument("--serve", action="store_true",
                        help="start the browser simulator instead of running headless")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--save-map", type=Path, default=None,
                        help="save the generated map to this path")
    args = parser.parse_args(argv)

    if args.serve:
        import uvicorn
        print(f"browser simulator: http://127.0.0.1:{args.port}/")
        uvicorn.run("web.app:app", host="127.0.0.1", port=args.port, reload=False)
        return 0

    if args.map is not None:
        spec = load_map(args.map)
    else:
        if args.level not in PRESET_NAMES:
            parser.error(f"--level must be one of {sorted(PRESET_NAMES)}")
        spec = generate_map(seed=args.seed, difficulty=args.level)
        if args.save_map is not None:
            save_map(spec, args.save_map)

    report = validate_map(spec)
    if not report.ok:
        print(f"warning: map is invalid: {report.errors}", file=sys.stderr)

    summary = rollout(spec, args.policy, reward_mode=args.reward_mode,
                      max_steps=args.max_steps, seed=args.seed)
    print_summary(summary)

    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        demo = {
            "format": "robotaxi-demo",
            "version": 1,
            "meta": {"map_seed": spec.seed, "map_difficulty": spec.difficulty,
                     "reward_mode": args.reward_mode, "policy": args.policy},
            "dt": 1.0 / 60.0,
            "frames": summary["frames"],
        }
        args.record.write_text(json.dumps(demo, indent=1), encoding="utf-8")
        print(f"\n  demo written: {args.record} ({len(summary['frames'])} frames)")

    if args.json is not None:
        payload = {k: v for k, v in summary.items() if k != "frames"}
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  summary written: {args.json}")

    if summary["goal_reached"]:
        return 0
    return 2 if summary["done_reason"] == 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
