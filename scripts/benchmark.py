#!/usr/bin/env python3
"""Measure a baseline policy over many generated maps.

This produces the numbers quoted in ``reports/assignment1.md``; it is a
measurement tool, not a learning algorithm (there is no training here).

Examples
--------
    python scripts/benchmark.py --seeds 30
    python scripts/benchmark.py --policy pcontroller --seeds 20 --levels 0 1 2
    python scripts/benchmark.py --seeds 30 --json reports/baseline.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from env.maps.generator import MapGenerationError, generate_map  # noqa: E402
from env.maps.presets import PRESET_NAMES  # noqa: E402
from run_simulation import POLICIES, rollout  # noqa: E402


def _mean(values: List[float]) -> float:
    return float(statistics.fmean(values)) if values else float("nan")


def benchmark(policy: str, seeds: int, levels: List[int], reward_mode: str,
              max_steps: int | None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for level in levels:
        episodes: List[Dict[str, Any]] = []
        generation_failures = 0
        route_failures = 0
        for seed in range(seeds):
            try:
                spec = generate_map(seed=seed, difficulty=level)
            except (MapGenerationError, ValueError):
                generation_failures += 1
                continue
            try:
                summary = rollout(spec, policy, reward_mode=reward_mode,
                                  max_steps=max_steps, seed=seed, verbose=False)
            except SystemExit:
                # the map exists but has no route wide enough for this policy
                route_failures += 1
                continue
            episodes.append(summary)
        solved = [e for e in episodes if e["goal_reached"]]
        rows.append({
            "level": level,
            "policy": policy,
            "seeds_requested": seeds,
            "maps_generated": len(episodes),
            "generation_failures": generation_failures,
            "route_failures": route_failures,
            "goal_rate": len(solved) / len(episodes) if episodes else 0.0,
            "mean_steps": _mean([e["steps"] for e in episodes]),
            "mean_steps_solved": _mean([e["steps"] for e in solved]),
            "mean_return": _mean([e["episode_return"] for e in episodes]),
            "mean_collisions": _mean([e["collisions"] for e in episodes]),
            "max_penetration": max((e["max_penetration"] for e in episodes),
                                  default=0.0),
            "mean_speed": _mean([e["mean_speed"] for e in episodes]),
            "ms_per_step": _mean([e["ms_per_step"] for e in episodes]),
        })
        print(f"  level {level} done")
    return rows


def print_table(rows: List[Dict[str, Any]]) -> None:
    header = (f"{'lvl':>3} {'maps':>5} {'fail':>5} {'no route':>8} {'goal rate':>9} "
              f"{'steps':>7} {'solved':>7} {'return':>8} {'collisions':>10} "
              f"{'penet.':>7} {'ms/step':>7}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['level']:>3} {row['maps_generated']:>5} "
              f"{row['generation_failures']:>5} {row['route_failures']:>8} "
              f"{row['goal_rate'] * 100:>8.0f}% "
              f"{row['mean_steps']:>7.0f} "
              f"{row['mean_steps_solved']:>7.0f} "
              f"{row['mean_return']:>8.2f} "
              f"{row['mean_collisions']:>10.2f} "
              f"{row['max_penetration']:>7.4f} "
              f"{row['ms_per_step']:>7.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=POLICIES, default="path")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--levels", type=int, nargs="*", default=sorted(PRESET_NAMES))
    parser.add_argument("--reward-mode", choices=("stage1", "stage2"), default="stage1")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    print(f"policy={args.policy} seeds={args.seeds} levels={args.levels}")
    rows = benchmark(args.policy, args.seeds, args.levels, args.reward_mode,
                     args.max_steps)
    elapsed = time.perf_counter() - started
    print()
    print_table(rows)
    print(f"\ntotal wall clock: {elapsed:.1f} s")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"rows": rows,
                                         "wall_clock_s": elapsed}, indent=2),
                             encoding="utf-8")
        print(f"written: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
