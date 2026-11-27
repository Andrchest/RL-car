#!/usr/bin/env python3
"""Log the scripted baselines to MLflow as *reference runs* for Stage 2.

There is no learning here: the scripted policies in ``scripts/run_simulation.py``
are rolled out over generated maps and their metrics are written into the
``robotaxi-baseline`` experiment.  A trained policy can then be compared against
them in the MLflow UI with the same metric names (``eval/*``).

Examples
--------
    python scripts/log_baseline.py                      # 3 seeds x levels 1-3
    python scripts/log_baseline.py --seeds 10 --levels 0 1 2 3 4
    python scripts/log_baseline.py --policies path pcontroller random idle
    MLFLOW_DISABLED=1 python scripts/log_baseline.py    # dry run, no server

Every policy becomes one run; per-episode metrics are logged with an increasing
step, per-level aggregates under ``eval/level<L>/*`` and one overall aggregate
under ``eval/*``. The raw rows are attached as ``results.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import traceback  # noqa: E402

from tracking.mlflow_tracker import tracked_run  # noqa: E402

BASELINE_EXPERIMENT = "robotaxi-baseline"


def run_policy(policy: str, seeds: int, levels: List[int], reward_mode: str,
               max_steps: int | None) -> List[Dict[str, Any]]:
    from env.maps.generator import MapGenerationError, generate_map
    from run_simulation import rollout

    rows: List[Dict[str, Any]] = []
    step = 0
    episodes_per_level: Dict[int, List[Dict[str, Any]]] = {}

    with tracked_run(run_name=f"baseline-{policy}",
                     experiment=BASELINE_EXPERIMENT,
                     tags={"kind": "baseline", "policy": policy,
                           "stage": "1", "script": "scripts/log_baseline.py"}) as tr:
        tr.log_config({"policy": policy, "levels": levels, "seeds": seeds,
                       "reward_mode": reward_mode, "max_steps": max_steps,
                       "env": {"obs_size": 43, "dt": 1 / 60}})
        for level in levels:
            episodes_per_level[level] = []
            for seed in range(seeds):
                try:
                    spec = generate_map(seed=seed, difficulty=level)
                    summary = rollout(spec, policy, reward_mode=reward_mode,
                                      max_steps=max_steps, seed=seed, verbose=False)
                except (MapGenerationError, ValueError, SystemExit) as exc:
                    print(f"  {policy} L{level} seed {seed}: skipped ({exc})")
                    continue
                step += 1
                summary["map"] = {"seed": seed, "difficulty": level}
                summary.pop("frames", None)
                rows.append({"level": level, "seed": seed, **summary})
                episodes_per_level[level].append(summary)
                tr.log_episode(summary, step=step,
                               prefix=f"episode/level{level}")
                print(f"  {policy} L{level} seed {seed}: steps={summary['steps']} "
                      f"goal={summary['goal_reached']} "
                      f"return={summary['episode_return']:.2f}")
            if episodes_per_level[level]:
                tr.log_eval(episodes_per_level[level], step=step,
                            prefix=f"eval/level{level}")
        tr.log_eval(rows, step=step, prefix="eval")
        tr.log_dict({"rows": rows}, "baseline/results.json")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policies", nargs="+", default=["path", "pcontroller"],
                        choices=["path", "pcontroller", "random", "idle"])
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--reward-mode", default="stage1", choices=["stage1", "stage2"])
    parser.add_argument("--max-steps", type=int, default=1800)
    parser.add_argument("--json", type=Path, default=None,
                        help="also write the rows to this local file")
    args = parser.parse_args()

    started = time.perf_counter()
    all_rows: List[Dict[str, Any]] = []
    failures = 0
    for policy in args.policies:
        print(f"[{policy}] {args.seeds} seeds x levels {args.levels}")
        try:
            all_rows.extend(run_policy(policy, args.seeds, args.levels,
                                       args.reward_mode, args.max_steps))
        except Exception:  # one broken policy must not kill the whole sweep
            failures += 1
            traceback.print_exc()
    if args.json:
        args.json.write_text(json.dumps(all_rows, indent=2, default=str))
        print(f"rows written to {args.json}")
    print(f"done in {time.perf_counter() - started:.1f}s "
          f"({len(all_rows)} episodes, {failures} policy failure(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
