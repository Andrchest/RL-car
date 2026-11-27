#!/usr/bin/env python3
"""Record a deterministic headless demo as JSON (replayable in the browser).

The file has the same format the browser writes when you press "Download JSON",
so a recorded browser demo and a headless recording are interchangeable.

Examples
--------
    python scripts/record_demo.py --level 1 --seed 0
    python scripts/record_demo.py --level 3 --seed 7 --policy pcontroller \
        --out reports/demos/detour-path.json
    python scripts/record_demo.py --level 4 --seed 3 --policy random --steps 300
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from env.maps.generator import generate_map  # noqa: E402
from env.maps.presets import PRESET_NAMES  # noqa: E402
from env.maps.schema import MapSpec  # noqa: E402
from env.maps.serialization import load_map, save_map, to_dict  # noqa: E402
from run_simulation import POLICIES, print_summary, rollout  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--map", type=Path, default=None)
    parser.add_argument("--policy", choices=POLICIES, default="path")
    parser.add_argument("--reward-mode", choices=("stage1", "stage2"), default="stage1")
    parser.add_argument("--steps", type=int, default=None,
                        help="stop after N steps (default: episode end)")
    parser.add_argument("--out", type=Path, default=None,
                        help="demo JSON path (default: demos/levelL-seedS-P.json)")
    parser.add_argument("--map-out", type=Path, default=None,
                        help="also save the map JSON next to the demo")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.map is not None:
        spec: MapSpec = load_map(args.map)
    else:
        if args.level not in PRESET_NAMES:
            parser.error(f"--level must be one of {sorted(PRESET_NAMES)}")
        spec = generate_map(seed=args.seed, difficulty=args.level)

    summary = rollout(spec, args.policy, reward_mode=args.reward_mode,
                      max_steps=args.steps, seed=args.seed, verbose=not args.quiet)
    if not args.quiet:
        print_summary(summary)

    out = args.out or Path("demos") / f"level{spec.difficulty}-seed{spec.seed}-{args.policy}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    demo = {
        "format": "robotaxi-demo",
        "version": 1,
        "meta": {
            "map_seed": spec.seed,
            "map_difficulty": spec.difficulty,
            "reward_mode": args.reward_mode,
            "policy": args.policy,
            "steps": len(summary["frames"]),
            "episode_return": summary["episode_return"],
            "goal_reached": summary["goal_reached"],
            "source": "scripts/record_demo.py",
        },
        "dt": 1.0 / 60.0,
        "map": to_dict(spec),
        "frames": summary["frames"],
    }
    out.write_text(json.dumps(demo, indent=1), encoding="utf-8")
    print(f"\n  demo written: {out} ({len(summary['frames'])} frames)")
    if args.map_out is not None:
        save_map(spec, args.map_out)
        print(f"  map written: {args.map_out}")
    return 0 if summary["goal_reached"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
