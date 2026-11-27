#!/usr/bin/env python3
"""Generate a map and write it as JSON.

Examples
--------
    python scripts/generate_map.py --level 3 --seed 7
    python scripts/generate_map.py --level 4 --seed 7 --out examples/maps/complex.json
    python scripts/generate_map.py --level 2 --seed 1 --validate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from env.maps.generator import MapGenerationError, generate_map  # noqa: E402
from env.maps.presets import PRESET_NAMES, preset_summary  # noqa: E402
from env.maps.serialization import save_map  # noqa: E402
from env.maps.validation import validate_map  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=int, default=0,
                        help="difficulty 0..4 (0 straight, 4 complex)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None,
                        help="output JSON path (default: examples/maps/levelN.json)")
    parser.add_argument("--validate", action="store_true",
                        help="print the full validation report")
    parser.add_argument("--list-presets", action="store_true",
                        help="show the available presets and exit")
    args = parser.parse_args(argv)

    if args.list_presets:
        print(json.dumps(preset_summary(), indent=2))
        return 0

    if args.level not in PRESET_NAMES:
        parser.error(f"--level must be one of {sorted(PRESET_NAMES)}")

    try:
        spec = generate_map(seed=args.seed, difficulty=args.level)
    except (MapGenerationError, ValueError) as exc:
        print(f"generation failed: {exc}", file=sys.stderr)
        return 1

    out = args.out or Path("examples/maps") / f"level{args.level}.json"
    save_map(spec, out)

    report = validate_map(spec)
    print(f"map saved: {out}")
    print(f"  seed={spec.seed} level={spec.difficulty} arena={spec.arena.kind} "
          f"obstacles={len(spec.obstacles)}")
    print(f"  valid={report.ok} "
          f"path={report.metrics.get('path_length', float('nan')):.2f} m "
          f"detour=x{report.metrics.get('detour_factor', float('nan')):.2f}")
    if args.validate:
        print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
