#!/usr/bin/env python3
"""Validate map files against every schema and geometric rule.

Examples
--------
    python scripts/validate_maps.py examples/maps/
    python scripts/validate_maps.py examples/maps/detour.json --json
    python scripts/validate_maps.py --generate 100        # stats over 500 random maps

Exit code is 1 if any map is invalid, so it can gate a CI step.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from env.maps.generator import MapGenerationError, generate_map  # noqa: E402
from env.maps.presets import PRESET_NAMES  # noqa: E402
from env.maps.schema import MapSchemaError  # noqa: E402
from env.maps.serialization import load_map  # noqa: E402
from env.maps.validation import validate_map  # noqa: E402


def _row(name: str, report, error: str | None = None) -> Dict[str, Any]:
    metrics = report.metrics if report is not None else {}
    return {
        "map": name,
        "ok": bool(report.ok) if report is not None else False,
        "error": error,
        "errors": list(report.errors) if report is not None else [],
        "warnings": list(report.warnings) if report is not None else [],
        "obstacles": metrics.get("obstacle_count"),
        "path_length": metrics.get("path_length"),
        "detour_factor": metrics.get("detour_factor"),
        "min_start_clearance": metrics.get("min_start_clearance"),
        "free_space": metrics.get("free_space_fraction"),
    }


def validate_files(paths: List[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        try:
            spec = load_map(path)
        except (MapSchemaError, OSError, ValueError) as exc:
            rows.append({"map": str(path), "ok": False, "error": str(exc)})
            continue
        rows.append(_row(str(path), validate_map(spec)))
    return rows


def validate_generated(count: int, levels: List[int]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for level in levels:
        for seed in range(count):
            name = f"level{level}/seed{seed}"
            try:
                spec = generate_map(seed=seed, difficulty=level)
            except (MapGenerationError, ValueError) as exc:
                rows.append({"map": name, "ok": False, "error": str(exc)})
                continue
            rows.append(_row(name, validate_map(spec)))
    return rows


def print_table(rows: List[Dict[str, Any]]) -> None:
    header = f"{'map':44s} {'ok':4s} {'obs':>4s} {'path':>7s} {'detour':>7s} {'clear':>6s}"
    print(header)
    print("-" * len(header))
    for row in rows:
        if row.get("error"):
            print(f"{row['map'][:44]:44s} FAIL {row['error'][:60]}")
            continue
        path = row["path_length"]
        detour = row["detour_factor"]
        clearance = row["min_start_clearance"]
        print(f"{row['map'][:44]:44s} {'yes' if row['ok'] else 'NO ':4s} "
              f"{row['obstacles']:>4} "
              f"{(f'{path:.2f}' if path is not None else '-'):>7s} "
              f"{(f'x{detour:.2f}' if detour is not None else '-'):>7s} "
              f"{(f'{clearance:.2f}' if clearance is not None else '-'):>6s}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path,
                        help="map JSON files or directories")
    parser.add_argument("--generate", type=int, default=0, metavar="N",
                        help="also validate N generated maps per level")
    parser.add_argument("--levels", type=int, nargs="*", default=sorted(PRESET_NAMES))
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    files: List[Path] = []
    for path in args.paths:
        if path.is_dir():
            files.extend(sorted(path.glob("*.json")))
        elif path.is_file():
            files.append(path)
        else:
            print(f"no such file or directory: {path}", file=sys.stderr)
            return 2
    if not files and not args.generate:
        files = sorted(Path("examples/maps").glob("*.json"))

    rows = validate_files(files) if files else []
    if args.generate:
        rows.extend(validate_generated(args.generate, args.levels))

    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print_table(rows)
        total = len(rows)
        good = sum(1 for row in rows if row["ok"])
        print(f"\n{good}/{total} maps valid")
        if args.generate:
            for level in args.levels:
                subset = [r for r in rows if r["map"].startswith(f"level{level}/")]
                if not subset:
                    continue
                detours = [r["detour_factor"] for r in subset
                           if r.get("detour_factor") is not None]
                ok = sum(1 for r in subset if r["ok"])
                mean = sum(detours) / len(detours) if detours else float("nan")
                print(f"  level {level}: {ok}/{len(subset)} valid, "
                      f"mean detour x{mean:.2f}")
    return 0 if all(row["ok"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
