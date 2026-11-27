"""Deterministic procedural map generator (difficulty levels 0..4).

Design notes
------------
* Randomness comes from a private ``numpy.random.Generator`` seeded with
  ``config.seed`` — no global RNG state is touched, so two runs with the same
  config produce byte-identical JSON.
* Every candidate map is checked by :func:`env.maps.validation.validate_map`,
  which inflates obstacles *and* the arena boundary by the vehicle radius and
  runs A* on the resulting occupancy grid.  A map that fails is discarded.
* Level-specific requirements (straight route blocked, minimum detour factor,
  alternative routes, free space) are enforced after the geometric checks.
* When ``max_attempts`` is exhausted the generator raises
  :class:`MapGenerationError` instead of returning a broken map.
* Reachability during generation uses a coarser grid (0.5 m) for speed; the
  final validation in the tests/scripts uses 0.35 m.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import geometry, validation
from .presets import (GeneratorConfig, PRESET_NAMES, resolve_config)
from .schema import (GOAL_RADIUS, OBSTACLE_RADIUS, VEHICLE_RADIUS, Arena, Goal,
                     MapSpec, Obstacle, Pose)

#: Grid resolution used *inside* the generation loop (speed vs. accuracy).
CHECK_RESOLUTION = 0.5
#: Grid resolution used by the final validation of a returned map.
FINAL_RESOLUTION = 0.35


class MapGenerationError(RuntimeError):
    """Raised when no valid map could be produced within ``max_attempts``."""

    def __init__(self, message: str, config: Optional[GeneratorConfig] = None,
                 attempts: int = 0, reasons: Sequence[str] = ()):
        self.config = config
        self.attempts = attempts
        self.reasons = list(reasons)
        detail = f" after {attempts} attempt(s)"
        if self.reasons:
            uniq = sorted(set(self.reasons))[:5]
            detail += f"; most common rejection reasons: {uniq}"
        super().__init__(message + detail)


# --------------------------------------------------------------------------- #
# Arena and point sampling
# --------------------------------------------------------------------------- #
def _make_arena(rng: np.random.Generator, cfg: GeneratorConfig) -> Arena:
    shape = cfg.arena_shape
    if shape == "auto":
        if cfg.difficulty >= 4:
            shape = str(rng.choice(["rectangle", "l_shape", "ellipse"],
                                   p=[0.5, 0.3, 0.2]))
        else:
            shape = "rectangle"
    if shape == "rectangle":
        return Arena.rectangle(cfg.width, cfg.height)
    if shape == "l_shape":
        return Arena.l_shape(cfg.width, cfg.height,
                             cut_width=0.38 * cfg.width, cut_height=0.38 * cfg.height)
    if shape == "ellipse":
        return Arena.ellipse(cfg.width, cfg.height, n=16)
    raise MapGenerationError(f"unsupported arena_shape {shape!r}", cfg)


def _sample_free_point(rng: np.random.Generator, arena: Arena, margin: float,
                       rng_tries: int = 400) -> Optional[np.ndarray]:
    xmin, ymin, xmax, ymax = arena.bbox
    v = arena.points
    for _ in range(rng_tries):
        p = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)])
        if geometry.circle_inside_polygon(p, margin, v):
            return p
    return None


def _sample_goal(rng: np.random.Generator, arena: Arena, start: np.ndarray,
                 dist_range: Tuple[float, float], margin: float,
                 tries: int = 400) -> Optional[np.ndarray]:
    v = arena.points
    lo, hi = dist_range
    for _ in range(tries):
        d = rng.uniform(lo, hi)
        a = rng.uniform(0.0, 2.0 * math.pi)
        p = start + d * np.array([math.cos(a), math.sin(a)])
        if geometry.circle_inside_polygon(p, margin, v):
            return p
    return None


# --------------------------------------------------------------------------- #
# Obstacle placement
# --------------------------------------------------------------------------- #
def _obstacle_min_gap(difficulty: int) -> float:
    """Minimum free gap between two obstacle discs (metres)."""
    if difficulty <= 2:
        return 1.0     # roomy: no accidental narrow corridors
    if difficulty == 3:
        return 0.5
    return 0.15        # level 4 allows tight passages


def _place_obstacles(rng: np.random.Generator, arena: Arena, start: np.ndarray,
                     goal: np.ndarray, count: int, cfg: GeneratorConfig,
                     difficulty: int) -> Optional[List[Obstacle]]:
    if count <= 0:
        return []
    v = arena.points
    gap = _obstacle_min_gap(difficulty)
    if difficulty <= 1:
        corridor_bias = 0.0
    elif difficulty == 2:
        corridor_bias = 0.85     # level 2 = "obstacle on the direct route"
    elif difficulty == 3:
        corridor_bias = 0.8
    else:
        corridor_bias = 0.55
    placed: List[Obstacle] = []
    start_clear = OBSTACLE_RADIUS + VEHICLE_RADIUS + cfg.min_clearance
    goal_clear = OBSTACLE_RADIUS + GOAL_RADIUS + cfg.min_clearance
    line = goal - start
    line_len = float(np.linalg.norm(line))

    attempts = 0
    max_attempts = 400 * max(1, count)
    while len(placed) < count and attempts < max_attempts:
        attempts += 1
        if corridor_bias > 0.0 and rng.random() < corridor_bias and line_len > 1e-6:
            t = rng.uniform(0.2, 0.8)
            base = start + t * line
            ang = rng.uniform(0.0, 2.0 * math.pi)
            off = rng.uniform(0.0, 3.0)
            p = base + off * np.array([math.cos(ang), math.sin(ang)])
        else:
            p = _sample_free_point(rng, arena, OBSTACLE_RADIUS + 0.05, rng_tries=40)
            if p is None:
                continue
        if not geometry.circle_inside_polygon(p, OBSTACLE_RADIUS, v):
            continue
        if float(np.linalg.norm(p - start)) < start_clear:
            continue
        if float(np.linalg.norm(p - goal)) < goal_clear:
            continue
        if any(float(np.linalg.norm(p - q.center)) <
               2.0 * OBSTACLE_RADIUS + gap for q in placed):
            continue
        placed.append(Obstacle(x=float(p[0]), y=float(p[1]),
                               radius=OBSTACLE_RADIUS))
    if len(placed) < count:
        return None
    return placed


# --------------------------------------------------------------------------- #
# Difficulty-specific acceptance criteria
# --------------------------------------------------------------------------- #
def _has_alternative_route(spec: MapSpec, report: validation.ValidationReport,
                           clearance: float) -> bool:
    """Crudely probe for a second route by blocking the middle of the best one."""
    grid = validation.build_occupancy_grid(spec, VEHICLE_RADIUS, clearance,
                                           CHECK_RESOLUTION)
    result = validation.astar(grid, (spec.start.x, spec.start.y),
                             (spec.goal.x, spec.goal.y))
    if result is None:
        return False
    _, cells = result
    if len(cells) < 6:
        return False
    iy, ix = cells[len(cells) // 2]
    wx, wy = grid.cell_to_world(iy, ix)
    blocked = validation.build_occupancy_grid(
        spec, VEHICLE_RADIUS, clearance, CHECK_RESOLUTION,
        extra_blockers=[(wx, wy, VEHICLE_RADIUS + 1.5)])
    alt = validation.astar(blocked, (spec.start.x, spec.start.y),
                           (spec.goal.x, spec.goal.y))
    return alt is not None


def _accept(spec: MapSpec, cfg: GeneratorConfig,
            report: validation.ValidationReport) -> Tuple[bool, str]:
    """Apply the level-specific acceptance rule.  Returns ``(ok, reason)``."""
    m = report.metrics
    n = len(spec.obstacles)
    detour = m.get("detour_factor")
    free = m.get("free_space_fraction", 0.0)

    if cfg.difficulty == 0:
        if n != 0:
            return False, "level0/obstacles"
        return True, ""

    if cfg.difficulty == 1:
        if n != 0:
            return False, "level1/obstacles"
        return True, ""

    if cfg.difficulty == 2:
        if not 1 <= n <= 3:
            return False, "level2/obstacle_count"
        if free < 0.55:
            return False, "level2/too_crowded"
        if not m.get("straight_blocked", False):
            return False, "level2/straight_not_blocked"
        return True, ""

    if cfg.difficulty == 3:
        if not 3 <= n <= 8:
            return False, "level3/obstacle_count"
        if not m.get("straight_blocked", False):
            return False, "level3/straight_not_blocked"
        if detour is None or detour < (cfg.detour_factor or 1.25):
            return False, "level3/detour_too_short"
        return True, ""

    # level 4
    if not 8 <= n <= 20:
        return False, "level4/obstacle_count"
    if free < 0.25:
        return False, "level4/too_crowded"
    if detour is None or detour < (cfg.detour_factor or 1.15):
        return False, "level4/detour_too_short"
    if not _has_alternative_route(spec, report, cfg.min_clearance):
        return False, "level4/no_alternative_route"
    return True, ""


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
@dataclass
class GenerationResult:
    spec: MapSpec
    report: validation.ValidationReport
    attempts: int
    rejections: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "map": self.spec.to_dict(),
            "validation": self.report.to_dict(),
            "attempts": self.attempts,
            "rejections": dict(self.rejections),
        }


def generate(config: Optional[GeneratorConfig] = None, **overrides: Any) -> GenerationResult:
    """Generate a map that satisfies ``config`` (raising on failure)."""
    if config is None:
        config = GeneratorConfig()
    if overrides:
        config = config.with_overrides(**overrides)
    if not 0 <= config.difficulty <= 4:
        raise ValueError(f"difficulty must be in 0..4, got {config.difficulty}")
    if config.width <= 2.0 * (VEHICLE_RADIUS + config.min_clearance) or \
            config.height <= 2.0 * (VEHICLE_RADIUS + config.min_clearance):
        raise ValueError("arena is too small for the vehicle radius and clearance")

    rng = np.random.default_rng(int(config.seed))
    rejections: Dict[str, int] = {}
    last_metrics: Dict[str, Any] = {}

    for attempt in range(1, int(config.max_attempts) + 1):
        arena = _make_arena(rng, config)
        margin = VEHICLE_RADIUS + min(config.min_clearance, 1.0)

        start_pt = _sample_free_point(rng, arena, margin)
        if start_pt is None:
            rejections["arena/has_no_free_start"] = \
                rejections.get("arena/has_no_free_start", 0) + 1
            continue

        heading_override = config.initial_heading
        if config.difficulty <= 1:
            heading = 0.0 if heading_override is None else float(heading_override)
            if config.difficulty == 0:
                jitter = float(rng.uniform(-1.0, 1.0)) * math.radians(3.0)
                bearing = heading + jitter
            else:
                lo, hi = config.goal_angle_deg or (30.0, 110.0)
                sign = 1.0 if rng.random() < 0.5 else -1.0
                bearing = heading + sign * math.radians(rng.uniform(lo, hi))
            dist = float(rng.uniform(*config.start_goal_distance))
            goal_pt = start_pt + dist * np.array([math.cos(bearing), math.sin(bearing)])
            if not geometry.circle_inside_polygon(goal_pt,
                                                  GOAL_RADIUS + config.min_clearance,
                                                  arena.points):
                rejections["goal/outside_arena"] = \
                    rejections.get("goal/outside_arena", 0) + 1
                continue
        else:
            goal_pt = _sample_goal(rng, arena, start_pt, config.start_goal_distance,
                                   GOAL_RADIUS + config.min_clearance)
            if goal_pt is None:
                rejections["goal/outside_arena"] = \
                    rejections.get("goal/outside_arena", 0) + 1
                continue
            if heading_override is not None:
                heading = float(heading_override)
            else:
                to_goal = goal_pt - start_pt
                heading = math.atan2(float(to_goal[1]), float(to_goal[0]))
                heading += float(rng.uniform(-1.0, 1.0)) * math.radians(20.0)

        count = config.obstacle_count
        if count is None:
            count = 0
        obstacles = _place_obstacles(rng, arena, start_pt, goal_pt, int(count),
                                     config, config.difficulty)
        if obstacles is None:
            rejections["obstacles/placement_failed"] = \
                rejections.get("obstacles/placement_failed", 0) + 1
            continue

        spec = MapSpec(
            seed=int(config.seed),
            difficulty=int(config.difficulty),
            arena=arena,
            start=Pose(float(start_pt[0]), float(start_pt[1]), float(heading)),
            goal=Goal(float(goal_pt[0]), float(goal_pt[1]), GOAL_RADIUS),
            obstacles=tuple(obstacles),
            meta={
                "preset": PRESET_NAMES[config.difficulty],
                "generator": "env.maps.generator",
                "generator_version": 1,
                "config": config.to_dict(),
            },
        )

        # Acceptance is decided on the *final* (finer) grid, so the metrics a
        # caller sees are exactly the metrics the acceptance rule used.
        report = validation.validate_map(
            spec, clearance=config.min_clearance, resolution=FINAL_RESOLUTION,
            check_reachability=True)
        last_metrics = report.metrics
        if not report.ok:
            for err in report.errors:
                key = err.split(":")[0]
                rejections[key] = rejections.get(key, 0) + 1
            continue

        ok, reason = _accept(spec, config, report)
        if not ok:
            rejections[reason] = rejections.get(reason, 0) + 1
            continue

        spec.meta["validation"] = {
            "metrics": report.metrics,
            "attempts": attempt,
        }
        return GenerationResult(spec=spec, report=report, attempts=attempt,
                                rejections=rejections)

    raise MapGenerationError(
        f"could not generate a valid map for difficulty {config.difficulty} "
        f"with seed {config.seed}",
        config=config, attempts=int(config.max_attempts),
        reasons=list(rejections) + ([f"last_metrics={last_metrics}"] if last_metrics else []))


def generate_map(seed: int = 0, difficulty: int = 0, **overrides: Any) -> MapSpec:
    """Convenience wrapper returning only the :class:`MapSpec`."""
    cfg = resolve_config(difficulty, seed=seed, **overrides)
    return generate(cfg).spec


def generate_and_validate(seed: int = 0, difficulty: int = 0,
                          **overrides: Any) -> GenerationResult:
    cfg = resolve_config(difficulty, seed=seed, **overrides)
    return generate(cfg)
