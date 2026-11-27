"""Difficulty presets and the generator configuration object.

A preset is a named set of defaults for :class:`GeneratorConfig`.  Every field
can be overridden per call, which is what the ``Custom`` mode of the browser UI
and ``scripts/generate_map.py`` use.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, Optional, Tuple

PRESET_NAMES: Dict[int, str] = {
    0: "straight",
    1: "steering",
    2: "avoidance",
    3: "detour",
    4: "complex",
}

ARENA_SHAPES = ("rectangle", "l_shape", "ellipse", "auto")


@dataclass(frozen=True)
class GeneratorConfig:
    """All knobs of the map generator.

    Attributes
    ----------
    seed:
        Seed of the deterministic ``numpy`` generator used for the map.
    difficulty:
        Level 0..4 (see :data:`PRESET_NAMES`).
    arena_shape:
        ``rectangle`` (default), ``l_shape``, ``ellipse`` or ``auto`` (the
        level-4 preset picks one pseudo-randomly from the seed).
    width, height:
        Bounding box of the arena in metres.
    obstacle_count:
        Requested number of obstacles; ``None`` uses the preset value, which
        for levels 0/1 is zero.
    min_clearance:
        Extra gap (metres) kept between the vehicle disc and any obstacle or
        boundary during generation and reachability checking.
    start_goal_distance:
        ``(min, max)`` straight-line distance between start and goal.
    initial_heading:
        Fixed start heading in radians; ``None`` means the preset decides.
    detour_factor:
        Minimum ``shortest_safe_path / straight_distance`` for level 3/4.
    goal_angle_deg:
        Allowed ``(min, max)`` magnitude of the goal bearing relative to the
        start heading, in degrees; the sign is drawn from the seed.  ``None``
        means the preset decides (level 1 uses ``(30, 110)``).
    max_attempts:
        Number of generator attempts before giving up with a hard error.
    """

    seed: int = 0
    difficulty: int = 0
    arena_shape: str = "rectangle"
    width: float = 32.0
    height: float = 24.0
    obstacle_count: Optional[int] = None
    min_clearance: float = 0.5
    start_goal_distance: Tuple[float, float] = (12.0, 20.0)
    initial_heading: Optional[float] = None
    detour_factor: Optional[float] = None
    goal_angle_deg: Optional[Tuple[float, float]] = None
    max_attempts: int = 120

    def with_overrides(self, **overrides: Any) -> "GeneratorConfig":
        known = {f for f in self.__dataclass_fields__}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"unknown generator parameter(s): {sorted(unknown)}")
        clean = {k: v for k, v in overrides.items() if v is not None}
        if "start_goal_distance" in clean and clean["start_goal_distance"] is not None:
            dist = tuple(float(x) for x in clean["start_goal_distance"])
            if len(dist) != 2:
                raise ValueError("start_goal_distance must be a (min, max) pair")
            clean["start_goal_distance"] = dist
        return replace(self, **clean)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["start_goal_distance"] = list(self.start_goal_distance)
        if self.goal_angle_deg is not None:
            d["goal_angle_deg"] = list(self.goal_angle_deg)
        return d


_PRESETS: Dict[int, GeneratorConfig] = {
    # Level 0 -- straight: no obstacles, goal straight ahead, room to accelerate.
    0: GeneratorConfig(
        difficulty=0, obstacle_count=0,
        start_goal_distance=(10.0, 18.0),
        min_clearance=1.0, max_attempts=60,
    ),
    # Level 1 -- steering: no obstacles, goal at an angle to the start heading.
    1: GeneratorConfig(
        difficulty=1, obstacle_count=0,
        start_goal_distance=(9.0, 15.0), goal_angle_deg=(30.0, 110.0),
        min_clearance=1.0, max_attempts=80,
    ),
    # Level 2 -- avoidance: 1..3 obstacles, the direct route is blocked.
    2: GeneratorConfig(
        difficulty=2, obstacle_count=2,
        start_goal_distance=(12.0, 22.0),
        min_clearance=0.5, max_attempts=250,
    ),
    # Level 3 -- detour: 3..8 obstacles, straight line blocked, longer safe route.
    3: GeneratorConfig(
        difficulty=3, obstacle_count=5,
        start_goal_distance=(14.0, 24.0),
        min_clearance=0.4, detour_factor=1.25, max_attempts=250,
    ),
    # Level 4 -- complex: 8..20 obstacles, alternative routes, tight passages.
    4: GeneratorConfig(
        difficulty=4, obstacle_count=12, arena_shape="auto",
        start_goal_distance=(16.0, 26.0),
        min_clearance=0.3, detour_factor=1.15, max_attempts=300,
    ),
}


def default_config(difficulty: int = 0, seed: int = 0) -> GeneratorConfig:
    """Preset defaults for ``difficulty`` with ``seed`` applied."""
    return resolve_config(difficulty, seed=seed)


def preset(difficulty: int) -> GeneratorConfig:
    if difficulty not in _PRESETS:
        raise ValueError(f"difficulty must be in 0..4, got {difficulty}")
    return _PRESETS[difficulty]


def resolve_config(difficulty: int, seed: int = 0, **overrides: Any) -> GeneratorConfig:
    """Start from the preset and apply user overrides."""
    cfg = preset(int(difficulty))
    cfg = replace(cfg, seed=int(seed), difficulty=int(difficulty))
    return cfg.with_overrides(**overrides)


def preset_summary() -> Dict[str, Any]:
    """JSON description of every preset (used by the web API and docs)."""
    out: Dict[str, Any] = {}
    for level, name in PRESET_NAMES.items():
        cfg = _PRESETS[level]
        out[str(level)] = {
            "name": name,
            "difficulty": level,
            "config": cfg.to_dict(),
        }
    return out
