"""Map data model and strict JSON schema (version 1).

The serialized form is the single source of truth for map geometry: loading a
map never re-runs the generator.  ``seed`` and ``difficulty`` are metadata
only.

Structure (version 1)::

    {
      "version": 1,
      "seed": 42,
      "difficulty": 2,
      "arena": {"type": "rectangle", "width": 32.0, "height": 24.0},
      "start": {"x": 4.0, "y": 5.0, "heading": 0.0},
      "goal":  {"x": 27.0, "y": 17.0, "radius": 1.0},
      "obstacles": [{"x": 12.0, "y": 9.0, "radius": 1.0}],
      "meta": {"generator": "..."}          # optional, informational
    }

Polygon arenas replace width/height-only geometry with an explicit CCW vertex
ring::

    "arena": {"type": "polygon", "width": 32.0, "height": 24.0,
              "vertices": [[0, 0], [32, 0], ...]}

``width``/``height`` are always present because every arena has an enclosing
bounding box that the numeric code and the renderer rely on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from ..vehicle.params import VehicleParams
from . import geometry

SCHEMA_VERSION = 1

#: Radius of every internal obstacle (the original problem statement's r = 1).
OBSTACLE_RADIUS = 1.0
#: Goal area radius (fixed by the problem statement).
GOAL_RADIUS = 1.0
#: Radius of the disc that circumscribes the vehicle collision *box*, i.e. half
#: the body diagonal (2.0 x 0.9 m -> 1.0966 m).  Map generation and validation
#: inflate obstacles with it, which is a conservative approximation of the
#: oriented box: it never accepts a map the box cannot fit through, and it may
#: reject a few that it could (documented in docs/MAPS.md).
#:
#: Derived from the vehicle configuration so that the map layer cannot drift away
#: from the physical body dimensions.
VEHICLE_RADIUS = VehicleParams().bounding_radius

#: Fixed capacities of the JAX representation (see env/maps/jax_adapter.py).
MAX_OBSTACLES = 64
MAX_ARENA_VERTICES = 32

DIFFICULTY_MIN = 0
DIFFICULTY_MAX = 4

_FLOAT_TOL = 1e-6


class MapSchemaError(ValueError):
    """Raised when a map payload violates the schema."""


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Pose:
    """Start pose: position and heading (radians, CCW, 0 = +x)."""

    x: float
    y: float
    heading: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {"x": self.x, "y": self.y, "heading": self.heading}


@dataclass(frozen=True)
class Goal:
    x: float
    y: float
    radius: float = GOAL_RADIUS

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    def to_dict(self) -> Dict[str, float]:
        return {"x": self.x, "y": self.y, "radius": self.radius}


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    radius: float = OBSTACLE_RADIUS

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    def to_dict(self) -> Dict[str, float]:
        return {"x": self.x, "y": self.y, "radius": self.radius}


@dataclass(frozen=True)
class Arena:
    """Arena contour as a CCW simple polygon plus its bounding box."""

    vertices: Tuple[Tuple[float, float], ...]
    width: float
    height: float
    kind: str = "rectangle"

    # -- constructors ------------------------------------------------------ #
    @staticmethod
    def rectangle(width: float, height: float) -> "Arena":
        v = geometry.rect_vertices(width, height)
        return Arena(vertices=_as_tuple(v), width=float(width), height=float(height),
                     kind="rectangle")

    @staticmethod
    def polygon(vertices: Iterable[Sequence[float]], width: float | None = None,
                height: float | None = None, kind: str = "polygon") -> "Arena":
        v = geometry.ensure_ccw(geometry.as_points(vertices))
        xmin, ymin, xmax, ymax = geometry.polygon_bbox(v)
        return Arena(
            vertices=_as_tuple(v),
            width=float(width if width is not None else xmax),
            height=float(height if height is not None else ymax),
            kind=kind,
        )

    @staticmethod
    def l_shape(width: float, height: float, cut_width: float,
                cut_height: float) -> "Arena":
        v = geometry.l_shape_vertices(width, height, cut_width, cut_height)
        return Arena(vertices=_as_tuple(v), width=float(width),
                     height=float(height), kind="l_shape")

    @staticmethod
    def ellipse(width: float, height: float, n: int = 12) -> "Arena":
        v = geometry.ensure_ccw(geometry.ellipse_vertices(width, height, n))
        return Arena(vertices=_as_tuple(v), width=float(width), height=float(height),
                     kind="ellipse")

    # -- accessors --------------------------------------------------------- #
    @property
    def points(self) -> np.ndarray:
        return np.asarray(self.vertices, dtype=np.float64)

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return geometry.polygon_bbox(self.points)

    @property
    def area(self) -> float:
        return geometry.polygon_area(self.points)

    def contains_circle(self, center: Sequence[float], radius: float) -> bool:
        return geometry.circle_inside_polygon(center, radius, self.points)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"type": self.kind, "width": self.width,
                             "height": self.height}
        if self.kind != "rectangle":
            d["vertices"] = [[float(x), float(y)] for x, y in self.vertices]
        return d


@dataclass(frozen=True)
class MapSpec:
    """A complete, self-describing map."""

    version: int = SCHEMA_VERSION
    seed: int = 0
    difficulty: int = 0
    arena: Arena = field(default_factory=lambda: Arena.rectangle(32.0, 24.0))
    start: Pose = field(default_factory=lambda: Pose(4.0, 4.0, 0.0))
    goal: Goal = field(default_factory=lambda: Goal(28.0, 4.0))
    obstacles: Tuple[Obstacle, ...] = ()
    meta: Dict[str, Any] = field(default_factory=dict)

    # -- convenience ------------------------------------------------------- #
    @property
    def obstacle_points(self) -> np.ndarray:
        if not self.obstacles:
            return np.zeros((0, 2), dtype=np.float64)
        return np.asarray([[o.x, o.y] for o in self.obstacles], dtype=np.float64)

    @property
    def obstacle_radii(self) -> np.ndarray:
        if not self.obstacles:
            return np.zeros((0,), dtype=np.float64)
        return np.asarray([o.radius for o in self.obstacles], dtype=np.float64)

    def with_obstacles(self, obstacles: Iterable[Obstacle]) -> "MapSpec":
        return replace(self, obstacles=tuple(obstacles))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "seed": int(self.seed),
            "difficulty": int(self.difficulty),
            "arena": self.arena.to_dict(),
            "start": self.start.to_dict(),
            "goal": self.goal.to_dict(),
            "obstacles": [o.to_dict() for o in self.obstacles],
            "meta": dict(self.meta),
        }


def _as_tuple(v: np.ndarray) -> Tuple[Tuple[float, float], ...]:
    return tuple((float(p[0]), float(p[1])) for p in np.asarray(v, dtype=np.float64))


# --------------------------------------------------------------------------- #
# Strict parsing helpers
# --------------------------------------------------------------------------- #
_ALLOWED_TOP_LEVEL = {"version", "seed", "difficulty", "arena", "start", "goal",
                      "obstacles", "meta"}


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise MapSchemaError(f"{name}: expected an object, got {type(value).__name__}")
    return value


def _require_sequence(value: Any, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise MapSchemaError(f"{name}: expected an array, got {type(value).__name__}")
    return value


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MapSchemaError(f"{name}: expected a number, got {type(value).__name__}")
    f = float(value)
    if not math.isfinite(f):
        raise MapSchemaError(f"{name}: {value!r} is not finite")
    return f


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MapSchemaError(f"{name}: expected an integer, got {type(value).__name__}")
    return int(value)


def _check_keys(payload: Mapping[str, Any], allowed: set[str], name: str) -> None:
    unknown = set(payload) - allowed
    if unknown:
        raise MapSchemaError(f"{name}: unknown field(s) {sorted(unknown)}")


def _parse_arena(payload: Any) -> Arena:
    d = _require_mapping(payload, "arena")
    _check_keys(d, {"type", "width", "height", "vertices"}, "arena")
    if "type" not in d:
        raise MapSchemaError("arena: missing 'type'")
    kind = d["type"]
    if not isinstance(kind, str):
        raise MapSchemaError("arena.type: expected a string")
    if kind not in {"rectangle", "polygon", "l_shape", "ellipse"}:
        raise MapSchemaError(f"arena.type: unsupported value {kind!r}")

    if "width" not in d or "height" not in d:
        raise MapSchemaError("arena: missing 'width'/'height'")
    width = _number(d["width"], "arena.width")
    height = _number(d["height"], "arena.height")
    if width <= 0.0 or height <= 0.0:
        raise MapSchemaError("arena: width and height must be positive")

    if kind == "rectangle":
        if "vertices" in d:
            raise MapSchemaError("arena: rectangle must not carry 'vertices'")
        v = geometry.rect_vertices(width, height)
        return Arena(vertices=_as_tuple(v), width=width, height=height, kind="rectangle")

    if "vertices" not in d:
        raise MapSchemaError(f"arena: {kind!r} requires 'vertices'")
    raw = _require_sequence(d["vertices"], "arena.vertices")
    if not 3 <= len(raw) <= MAX_ARENA_VERTICES:
        raise MapSchemaError(
            f"arena.vertices: expected 3..{MAX_ARENA_VERTICES} vertices, got {len(raw)}")
    pts: List[Tuple[float, float]] = []
    for i, item in enumerate(raw):
        pair = _require_sequence(item, f"arena.vertices[{i}]")
        if len(pair) != 2:
            raise MapSchemaError(f"arena.vertices[{i}]: expected [x, y]")
        pts.append((_number(pair[0], f"arena.vertices[{i}].x"),
                    _number(pair[1], f"arena.vertices[{i}].y")))
    v = geometry.as_points(pts)
    if not geometry.polygon_is_simple(v):
        raise MapSchemaError("arena.vertices: polygon is self-intersecting or degenerate")
    return Arena(vertices=_as_tuple(geometry.ensure_ccw(v)), width=width,
                 height=height, kind=kind)


def _parse_pose(payload: Any) -> Pose:
    d = _require_mapping(payload, "start")
    _check_keys(d, {"x", "y", "heading"}, "start")
    for key in ("x", "y"):
        if key not in d:
            raise MapSchemaError(f"start: missing '{key}'")
    return Pose(
        x=_number(d["x"], "start.x"),
        y=_number(d["y"], "start.y"),
        heading=_number(d.get("heading", 0.0), "start.heading"),
    )


def _parse_goal(payload: Any) -> Goal:
    d = _require_mapping(payload, "goal")
    _check_keys(d, {"x", "y", "radius"}, "goal")
    for key in ("x", "y"):
        if key not in d:
            raise MapSchemaError(f"goal: missing '{key}'")
    radius = _number(d.get("radius", GOAL_RADIUS), "goal.radius")
    if radius <= 0.0:
        raise MapSchemaError("goal.radius: must be positive")
    return Goal(x=_number(d["x"], "goal.x"), y=_number(d["y"], "goal.y"), radius=radius)


def _parse_obstacles(payload: Any) -> Tuple[Obstacle, ...]:
    raw = _require_sequence(payload, "obstacles")
    if len(raw) > MAX_OBSTACLES:
        raise MapSchemaError(
            f"obstacles: at most {MAX_OBSTACLES} are supported, got {len(raw)}")
    out: List[Obstacle] = []
    for i, item in enumerate(raw):
        d = _require_mapping(item, f"obstacles[{i}]")
        _check_keys(d, {"x", "y", "radius"}, f"obstacles[{i}]")
        for key in ("x", "y"):
            if key not in d:
                raise MapSchemaError(f"obstacles[{i}]: missing '{key}'")
        radius = _number(d.get("radius", OBSTACLE_RADIUS), f"obstacles[{i}].radius")
        if radius <= 0.0:
            raise MapSchemaError(f"obstacles[{i}].radius: must be positive")
        out.append(Obstacle(x=_number(d["x"], f"obstacles[{i}].x"),
                            y=_number(d["y"], f"obstacles[{i}].y"),
                            radius=radius))
    return tuple(out)


def map_from_dict(payload: Any) -> MapSpec:
    """Parse and schema-validate a map payload.  Raises :class:`MapSchemaError`."""
    d = _require_mapping(payload, "map")
    _check_keys(d, _ALLOWED_TOP_LEVEL, "map")
    if "version" not in d:
        raise MapSchemaError("map: missing 'version'")
    version = _integer(d["version"], "version")
    if version != SCHEMA_VERSION:
        raise MapSchemaError(
            f"version: unsupported schema version {version} (expected {SCHEMA_VERSION})")

    difficulty = _integer(d.get("difficulty", 0), "difficulty")
    if not DIFFICULTY_MIN <= difficulty <= DIFFICULTY_MAX:
        raise MapSchemaError(
            f"difficulty: expected {DIFFICULTY_MIN}..{DIFFICULTY_MAX}, got {difficulty}")

    seed = _integer(d.get("seed", 0), "seed")

    for key in ("arena", "start", "goal", "obstacles"):
        if key not in d:
            raise MapSchemaError(f"map: missing '{key}'")

    meta = d.get("meta", {})
    meta = dict(_require_mapping(meta, "meta")) if meta is not None else {}

    spec = MapSpec(
        version=version,
        seed=seed,
        difficulty=difficulty,
        arena=_parse_arena(d["arena"]),
        start=_parse_pose(d["start"]),
        goal=_parse_goal(d["goal"]),
        obstacles=_parse_obstacles(d["obstacles"]),
        meta=meta,
    )
    return spec


def map_to_dict(spec: MapSpec) -> Dict[str, Any]:
    """Serialize a :class:`MapSpec` to a JSON-compatible dict."""
    if not isinstance(spec, MapSpec):
        raise TypeError("map_to_dict expects a MapSpec")
    return spec.to_dict()


# --------------------------------------------------------------------------- #
# Standard obstacle radius check
# --------------------------------------------------------------------------- #
def standard_radius_violations(spec: MapSpec, tol: float = _FLOAT_TOL) -> List[str]:
    """Return errors for obstacles/goal that deviate from the standard radii."""
    errors: List[str] = []
    for i, o in enumerate(spec.obstacles):
        if abs(o.radius - OBSTACLE_RADIUS) > tol:
            errors.append(
                f"obstacles[{i}].radius: expected {OBSTACLE_RADIUS}, got {o.radius}")
    if abs(spec.goal.radius - GOAL_RADIUS) > tol:
        errors.append(f"goal.radius: expected {GOAL_RADIUS}, got {spec.goal.radius}")
    return errors
