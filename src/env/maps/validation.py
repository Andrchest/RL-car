"""Geometric validation and disc-reachability checking for maps.

Two distinct questions are answered here:

1. **Invariants** — is the map geometrically legal (obstacles inside the arena,
   no overlaps, start/goal clear of everything, ...)?
2. **Reachability** — can a *disc of radius ``vehicle_radius``* travel from the
   start to the goal without touching anything?

The reachability oracle uses an A* search on an auxiliary occupancy grid whose
blocked set is the Minkowski inflation of every obstacle and of the arena
boundary by ``vehicle_radius + clearance``.  This is a *geometric* test: it does
**not** prove that the dynamics of the car (limited steering angle, inertia,
needing to manoeuvre out of a dead end) can execute the route.  See
``docs/MAPS.md`` for that documented limitation.

Path planning is used for generation / validation / debugging only — it is
never placed into the agent observation.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import geometry
from .schema import (GOAL_RADIUS, OBSTACLE_RADIUS, VEHICLE_RADIUS, MapSpec,
                     standard_radius_violations)

#: Default occupancy-grid resolution in world units (spec allows 0.25 .. 0.5).
DEFAULT_RESOLUTION = 0.35
#: Default extra clearance added to the vehicle radius when inflating.
DEFAULT_CLEARANCE = 0.1


# --------------------------------------------------------------------------- #
# Vectorised predicates
# --------------------------------------------------------------------------- #
def points_in_polygon(points: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Vectorised even-odd point-in-polygon test for ``(N, 2)`` points."""
    p = np.atleast_2d(np.asarray(points, dtype=np.float64))
    v = np.asarray(vertices, dtype=np.float64)
    x = p[:, 0][:, None]
    y = p[:, 1][:, None]
    x1, y1 = v[:, 0][None, :], v[:, 1][None, :]
    x2, y2 = np.roll(v[:, 0], -1)[None, :], np.roll(v[:, 1], -1)[None, :]
    straddles = (y1 > y) != (y2 > y)
    dy = np.where(np.abs(y2 - y1) > 1e-12, y2 - y1, 1e-12)
    xint = x1 + (y - y1) * (x2 - x1) / dy
    crossings = np.sum(straddles & (xint > x), axis=1)
    return (crossings % 2) == 1


def distance_to_edges(points: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Distance from each point to the closest of the given ``(E, 2, 2)`` edges."""
    p = np.atleast_2d(np.asarray(points, dtype=np.float64))
    e = np.asarray(edges, dtype=np.float64)
    a, b = e[:, 0], e[:, 1]                      # (E, 2)
    ab = b - a                                   # (E, 2)
    denom = np.sum(ab * ab, axis=1)              # (E,)
    safe = np.where(denom > 1e-12, denom, 1.0)
    rel = p[:, None, :] - a[None, :, :]           # (N, E, 2)
    t = np.sum(rel * ab[None, :, :], axis=2) / safe[None, :]
    t = np.clip(np.where(denom[None, :] > 1e-12, t, 0.0), 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    return np.min(np.linalg.norm(p[:, None, :] - proj, axis=2), axis=1)


def distances_to_circles(points: np.ndarray, centers: np.ndarray,
                         radii: np.ndarray | float = 0.0) -> np.ndarray:
    """Signed gap to each disc: ``(N, M)`` array (negative means inside)."""
    p = np.atleast_2d(np.asarray(points, dtype=np.float64))
    c = np.atleast_2d(np.asarray(centers, dtype=np.float64))
    if c.size == 0:
        return np.full((p.shape[0], 0), np.inf)
    r = np.asarray(radii, dtype=np.float64)
    if r.ndim == 0:
        r = np.full((c.shape[0],), float(r))
    d = np.linalg.norm(p[:, None, :] - c[None, :, :], axis=2)
    return d - r[None, :]


# --------------------------------------------------------------------------- #
# Occupancy grid + A*
# --------------------------------------------------------------------------- #
@dataclass
class OccupancyGrid:
    """Boolean free-space grid with its world-to-cell mapping."""

    free: np.ndarray          # (ny, nx) bool, True = drivable
    origin: Tuple[float, float]
    resolution: float

    @property
    def shape(self) -> Tuple[int, int]:
        return self.free.shape

    def cell_to_world(self, iy: int, ix: int) -> Tuple[float, float]:
        return (self.origin[0] + (ix + 0.5) * self.resolution,
                self.origin[1] + (iy + 0.5) * self.resolution)

    def world_to_cell(self, point: Sequence[float]) -> Tuple[int, int]:
        ix = int(math.floor((float(point[0]) - self.origin[0]) / self.resolution))
        iy = int(math.floor((float(point[1]) - self.origin[1]) / self.resolution))
        return iy, ix

    def is_free(self, iy: int, ix: int) -> bool:
        ny, nx = self.shape
        return 0 <= iy < ny and 0 <= ix < nx and bool(self.free[iy, ix])

    def nearest_free_cell(self, point: Sequence[float]) -> Optional[Tuple[int, int]]:
        """BFS outwards from ``point``'s cell until a free cell is found."""
        iy, ix = self.world_to_cell(point)
        ny, nx = self.shape
        if self.is_free(iy, ix):
            return iy, ix
        best = None
        best_d = math.inf
        cy, cx = iy, ix
        for r in range(1, max(ny, nx)):
            i0, i1 = max(0, cy - r), min(ny, cy + r + 1)
            j0, j1 = max(0, cx - r), min(nx, cx + r + 1)
            if i0 >= i1 or j0 >= j1:
                break
            sub = self.free[i0:i1, j0:j1]
            if sub.any():
                idx = np.argwhere(sub)
                world = np.stack([self.origin[1] + (idx[:, 1] + j0 + 0.5) * self.resolution,
                                  self.origin[0] + (idx[:, 0] + i0 + 0.5) * self.resolution],
                                 axis=1)
                d = np.linalg.norm(world - np.asarray(point, dtype=np.float64), axis=1)
                k = int(np.argmin(d))
                if float(d[k]) < best_d:
                    best_d = float(d[k])
                    best = (int(idx[k, 0] + i0), int(idx[k, 1] + j0))
                break
        return best


def build_occupancy_grid(spec: MapSpec, vehicle_radius: float = VEHICLE_RADIUS,
                         clearance: float = DEFAULT_CLEARANCE,
                         resolution: float = DEFAULT_RESOLUTION,
                         extra_blockers: Sequence[Tuple[float, float, float]] = (),
                         ) -> OccupancyGrid:
    """Inflate the arena boundary and every obstacle by ``vehicle_radius + clearance``.

    ``extra_blockers`` are additional ``(x, y, radius)`` discs blocked on top of
    the map geometry.  They are used to test whether a *second*, independent
    route exists (level 4).
    """
    xmin, ymin, xmax, ymax = spec.arena.bbox
    pad = 2.0 * resolution
    x0, y0 = xmin - pad, ymin - pad
    nx = max(2, int(math.ceil((xmax - x0 + pad) / resolution)))
    ny = max(2, int(math.ceil((ymax - y0 + pad) / resolution)))
    xs = x0 + (np.arange(nx) + 0.5) * resolution
    ys = y0 + (np.arange(ny) + 0.5) * resolution
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)

    v = spec.arena.points
    inside = points_in_polygon(pts, v)
    edge_clear = distance_to_edges(pts, geometry.polygon_edges(v))
    free = inside & (edge_clear >= vehicle_radius + clearance)

    if spec.obstacles:
        centers = spec.obstacle_points
        radii = spec.obstacle_radii
        gaps = distances_to_circles(pts, centers, radii + vehicle_radius + clearance)
        free &= np.all(gaps >= 0.0, axis=1)

    if extra_blockers:
        b = np.asarray(extra_blockers, dtype=np.float64)
        gaps = distances_to_circles(pts, b[:, :2], b[:, 2] + vehicle_radius)
        free &= np.all(gaps >= 0.0, axis=1)

    return OccupancyGrid(free=free.reshape(ny, nx), origin=(x0, y0), resolution=resolution)


_MOVES = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)),
          (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)))


def astar(grid: OccupancyGrid, start: Sequence[float],
          goal: Sequence[float]) -> Optional[Tuple[float, List[Tuple[int, int]]]]:
    """Shortest 8-connected path avoiding blocked cells and corner cutting.

    Returns ``(length_in_world_units, cells)`` or ``None`` when unreachable.
    """
    start_cell = grid.nearest_free_cell(start)
    goal_cell = grid.nearest_free_cell(goal)
    if start_cell is None or goal_cell is None:
        return None

    def heuristic(c: Tuple[int, int]) -> float:
        return math.hypot(c[0] - goal_cell[0], c[1] - goal_cell[1]) * grid.resolution

    open_heap: List[Tuple[float, Tuple[int, int]]] = [(heuristic(start_cell), start_cell)]
    best: Dict[Tuple[int, int], float] = {start_cell: 0.0}
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    closed: set[Tuple[int, int]] = set()

    while open_heap:
        _, cell = heapq.heappop(open_heap)
        if cell in closed:
            continue
        closed.add(cell)
        if cell == goal_cell:
            path = [cell]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            path.reverse()
            return best[cell], path
        iy, ix = cell
        for dy, dx, step in _MOVES:
            ny, nx = iy + dy, ix + dx
            if not grid.is_free(ny, nx):
                continue
            if dy != 0 and dx != 0:  # forbid diagonal corner cutting
                if not (grid.is_free(iy, ix + dx) and grid.is_free(iy + dy, ix)):
                    continue
            cost = best[cell] + step * grid.resolution
            ncell = (ny, nx)
            if cost < best.get(ncell, math.inf):
                best[ncell] = cost
                parent[ncell] = cell
                heapq.heappush(open_heap, (cost + heuristic(ncell), ncell))
    return None


def path_to_world(grid: OccupancyGrid, cells: Sequence[Tuple[int, int]]) -> np.ndarray:
    return np.asarray([grid.cell_to_world(iy, ix) for iy, ix in cells], dtype=np.float64)


def plan_path(spec: MapSpec, vehicle_radius: float = VEHICLE_RADIUS,
              clearance: float = DEFAULT_CLEARANCE,
              resolution: float = DEFAULT_RESOLUTION) -> Optional[np.ndarray]:
    """Disc-reachable route (world coordinates) or ``None``."""
    grid = build_occupancy_grid(spec, vehicle_radius, clearance, resolution)
    result = astar(grid, (spec.start.x, spec.start.y), (spec.goal.x, spec.goal.y))
    if result is None:
        return None
    _, cells = result
    return path_to_world(grid, cells)


# --------------------------------------------------------------------------- #
# Validation report
# --------------------------------------------------------------------------- #
@dataclass
class ValidationReport:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def raise_if_invalid(self) -> None:
        if not self.ok:
            raise MapValidationError(self.errors)

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "errors": list(self.errors),
                "warnings": list(self.warnings), "metrics": dict(self.metrics)}


class MapValidationError(ValueError):
    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) if self.errors else "invalid map")


def straight_line_blocked(spec: MapSpec, vehicle_radius: float = VEHICLE_RADIUS,
                          samples: int = 256) -> bool:
    """True if the straight start->goal segment touches an inflated obstacle."""
    if not spec.obstacles:
        return False
    p0 = np.array([spec.start.x, spec.start.y])
    p1 = np.array([spec.goal.x, spec.goal.y])
    t = np.linspace(0.0, 1.0, samples)[:, None]
    pts = p0[None, :] + t * (p1 - p0)[None, :]
    gaps = distances_to_circles(pts, spec.obstacle_points,
                                spec.obstacle_radii + vehicle_radius)
    return bool(np.any(gaps < 0.0))


def free_space_fraction(spec: MapSpec, resolution: float = 0.5) -> float:
    """Share of the arena area that a vehicle-radius disc can occupy."""
    grid = build_occupancy_grid(spec, VEHICLE_RADIUS, 0.0, resolution)
    return float(grid.free.mean())


def validate_map(spec: MapSpec,
                 vehicle_radius: float = VEHICLE_RADIUS,
                 clearance: float = DEFAULT_CLEARANCE,
                 resolution: float = DEFAULT_RESOLUTION,
                 require_standard_radius: bool = True,
                 check_reachability: bool = True) -> ValidationReport:
    """Check every geometric invariant plus disc-reachability."""
    errors: List[str] = []
    warnings: List[str] = []
    metrics: Dict[str, Any] = {}

    # --- schema-level radius conventions -------------------------------- #
    if require_standard_radius:
        errors.extend(standard_radius_violations(spec))

    # --- arena ----------------------------------------------------------- #
    v = spec.arena.points
    if not geometry.polygon_is_simple(v):
        errors.append("arena: polygon is not simple")
    if geometry.polygon_area(v) < 1e-6:
        errors.append("arena: degenerate (zero area)")
    xmin, ymin, xmax, ymax = spec.arena.bbox
    metrics["arena_area"] = float(geometry.polygon_area(v))
    metrics["arena_bbox"] = [xmin, ymin, xmax, ymax]
    metrics["arena_vertices"] = int(len(v))

    # --- obstacles -------------------------------------------------------- #
    centers = spec.obstacle_points
    radii = spec.obstacle_radii
    metrics["obstacle_count"] = int(len(radii))
    for i, (c, r) in enumerate(zip(centers, radii)):
        if not geometry.circle_inside_polygon(c, r, v):
            errors.append(f"obstacles[{i}]: does not fit inside the arena")
    if len(radii) > 1:
        # gap(i, j) = |c_i - c_j| - r_i - r_j  (positive means no overlap)
        gaps = distances_to_circles(centers, centers, radii) - radii[:, None]
        gaps = np.where(np.eye(len(radii), dtype=bool), np.inf, gaps)
        if np.any(gaps < -1e-6):
            i, j = np.unravel_index(np.argmin(gaps), gaps.shape)
            errors.append(f"obstacles[{i}] and obstacles[{j}] overlap")

    # --- start ------------------------------------------------------------ #
    s = np.array([spec.start.x, spec.start.y])
    if not spec.arena.contains_circle(s, vehicle_radius):
        errors.append("start: vehicle does not fit inside the arena")
    if spec.obstacles:
        gaps = distances_to_circles(s[None, :], centers, radii + vehicle_radius)
        if np.any(gaps < -1e-6):
            errors.append("start: vehicle overlaps an obstacle")

    # --- goal ------------------------------------------------------------- #
    g = np.array([spec.goal.x, spec.goal.y])
    if not spec.arena.contains_circle(g, spec.goal.radius):
        errors.append("goal: does not fit inside the arena")
    if spec.obstacles:
        gaps = distances_to_circles(g[None, :], centers, radii + spec.goal.radius)
        if np.any(gaps < -1e-6):
            errors.append("goal: overlaps an obstacle")

    straight = float(np.linalg.norm(g - s))
    metrics["straight_distance"] = straight
    metrics["straight_blocked"] = straight_line_blocked(spec, vehicle_radius)
    metrics["min_start_clearance"] = float(
        geometry.distance_to_boundary(s, v) - vehicle_radius)

    # --- reachability ----------------------------------------------------- #
    if check_reachability:
        grid = build_occupancy_grid(spec, vehicle_radius, clearance, resolution)
        result = astar(grid, s, g)
        if result is None:
            errors.append("path: goal is not reachable for a disc of the vehicle radius")
            metrics["path_length"] = None
            metrics["detour_factor"] = None
        else:
            length, _cells = result
            metrics["path_length"] = float(length)
            metrics["detour_factor"] = float(length / straight) if straight > 1e-9 else 1.0
        metrics["free_space_fraction"] = float(grid.free.mean())
        metrics["grid_resolution"] = float(resolution)
    else:
        warnings.append("reachability check skipped")

    # --- start orientation sanity ---------------------------------------- #
    if not math.isfinite(spec.start.heading):
        errors.append("start.heading: not finite")

    return ValidationReport(ok=not errors, errors=errors, warnings=warnings,
                            metrics=metrics)
