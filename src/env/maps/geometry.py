"""2D geometry used by map generation, validation, LiDAR and collisions.

Pure NumPy (float64) on the CPU.  Nothing here is differentiable or jitted;
the JAX twin of the few functions that the physics needs at runtime lives in
``env/sensors/lidar.py`` and ``env/vehicle/collisions.py``.

Conventions
-----------
* World frame: ``x`` right, ``y`` up, angles counter-clockwise, radians.
* A polygon is an ordered, closed vertex ring (the last vertex connects back to
  the first one).  Interior polygons are counter-clockwise (CCW), so the
  outward normal of edge ``(v[i], v[i+1])`` is ``(dy, -dx) / |.|``.
* The *arena* is always a simple polygon.  A rectangle is just a polygon with
  four vertices, which keeps the runtime code shape-uniform.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

import numpy as np

Point = np.ndarray
Polygon = np.ndarray

EPS = 1e-9


# --------------------------------------------------------------------------- #
# Basic helpers
# --------------------------------------------------------------------------- #
def as_points(vertices: Iterable[Sequence[float]]) -> Polygon:
    """Return an ``(n, 2)`` float64 array of vertices."""
    arr = np.asarray([[float(x), float(y)] for x, y in vertices], dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("vertices must be a sequence of (x, y) pairs")
    return arr


def cross2(a: np.ndarray, b: np.ndarray) -> float:
    """2D cross product ``a.x * b.y - a.y * b.x``."""
    return float(a[0] * b[1] - a[1] * b[0])


def polygon_signed_area(vertices: Polygon) -> float:
    """Shoelace area; positive for CCW rings."""
    v = np.asarray(vertices, dtype=np.float64)
    x, y = v[:, 0], v[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_area(vertices: Polygon) -> float:
    return abs(polygon_signed_area(vertices))


def is_ccw(vertices: Polygon) -> bool:
    return polygon_signed_area(vertices) > 0.0


def ensure_ccw(vertices: Polygon) -> Polygon:
    v = np.asarray(vertices, dtype=np.float64)
    return v if is_ccw(v) else v[::-1].copy()


def polygon_bbox(vertices: Polygon) -> Tuple[float, float, float, float]:
    """Return ``(xmin, ymin, xmax, ymax)``."""
    v = np.asarray(vertices, dtype=np.float64)
    return (float(v[:, 0].min()), float(v[:, 1].min()),
            float(v[:, 0].max()), float(v[:, 1].max()))


def polygon_edges(vertices: Polygon) -> np.ndarray:
    """Return ``(n, 2, 2)`` array of consecutive edges ``(a, b)``."""
    v = np.asarray(vertices, dtype=np.float64)
    return np.stack([v, np.roll(v, -1, axis=0)], axis=1)


def polygon_perimeter(vertices: Polygon) -> float:
    e = polygon_edges(vertices)
    return float(np.linalg.norm(e[:, 1] - e[:, 0], axis=1).sum())


# --------------------------------------------------------------------------- #
# Distances
# --------------------------------------------------------------------------- #
def closest_point_on_segment(point: Point, a: Point, b: Point) -> Point:
    p = np.asarray(point, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return a.copy()
    t = float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return a + t * ab


def distance_point_to_segment(point: Point, a: Point, b: Point) -> float:
    return float(np.linalg.norm(np.asarray(point) - closest_point_on_segment(point, a, b)))


def distance_point_to_segments(point: Point, edges: np.ndarray) -> float:
    """Minimum distance from ``point`` to a set of ``(n, 2, 2)`` edges."""
    e = np.asarray(edges, dtype=np.float64)
    if e.size == 0:
        return math.inf
    p = np.asarray(point, dtype=np.float64)
    a, b = e[:, 0], e[:, 1]
    ab = b - a
    denom = np.sum(ab * ab, axis=1)
    safe = np.where(denom > 1e-12, denom, 1.0)
    t = np.sum((p - a) * ab, axis=1) / safe
    t = np.clip(np.where(denom > 1e-12, t, 0.0), 0.0, 1.0)
    proj = a + t[:, None] * ab
    return float(np.min(np.linalg.norm(p - proj, axis=1)))


def distance_to_boundary(point: Point, vertices: Polygon) -> float:
    return distance_point_to_segments(point, polygon_edges(vertices))


def signed_distance_to_boundary(point: Point, vertices: Polygon) -> float:
    """Positive inside the arena, negative outside."""
    d = distance_to_boundary(point, vertices)
    return d if point_in_polygon(point, vertices) else -d


def distance_to_circle(point: Point, center: Point, radius: float) -> float:
    """Signed gap to a disc: positive outside, negative inside."""
    return float(np.linalg.norm(np.asarray(point, dtype=np.float64)
                                - np.asarray(center, dtype=np.float64))) - radius


# --------------------------------------------------------------------------- #
# Predicates
# --------------------------------------------------------------------------- #
def segments_intersect(a1: Point, a2: Point, b1: Point, b2: Point) -> bool:
    """Proper or touching intersection of two closed segments."""
    a1 = np.asarray(a1, dtype=np.float64)
    a2 = np.asarray(a2, dtype=np.float64)
    b1 = np.asarray(b1, dtype=np.float64)
    b2 = np.asarray(b2, dtype=np.float64)

    r = a2 - a1
    s = b2 - b1
    denom = cross2(r, s)
    qp = b1 - a1
    if abs(denom) < 1e-12:  # parallel
        if abs(cross2(qp, r)) > 1e-12:
            return False
        rr = float(r @ r)
        if rr < 1e-12:
            return bool(np.linalg.norm(b1 - a1) < 1e-9)
        t0 = float(qp @ r / rr)
        t1 = t0 + float(s @ r / rr)
        lo, hi = min(t0, t1), max(t0, t1)
        return hi >= -1e-12 and lo <= 1.0 + 1e-12
    t = cross2(qp, s) / denom
    u = cross2(qp, r) / denom
    return (-1e-12 <= t <= 1.0 + 1e-12) and (-1e-12 <= u <= 1.0 + 1e-12)


def polygon_is_simple(vertices: Polygon) -> bool:
    """True if the vertex ring has no self-intersections and non-zero area."""
    v = np.asarray(vertices, dtype=np.float64)
    n = len(v)
    if n < 3 or polygon_area(v) < 1e-9:
        return False
    edges = polygon_edges(v)
    for i in range(n):
        a1, a2 = edges[i]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue  # adjacent edges share a vertex by construction
            b1, b2 = edges[j]
            if segments_intersect(a1, a2, b1, b2):
                return False
    return True


def point_in_polygon(point: Point, vertices: Polygon, tol: float = 1e-9) -> bool:
    """Even-odd rule; points on the boundary count as inside."""
    p = np.asarray(point, dtype=np.float64)
    v = np.asarray(vertices, dtype=np.float64)
    if len(v) < 3:
        return False
    if distance_point_to_segments(p, polygon_edges(v)) <= tol:
        return True
    x, y = float(p[0]), float(p[1])
    inside = False
    n = len(v)
    for i in range(n):
        x1, y1 = v[i]
        x2, y2 = v[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xint > x:
                inside = not inside
    return inside


def circle_inside_polygon(center: Point, radius: float, vertices: Polygon,
                          tol: float = 1e-9) -> bool:
    """True if a full disc of ``radius`` fits inside the polygon."""
    c = np.asarray(center, dtype=np.float64)
    return point_in_polygon(c, vertices) and (
        distance_to_boundary(c, vertices) >= radius - tol
    )


def ray_segment_hit(origin: Point, direction: Point, a: Point, b: Point) -> float:
    """Distance ``t >= 0`` along the ray ``origin + t * direction`` to a segment.

    ``direction`` must be a unit vector.  Returns ``inf`` when the ray and the
    segment do not meet.
    """
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    e = b - a
    denom = cross2(d, e)
    if abs(denom) < 1e-12:
        return math.inf
    w = a - o
    t = cross2(w, e) / denom
    u = cross2(w, d) / denom
    if t >= -1e-12 and -1e-12 <= u <= 1.0 + 1e-12:
        return max(t, 0.0)
    return math.inf


# --------------------------------------------------------------------------- #
# Arena shape constructors
# --------------------------------------------------------------------------- #
def rect_vertices(width: float, height: float) -> Polygon:
    w, h = float(width), float(height)
    return np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float64)


def l_shape_vertices(width: float, height: float,
                     cut_width: float, cut_height: float) -> Polygon:
    """L-shaped arena: a rectangle with the top-right corner removed.

    ``cut_width`` / ``cut_height`` are the sizes of the removed corner and must
    leave a positive-width corridor on both arms.
    """
    w, h = float(width), float(height)
    cw, ch = float(cut_width), float(cut_height)
    if not (0.0 < cw < w and 0.0 < ch < h):
        raise ValueError("L-shape cut must be strictly inside the rectangle")
    return np.array(
        [[0.0, 0.0], [w, 0.0], [w, h - ch], [w - cw, h - ch], [w - cw, h], [0.0, h]],
        dtype=np.float64,
    )


def ellipse_vertices(width: float, height: float, n: int = 12) -> Polygon:
    """Polygon approximation of an ellipse inscribed in ``width x height``."""
    if n < 3:
        raise ValueError("n must be >= 3")
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    cx, cy = float(width) / 2.0, float(height) / 2.0
    return np.stack([cx + cx * np.cos(t), cy + cy * np.sin(t)], axis=1)


def ellipse_vertices_ccw(width: float, height: float, n: int = 12) -> Polygon:
    """Same as :func:`ellipse_vertices`, guaranteed CCW."""
    return ensure_ccw(ellipse_vertices(width, height, n))


# --------------------------------------------------------------------------- #
# Rays (CPU reference implementation, used by tests and the LiDAR unit test)
# --------------------------------------------------------------------------- #
def ray_arena_hit(origin: Point, direction: Point, vertices: Polygon) -> float:
    """Distance from ``origin`` to the arena boundary along ``direction``."""
    best = math.inf
    for a, b in polygon_edges(vertices):
        t = ray_segment_hit(origin, direction, a, b)
        best = min(best, t)
    return best


def ray_circle_hit(origin: Point, direction: Point, center: Point,
                   radius: float) -> float:
    """Distance to the first hit of a circle, or ``inf``."""
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    m = o - c
    b = float(m @ d)
    cc = float(m @ m) - radius * radius
    disc = b * b - cc
    if disc < 0.0:
        return math.inf
    sq = math.sqrt(disc)
    t1, t2 = -b - sq, -b + sq
    if t1 > 1e-12:
        return t1
    if t2 > 1e-12:
        return t2
    return math.inf
