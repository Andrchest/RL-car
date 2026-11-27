"""Fixed-shape JAX representation of a map.

The runtime environment must not retrace when the map changes, so map *content*
(obstacle positions, arena vertices, start, goal) is stored in JAX arrays with
static capacities and dynamic active masks:

* ``obstacle_positions`` — ``(MAX_OBSTACLES, 2)`` float32
* ``obstacle_radius``    — ``(MAX_OBSTACLES,)`` float32 (0 for inactive slots)
* ``obstacle_active``    — ``(MAX_OBSTACLES,)`` bool
* ``arena_vertices``     — ``(MAX_ARENA_VERTICES, 2)`` float32
* ``arena_vertex_active``— ``(MAX_ARENA_VERTICES,)`` bool
* ``arena_edge_active``  — ``(MAX_ARENA_VERTICES,)`` bool (edge i: v[i] -> v[i+1])

Inactive slots are masked out by every consumer (LiDAR, collisions); their
coordinates are zero-filled so no NaN/Inf can leak in.
"""

from __future__ import annotations

from typing import Any, Dict

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from . import schema
from .schema import MAX_ARENA_VERTICES, MAX_OBSTACLES, MapSpec

FAR_AWAY = 1.0e6


class MapArrays(eqx.Module):
    """Pytree holding one map in fixed-shape JAX form."""

    obstacle_positions: jnp.ndarray
    obstacle_radius: jnp.ndarray
    obstacle_active: jnp.ndarray
    arena_vertices: jnp.ndarray
    arena_vertex_active: jnp.ndarray
    arena_edge_active: jnp.ndarray
    goal_position: jnp.ndarray
    goal_radius: jnp.ndarray
    start_pose: jnp.ndarray
    arena_min: jnp.ndarray
    arena_max: jnp.ndarray
    obstacle_count: jnp.ndarray

    # -- derived quantities ------------------------------------------------ #
    @property
    def arena_edge_count(self) -> jnp.ndarray:
        """Number of *real* vertices, i.e. the ring length used for wrapping."""
        return jnp.maximum(self.arena_vertex_active.sum(), 1)

    @property
    def arena_edges(self) -> jnp.ndarray:
        """``(E, 2, 2)`` edges ``v[i] -> v[(i+1) mod n]``.

        The wrap-around index uses the *real* vertex count, so the closing edge
        of the ring is correct for every arena size (a plain ``roll`` over the
        padded array would connect the last real vertex to a padding slot).
        Only entries where ``arena_edge_active`` is true are meaningful.
        """
        n = self.arena_edge_count
        idx = jnp.mod(jnp.arange(self.arena_vertices.shape[0]) + 1, n)
        return jnp.stack([self.arena_vertices, self.arena_vertices[idx]], axis=1)

    @property
    def arena_edge_active_mask(self) -> jnp.ndarray:
        """Edges are active exactly where the *starting* vertex of the edge is."""
        return self.arena_edge_active


def _pad_rows(arr: np.ndarray, rows: int) -> np.ndarray:
    out = np.zeros((rows, 2), dtype=np.float32)
    n = min(rows, arr.shape[0])
    if n:
        out[:n] = arr[:n]
    return out


def _pad_vec(arr: np.ndarray, rows: int) -> np.ndarray:
    out = np.zeros((rows,), dtype=np.float32)
    n = min(rows, arr.shape[0])
    if n:
        out[:n] = arr[:n]
    return out


def to_arrays(spec: MapSpec) -> MapArrays:
    """Convert a :class:`MapSpec` into its fixed-shape JAX twin."""
    n_obs = len(spec.obstacles)
    if n_obs > MAX_OBSTACLES:
        raise ValueError(f"map has {n_obs} obstacles, capacity is {MAX_OBSTACLES}")

    pts = spec.obstacle_points if n_obs else np.zeros((0, 2))
    radii = spec.obstacle_radii if n_obs else np.zeros((0,))
    active = np.zeros((MAX_OBSTACLES,), dtype=bool)
    active[:n_obs] = True

    verts = spec.arena.points
    n_v = len(verts)
    if n_v > MAX_ARENA_VERTICES:
        raise ValueError(f"arena has {n_v} vertices, capacity is {MAX_ARENA_VERTICES}")
    v_active = np.zeros((MAX_ARENA_VERTICES,), dtype=bool)
    v_active[:n_v] = True
    # edge i joins vertex i and i+1 *within the real ring*, so the wrap-around
    # edge is i = n_v - 1 (not i = MAX_ARENA_VERTICES - 1).
    e_active = np.zeros((MAX_ARENA_VERTICES,), dtype=bool)
    e_active[:n_v] = True

    arena_positions = _pad_rows(np.asarray(verts, dtype=np.float32), MAX_ARENA_VERTICES)
    if n_v < MAX_ARENA_VERTICES:
        # Place padding vertices on the last real vertex so any accidental use is
        # degenerate (zero-length edge) instead of a random segment.
        arena_positions[n_v:] = np.asarray(verts[-1], dtype=np.float32)

    xmin, ymin, xmax, ymax = spec.arena.bbox

    return MapArrays(
        obstacle_positions=jnp.asarray(_pad_rows(np.asarray(pts, dtype=np.float32),
                                                 MAX_OBSTACLES)),
        obstacle_radius=jnp.asarray(_pad_vec(np.asarray(radii, dtype=np.float32),
                                             MAX_OBSTACLES)),
        obstacle_active=jnp.asarray(active),
        arena_vertices=jnp.asarray(arena_positions),
        arena_vertex_active=jnp.asarray(v_active),
        arena_edge_active=jnp.asarray(e_active),
        goal_position=jnp.asarray([spec.goal.x, spec.goal.y], dtype=jnp.float32),
        goal_radius=jnp.asarray(spec.goal.radius, dtype=jnp.float32),
        start_pose=jnp.asarray([spec.start.x, spec.start.y, spec.start.heading],
                               dtype=jnp.float32),
        arena_min=jnp.asarray([xmin, ymin], dtype=jnp.float32),
        arena_max=jnp.asarray([xmax, ymax], dtype=jnp.float32),
        obstacle_count=jnp.asarray(n_obs, dtype=jnp.int32),
    )


def from_arrays(arrays: MapArrays, *, seed: int = 0, difficulty: int = 0,
                meta: Dict[str, Any] | None = None) -> MapSpec:
    """Inverse of :func:`to_arrays` (padding slots are dropped)."""
    n_obs = int(np.asarray(arrays.obstacle_count))
    n_v = int(np.asarray(arrays.arena_vertex_active).sum())
    verts = np.asarray(arrays.arena_vertices)[:n_v]
    arena = schema.Arena(vertices=tuple((float(x), float(y)) for x, y in verts),
                         width=float(np.asarray(arrays.arena_max[0])),
                         height=float(np.asarray(arrays.arena_max[1])),
                         kind="polygon")
    pts = np.asarray(arrays.obstacle_positions)[:n_obs]
    radii = np.asarray(arrays.obstacle_radius)[:n_obs]
    goal = schema.Goal(float(np.asarray(arrays.goal_position[0])),
                       float(np.asarray(arrays.goal_position[1])),
                       float(np.asarray(arrays.goal_radius)))
    start = schema.Pose(float(np.asarray(arrays.start_pose[0])),
                        float(np.asarray(arrays.start_pose[1])),
                        float(np.asarray(arrays.start_pose[2])))
    return MapSpec(seed=int(seed), difficulty=int(difficulty), arena=arena,
                   start=start, goal=goal,
                   obstacles=tuple(schema.Obstacle(float(p[0]), float(p[1]), float(r))
                                   for p, r in zip(pts, radii)),
                   meta=dict(meta or {}))
