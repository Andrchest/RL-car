"""LiDAR: 360 degree ray casting against circles and the arena boundary.

Rays start at the *centre of the vehicle* (the collision proxy centre), which
keeps the sensor consistent with the physics and avoids the original
environment's "rays from the centre but compensate later" confusion.

Ray ``0`` points along the heading; the remaining rays are spread evenly over a
full turn (counter-clockwise).  Distances are clipped to ``max_range``: a ray
that hits nothing returns ``max_range`` (the RL convention for "free").
"""

from __future__ import annotations

import jax.numpy as jnp

from ..maps.jax_adapter import MapArrays


def ray_directions(heading: jnp.ndarray, num_rays: int) -> jnp.ndarray:
    """``(num_rays, 2)`` unit ray directions, first ray along ``heading``."""
    angles = heading + jnp.linspace(0.0, 2.0 * jnp.pi, num_rays, endpoint=False)
    return jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)


def circle_distances(origin: jnp.ndarray, directions: jnp.ndarray,
                     centers: jnp.ndarray, radii: jnp.ndarray,
                     active: jnp.ndarray) -> jnp.ndarray:
    """Nearest hit distance per ray against a set of discs; ``inf`` when missing."""
    m = origin[None, None, :] - centers[None, :, :]        # (R, M, 2)
    b = jnp.sum(m * directions[:, None, :], axis=-1)        # (R, M)
    c = jnp.sum(m * m, axis=-1) - radii[None, :] ** 2       # (R, M)
    disc = b * b - c
    valid = (disc >= 0.0) & active[None, :]
    sqrt_disc = jnp.sqrt(jnp.maximum(disc, 0.0))
    t1 = -b - sqrt_disc
    t2 = -b + sqrt_disc
    t = jnp.where(t1 > 1e-6, t1, jnp.where(t2 > 1e-6, t2, jnp.inf))
    t = jnp.where(valid, t, jnp.inf)
    return jnp.min(t, axis=1)


def boundary_distances(origin: jnp.ndarray, directions: jnp.ndarray,
                       edges: jnp.ndarray, edge_active: jnp.ndarray) -> jnp.ndarray:
    """Nearest hit distance per ray against the active arena edges."""
    a = edges[:, 0]                     # (E, 2)
    b = edges[:, 1]
    e = b - a                           # (E, 2)
    w = a[None, :, :] - origin[None, None, :]   # (1, E, 2)

    d = directions[:, None, :]                  # (R, 1, 2)
    e_b = e[None, :, :]                         # (1, E, 2)
    w_b = w                                     # (1, E, 2)

    denom = d[..., 0] * e_b[..., 1] - d[..., 1] * e_b[..., 0]      # (R, E)
    t_num = w_b[..., 0] * e_b[..., 1] - w_b[..., 1] * e_b[..., 0]  # (1, E)
    u_num = w_b[..., 0] * d[..., 1] - w_b[..., 1] * d[..., 0]      # (R, E)

    safe = jnp.where(jnp.abs(denom) > 1e-9, denom, 1e-9)
    t = t_num / safe
    u = u_num / safe
    hit = (jnp.abs(denom) > 1e-9) & (u >= -1e-6) & (u <= 1.0 + 1e-6) & \
        (t > 1e-6) & edge_active[None, :]
    t = jnp.where(hit, t, jnp.inf)
    return jnp.min(t, axis=1)


def cast(origin: jnp.ndarray, heading: jnp.ndarray, map_arrays: MapArrays,
         num_rays: int, max_range: float) -> dict:
    """Cast all LiDAR rays and return raw/normalised distances."""
    directions = ray_directions(heading, num_rays)
    d_circles = circle_distances(origin, directions, map_arrays.obstacle_positions,
                                 map_arrays.obstacle_radius,
                                 map_arrays.obstacle_active)
    d_boundary = boundary_distances(origin, directions, map_arrays.arena_edges,
                                    map_arrays.arena_edge_active)
    raw = jnp.minimum(jnp.minimum(d_circles, d_boundary), max_range)
    return {
        "directions": directions,
        "distance": raw,
        "normalised": jnp.clip(raw / max_range, 0.0, 1.0),
    }
