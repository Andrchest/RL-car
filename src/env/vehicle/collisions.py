"""Impulse-based collisions between the vehicle *box* and circles / arena walls.

Collision body
--------------
The car collides as an **oriented bounding box** (OBB): the rectangle
``body_length x body_width`` from :class:`~env.vehicle.params.VehicleParams`,
centred on the centre of mass and rotated with ``heading``.  Four wheels still
drive the motion; the wheels have no individual collision shapes (documented
simplification), the body box is the physical contact geometry.

Contacts
--------
* **box vs disc** (obstacles, radius ``r``): the disc centre is transformed into
  the body frame, clamped onto the box (``closest point``), and the separation
  vector is the difference.  When the disc centre lies *inside* the box the
  closest point equals the centre and the separation collapses to zero; the
  normal is then taken from the axis of minimum face distance (minimum
  translation), so it stays well defined.
* **box vs arena wall** (polygon edges): the inward normal of every edge gives
  the signed distance ``h`` of the centre of mass from the wall plane and the
  box extent ``e`` along that normal, so the penetration is ``e - h``.  Both
  corners of the penetrating face are emitted, which makes a flush side contact
  a two-point manifold; a corner-first impact only activates one of them.

Every contact carries a world **point**, an outward **normal**, and a **depth**.
The response is a Jacobi impulse sweep over all contacts of the substep:

    r      = point - centre_of_mass
    v_c    = v + omega x r
    k_n    = 1/m + (r x n)^2 / I_z
    j_n    = -(1 + e_eff) * min(v_c . n, 0) / k_n        (only closing contacts)
    j_t    = -|v_t| / k_t,  clamped to  |j_t| <= mu_c * j_n
    v     += (j_n n + j_t t) / m
    omega += (r x (j_n n + j_t t)) / I_z

``e_eff`` is the restitution for a real impact and ``0`` for contacts that are
merely resting (``v_c . n > -restitution_threshold``), which avoids the classic
standing-contact jitter.  Because the impulse is applied at the true contact
point, a non-central hit produces yaw torque through the lever arm ``r`` — no
torque is injected "because it was a side hit".

Multiple contacts use a Jacobi sweep (all impulses from the same velocity, scaled
by ``1/n_contacts``) followed by positional correction passes; penetration is
then removed exactly, so "nothing passes through anything" holds at the end of
every substep.

Tunnelling: at 60 Hz with 4 substeps the car moves at most
``15 m/s * 1/240 s = 0.0625 m`` per substep, which is 16x smaller than the
1.0 m half length of the box, so a fixed number of substeps is sufficient; a
swept test is therefore not needed inside the supported speed range (documented
in ``docs/PHYSICS.md``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import equinox as eqx
import jax
import jax.numpy as jnp

from ..maps.jax_adapter import MapArrays
from .params import VehicleParams
from .state import VehicleState, body_to_world, world_to_body


@dataclass(frozen=True)
class CollisionParams:
    """Tunable contact behaviour."""

    restitution: float = 0.2
    friction: float = 0.5
    iterations: int = 3
    positional_correction: float = 0.85
    slop: float = 1e-4
    #: Approach speed below which the contact is treated as resting (e = 0).
    restitution_threshold: float = 0.5


@dataclass(frozen=True)
class Box:
    """Oriented bounding box of the body, in world coordinates."""

    center: jnp.ndarray     # (2,)
    axis_long: jnp.ndarray  # (2,) unit vector along the heading
    axis_lat: jnp.ndarray   # (2,) unit vector to the left
    half_length: float
    half_width: float

    @staticmethod
    def from_state(state: VehicleState, params: VehicleParams) -> "Box":
        c, s = jnp.cos(state.heading), jnp.sin(state.heading)
        return Box(center=state.position,
                   axis_long=jnp.stack([c, s]),
                   axis_lat=jnp.stack([-s, c]),
                   half_length=params.half_length,
                   half_width=params.half_width)

    def to_world(self, local: jnp.ndarray) -> jnp.ndarray:
        """Body-frame point (``..., 2``) -> world coordinates."""
        return self.center + local[..., 0:1] * self.axis_long + \
            local[..., 1:2] * self.axis_lat


def _sign_nonzero(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.where(x >= 0.0, 1.0, -1.0)


# --------------------------------------------------------------------------- #
# box vs disc
# --------------------------------------------------------------------------- #
def _disc_contacts(box: Box, centers: jnp.ndarray, radii: jnp.ndarray,
                   active: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray,
                                                 jnp.ndarray, jnp.ndarray]:
    """Closest-feature contacts of the box with every disc.

    Returns ``(normal, point, depth, active)`` in world coordinates, where the
    normal points *away from the disc* (the direction the car must move).
    """
    d = centers - box.center[None, :]                       # (M, 2) world
    du = d @ box.axis_long                                  # body coords
    dv = d @ box.axis_lat

    hl, hw = box.half_length, box.half_width
    qu = jnp.clip(du, -hl, hl)
    qv = jnp.clip(dv, -hw, hw)
    off_u = du - qu
    off_v = dv - qv
    dist = jnp.hypot(off_u, off_v)

    # --- disc centre outside the box: separation along the closest feature --- #
    safe_dist = jnp.maximum(dist, 1e-6)
    normal_out = -jnp.stack([off_u, off_v], axis=1) / safe_dist[:, None]
    point_out = jnp.stack([qu, qv], axis=1)
    depth_out = radii - dist

    # --- disc centre inside the box: minimum translation through a face ----- #
    face_u = hl - jnp.abs(du)                               # >= 0 inside the box
    face_v = hw - jnp.abs(dv)
    use_u = face_u <= face_v
    sign_u = _sign_nonzero(du)
    sign_v = _sign_nonzero(dv)
    normal_in = -jnp.stack([jnp.where(use_u, sign_u, 0.0),
                            jnp.where(use_u, 0.0, sign_v)], axis=1)
    point_in = jnp.stack([jnp.where(use_u, sign_u * hl, du),
                          jnp.where(use_u, dv, sign_v * hw)], axis=1)
    depth_in = jnp.where(use_u, face_u, face_v) + radii
    # A disc whose centre is exactly on the boundary is handled by `dist > 0`.
    inside = dist <= 1e-6

    normal_body = jnp.where(inside[:, None], normal_in, normal_out)
    point_body = jnp.where(inside[:, None], point_in, point_out)
    depth = jnp.where(inside, depth_in, depth_out)

    point = box.to_world(point_body)
    normal = normal_body[..., 0:1] * box.axis_long + \
        normal_body[..., 1:2] * box.axis_lat
    return normal, point, depth, active & (depth > 0.0)


# --------------------------------------------------------------------------- #
# box vs arena walls
# --------------------------------------------------------------------------- #
def _wall_contacts(box: Box, edges: jnp.ndarray, edge_active: jnp.ndarray
                   ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Contacts of the box with the polygon walls, two per edge.

    The arena ring is counter-clockwise, so the interior is always on the *left*
    of a directed edge and ``inward = (-ey, ex) / |e|``.

    The plane test alone is not enough for non-convex arenas (a box in one arm of
    an L can be "behind" the infinite line of an unrelated wall), so a corner is
    only reported when it projects inside the *segment*.
    """
    a = edges[:, 0]                                         # (E, 2)
    b = edges[:, 1]
    e = b - a
    length = jnp.linalg.norm(e, axis=1)
    valid = edge_active & (length > 1e-6)
    safe_len = jnp.maximum(length, 1e-6)
    inward = jnp.stack([-e[:, 1], e[:, 0]], axis=1) / safe_len[:, None]
    tangent = e / safe_len[:, None]

    hl, hw = box.half_length, box.half_width
    dot_u = inward @ box.axis_long                          # (E,)
    dot_v = inward @ box.axis_lat

    # Both corners of the face whose outward normal is the most anti-parallel to
    # the inward normal (i.e. the face that is digging into the wall).
    use_u = jnp.abs(dot_u) >= jnp.abs(dot_v)
    su = _sign_nonzero(dot_u)[:, None]
    sv = _sign_nonzero(dot_v)[:, None]
    face_center_u = box.center[None, :] - su * hl * box.axis_long[None, :]
    face_center_v = box.center[None, :] - sv * hw * box.axis_lat[None, :]
    face_center = jnp.where(use_u[:, None], face_center_u, face_center_v)
    half_span = jnp.where(use_u, hw, hl)                    # (E,)
    span_axis = jnp.where(use_u[:, None], box.axis_lat[None, :],
                          box.axis_long[None, :])
    corner0 = face_center + span_axis * half_span[:, None]
    corner1 = face_center - span_axis * half_span[:, None]

    normal = jnp.broadcast_to(inward, (2,) + inward.shape)
    points = jnp.stack([corner0, corner1], axis=0)           # (2, E, 2)

    signed = jnp.sum((points - a[None, :, :]) * inward[None, :, :], axis=2)
    along = jnp.sum((points - a[None, :, :]) * tangent[None, :, :], axis=2)
    depth = -signed                                         # (2, E)
    inside_segment = (along >= 0.0) & (along <= length[None, :])
    active = valid[None, :] & inside_segment & (depth > 0.0)

    n = points.shape[0] * points.shape[1]
    return (normal.reshape(n, 2), points.reshape(n, 2), depth.reshape(n),
            active.reshape(n))


# --------------------------------------------------------------------------- #
# gather / solve
# --------------------------------------------------------------------------- #
def gather_contacts(state: VehicleState, map_arrays: MapArrays,
                    params: VehicleParams) -> dict:
    """All box contacts of the current pose, in one vectorised pass."""
    box = Box.from_state(state, params)
    n_obs, p_obs, d_obs, a_obs = _disc_contacts(
        box, map_arrays.obstacle_positions, map_arrays.obstacle_radius,
        map_arrays.obstacle_active)
    n_wall, p_wall, d_wall, a_wall = _wall_contacts(
        box, map_arrays.arena_edges, map_arrays.arena_edge_active)
    return {
        "normals": jnp.concatenate([n_obs, n_wall], axis=0),
        "points": jnp.concatenate([p_obs, p_wall], axis=0),
        "depths": jnp.concatenate([d_obs, d_wall], axis=0),
        "active": jnp.concatenate([a_obs, a_wall], axis=0),
        "position": box.center,
    }


def _contact_point_velocities(state: VehicleState, contacts: dict
                              ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Velocity of each contact point (world) and the lever arm ``r``."""
    r = contacts["points"] - state.position[None, :]
    w = state.yaw_rate
    v_world = state.velocity_world
    v_c = v_world[None, :] + jnp.stack([-w * r[:, 1], w * r[:, 0]], axis=1)
    return v_c, r


def _apply_impulses(state: VehicleState, contacts: dict,
                    params: VehicleParams, cp: CollisionParams,
                    restitution: float | None = None
                    ) -> Tuple[VehicleState, jnp.ndarray]:
    """Jacobi sweep returning the state and each contact impulse magnitude."""
    normals = contacts["normals"]
    active = contacts["active"]
    n_active = jnp.maximum(jnp.sum(active.astype(jnp.int32)), 1)
    scale = 1.0 / n_active.astype(jnp.float32)
    e = cp.restitution if restitution is None else restitution

    v_c, r = _contact_point_velocities(state, contacts)
    v_n = jnp.sum(v_c * normals, axis=1)
    # Resting contacts (approach slower than the threshold) get e = 0: without
    # this a box lying on a wall buzzes instead of settling.
    e_eff = jnp.where(v_n < -cp.restitution_threshold, e, 0.0)

    rxn = r[:, 0] * normals[:, 1] - r[:, 1] * normals[:, 0]
    k_n = 1.0 / params.mass + rxn ** 2 / params.inertia_z
    j_n = -(1.0 + e_eff) * jnp.minimum(v_n, 0.0) / k_n
    j_n = jnp.where(active, j_n, 0.0) * scale

    def apply(current, impulses):
        dv = jnp.sum(impulses, axis=0) / params.mass
        dw = jnp.sum(r[:, 0] * impulses[:, 1] - r[:, 1] * impulses[:, 0]) / params.inertia_z
        body = world_to_body(current.velocity_world + dv, current.heading)
        return eqx.tree_at(lambda s: (s.v_long, s.v_lat, s.yaw_rate), current,
                           (body[0], body[1], current.yaw_rate + dw))

    # The off-diagonal effective mass couples normal and tangential motion.
    # Resolve normal first, then compute friction from the resulting velocity.
    # Each Jacobi sweep is an average of passive per-contact updates; scaling
    # the unconstrained tangent impulse likewise preserves that property.
    state = apply(state, j_n[:, None] * normals)
    v_c, _ = _contact_point_velocities(state, contacts)
    v_t = v_c - jnp.sum(v_c * normals, axis=1)[:, None] * normals
    vt_mag = jnp.linalg.norm(v_t, axis=1)
    t_hat = v_t / jnp.maximum(vt_mag, 1e-6)[:, None]
    rxt = r[:, 0] * t_hat[:, 1] - r[:, 1] * t_hat[:, 0]
    k_t = 1.0 / params.mass + rxt ** 2 / params.inertia_z
    j_t = -vt_mag / k_t * scale
    j_t = jnp.clip(j_t, -cp.friction * j_n, cp.friction * j_n)
    j_t = jnp.where(active & (vt_mag > 1e-6), j_t, 0.0)
    return apply(state, j_t[:, None] * t_hat), jnp.hypot(j_n, j_t)


def _apply_position_correction(state: VehicleState, contacts: dict,
                               beta: float) -> VehicleState:
    """Jacobi depenetration: each contact contributes ``1/n`` of its depth."""
    active = contacts["active"].astype(jnp.float32)
    n_active = jnp.maximum(jnp.sum(active), 1.0)
    depth = jnp.maximum(contacts["depths"], 0.0)
    push = jnp.sum(contacts["normals"] * (depth * active)[:, None], axis=0) / n_active
    return eqx.tree_at(lambda s: (s.x, s.y), state,
                       (state.x + push[0] * beta, state.y + push[1] * beta))


def resolve(state: VehicleState, map_arrays: MapArrays, params: VehicleParams,
            cp: CollisionParams) -> Tuple[VehicleState, dict]:
    """Resolve every contact that exists *after* the current state was reached.

    The diagnostics report the contacts that were **detected** (before the
    impulses), because that is what happened during the substep and what the
    debug overlay has to show.  A resting contact is fully separated by the
    positional correction, so the same pose re-queried afterwards legitimately
    reports nothing -- and a car pressed against a wall would otherwise look
    contact-free.  ``penetration`` is still measured on the *residual* state.
    """
    max_impulse = jnp.asarray(0.0, dtype=jnp.float32)
    max_depth = jnp.asarray(0.0, dtype=jnp.float32)
    contact_count = jnp.asarray(0, dtype=jnp.int32)
    detected = gather_contacts(state, map_arrays, params)

    for _ in range(cp.iterations):
        contacts = gather_contacts(state, map_arrays, params)
        count = jnp.sum(contacts["active"].astype(jnp.int32))
        max_depth = jnp.maximum(max_depth, jnp.max(jnp.where(contacts["active"], contacts["depths"], 0.0)))
        state, j_n = _apply_impulses(state, contacts, params, cp)
        impulse = jnp.max(j_n)
        choose = (impulse > max_impulse) | ((contact_count == 0) & (count > 0))
        detected = jax.tree_util.tree_map(lambda old, new: jnp.where(choose, new, old), detected, contacts)
        contact_count = jnp.maximum(contact_count, count)
        max_impulse = jnp.maximum(max_impulse, impulse)
        state = _apply_position_correction(state, contacts,
                                          cp.positional_correction)

    # Final passes: exact depenetration + remove any inward velocity left over.
    for _ in range(2):
        contacts = gather_contacts(state, map_arrays, params)
        state = _apply_position_correction(state, contacts, 1.0)
    contacts = gather_contacts(state, map_arrays, params)
    state, j_n = _apply_impulses(state, contacts, params, cp, restitution=0.0)
    max_impulse = jnp.maximum(max_impulse, jnp.max(j_n))

    residual = gather_contacts(state, map_arrays, params)
    penetration = jnp.max(jnp.where(residual["active"], residual["depths"], 0.0))

    diag = {
        "contact_normals": detected["normals"],
        "contact_points": detected["points"],
        "contact_depths": jnp.where(detected["active"], detected["depths"], 0.0),
        "contact_active": detected["active"],
        "residual_contact_count": jnp.sum(residual["active"].astype(jnp.int32)),
        "contact_count": contact_count,
        "impulse": max_impulse,
        "penetration": penetration,
        "max_penetration": max_depth,
    }
    return state, diag


# --------------------------------------------------------------------------- #
# Geometry helpers (used by tests, the renderer overlay and the browser)
# --------------------------------------------------------------------------- #
def box_vertices(state: VehicleState, params: VehicleParams) -> jnp.ndarray:
    """``(4, 2)`` world coordinates of the collision box corners (CCW)."""
    box = Box.from_state(state, params)
    local = jnp.array([[box.half_length, box.half_width],
                       [-box.half_length, box.half_width],
                       [-box.half_length, -box.half_width],
                       [box.half_length, -box.half_width]], dtype=jnp.float32)
    return box.to_world(local)


def disc_depth(state: VehicleState, params: VehicleParams, center: jnp.ndarray,
               radius: float) -> jnp.ndarray:
    """Penetration of one disc into the box (``<= 0`` means separated)."""
    box = Box.from_state(state, params)
    c = jnp.asarray(center, dtype=jnp.float32).reshape(1, 2)
    _n, _p, depth, _a = _disc_contacts(
        box, c, jnp.asarray([radius], dtype=jnp.float32),
        jnp.asarray([True]))
    return depth[0]


def body_to_world_vector(vec: jnp.ndarray, heading: jnp.ndarray) -> jnp.ndarray:
    """Rotate a body-frame vector into the world frame (public helper)."""
    return body_to_world(vec, heading)
