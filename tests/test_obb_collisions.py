"""Oriented-box collision geometry and impulses.

These tests exercise the collision *body* directly (``gather_contacts`` /
``disc_depth``) and then confirm that the physics engine really uses it, by
comparing against the retired 1 m disc proxy in both directions:

* an obstacle that the old disc would have hit but the box does not touch, and
* a body corner that reaches an obstacle the old disc could not reach.

Head-on distances are unchanged by the switch (``half_length`` 1.0 m + obstacle
radius 1.0 m = the old ``collision_radius`` + radius), so the discriminating
cases are lateral and diagonal.
"""

from __future__ import annotations

import numpy as np
import pytest

import jax.numpy as jnp

from env.maps.jax_adapter import to_arrays
from env.maps.schema import Arena, Goal, MapSpec, Obstacle, Pose
from env.robotaxi import RobotaxiParams
from env.vehicle.collisions import box_vertices, disc_depth, gather_contacts
from env.vehicle.params import VehicleParams
from env.vehicle.state import VehicleState

from helpers import Rollout, act, box_depth, make_env, make_map

PARAMS = VehicleParams()
HALF_L = PARAMS.half_length          # 1.0 m
HALF_W = PARAMS.half_width           # 0.45 m
TOL = 1e-3


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def empty_map(arena: Arena | None = None, width: float = 400.0,
              height: float = 400.0) -> MapSpec:
    return MapSpec(seed=0, difficulty=0, arena=arena or Arena.rectangle(width, height),
                   start=Pose(200.0, 200.0, 0.0), goal=Goal(380.0, 200.0),
                   obstacles=())


def map_with(obstacles, arena: Arena | None = None) -> MapSpec:
    return MapSpec(seed=0, difficulty=0, arena=arena or Arena.rectangle(400.0, 400.0),
                   start=Pose(200.0, 200.0, 0.0), goal=Goal(380.0, 200.0),
                   obstacles=tuple(obstacles))


def big_map(obstacles=(), start=(200.0, 200.0, 0.0)) -> MapSpec:
    """A 400 x 400 arena so a rollout has room before it reaches a wall."""
    return make_map(width=400.0, height=400.0, start=start,
                    goal=(380.0, float(start[1])), obstacles=obstacles)


def contacts_of(state: VehicleState, spec: MapSpec, params=PARAMS) -> dict:
    out = gather_contacts(state, to_arrays(spec), params)
    return {k: np.asarray(v) for k, v in out.items()}


def active_contacts(state: VehicleState, spec: MapSpec) -> list[dict]:
    c = contacts_of(state, spec)
    return [{"normal": c["normals"][i], "point": c["points"][i],
             "depth": float(c["depths"][i])}
            for i in np.nonzero(c["active"])[0]]


def depth_of(heading: float, obstacle_xy, radius: float = 1.0,
             origin=(200.0, 200.0)) -> float:
    state = VehicleState.create(x=origin[0], y=origin[1], heading=heading)
    return float(disc_depth(state, PARAMS, jnp.asarray(obstacle_xy), radius))


# --------------------------------------------------------------------------- #
# Geometry: box vs disc
# --------------------------------------------------------------------------- #
def test_box_vs_disc_at_zero_heading():
    # 0.9 m gap to the front face -> separated, 0.1 m overlap -> contact
    assert depth_of(0.0, (200.0 + HALF_L + 1.0 + 0.9, 200.0)) < 0.0
    d = depth_of(0.0, (200.0 + HALF_L + 0.9, 200.0))
    assert d == pytest.approx(0.1, abs=TOL)

    contact = active_contacts(VehicleState.create(x=200.0, y=200.0, heading=0.0),
                              map_with([Obstacle(201.9, 200.0)]))
    assert len(contact) == 1
    assert contact[0]["normal"] == pytest.approx([-1.0, 0.0], abs=TOL)
    assert contact[0]["point"] == pytest.approx([201.0, 200.0], abs=TOL)
    assert contact[0]["depth"] == pytest.approx(0.1, abs=TOL)


def test_box_vs_disc_at_45_degrees():
    heading = np.deg2rad(45.0)
    u = np.array([np.cos(heading), np.sin(heading)])
    origin = np.array([200.0, 200.0])
    # the front *face* is half_length ahead along the heading for any rotation
    touch = origin + u * (HALF_L + 1.0)
    assert depth_of(heading, tuple(touch)) == pytest.approx(0.0, abs=TOL)
    overlap = origin + u * (HALF_L + 0.7)
    assert depth_of(heading, tuple(overlap)) == pytest.approx(0.3, abs=1e-2)
    # lateral (side) contact is unaffected by the rotation
    side = origin + np.array([-u[1], u[0]]) * (HALF_W + 0.8)
    assert depth_of(heading, tuple(side)) == pytest.approx(0.2, abs=1e-2)


def test_front_corner_contact():
    heading = 0.0
    corner = np.array([200.0 + HALF_L, 200.0 + HALF_W])
    away = np.array([1.0, 1.0]) / np.sqrt(2.0)
    # a disc touching the corner exactly
    assert depth_of(heading, tuple(corner + away * 1.0)) == pytest.approx(0.0, abs=TOL)
    assert depth_of(heading, tuple(corner + away * 0.8)) == pytest.approx(0.2, abs=1e-2)

    contact = active_contacts(VehicleState.create(x=200.0, y=200.0, heading=0.0),
                              map_with([Obstacle(*(corner + away * 0.8))]))
    assert len(contact) == 1
    assert contact[0]["point"] == pytest.approx(corner, abs=1e-2)
    # the normal pushes the car away from the disc, i.e. along -away
    assert contact[0]["normal"] == pytest.approx(-away, abs=1e-2)


def test_rear_corner_contact():
    corner = np.array([200.0 - HALF_L, 200.0 - HALF_W])
    away = np.array([-1.0, -1.0]) / np.sqrt(2.0)
    assert depth_of(0.0, tuple(corner + away * 0.9)) == pytest.approx(0.1, abs=1e-2)
    contact = active_contacts(VehicleState.create(x=200.0, y=200.0, heading=0.0),
                              map_with([Obstacle(*(corner + away * 0.9))]))
    assert len(contact) == 1
    assert contact[0]["point"] == pytest.approx(corner, abs=1e-2)
    assert contact[0]["normal"] == pytest.approx(-away, abs=1e-2)


def test_side_contact_and_no_false_collision():
    side_y = 200.0 + HALF_W
    assert depth_of(0.0, (200.0, side_y + 0.8)) == pytest.approx(0.2, abs=1e-2)
    # 0.2 m clear of the side -> nothing
    assert depth_of(0.0, (200.0, side_y + 1.2)) < 0.0
    contact = active_contacts(VehicleState.create(x=200.0, y=200.0, heading=0.0),
                              map_with([Obstacle(200.0, side_y + 0.8)]))
    assert len(contact) == 1
    assert contact[0]["normal"] == pytest.approx([0.0, -1.0], abs=TOL)
    assert contact[0]["point"] == pytest.approx([200.0, side_y], abs=1e-2)


def test_touching_without_penetration_is_not_a_contact():
    state = VehicleState.create(x=200.0, y=200.0, heading=0.0)
    touching = [Obstacle(200.0 + HALF_L + 1.0, 200.0)]     # exactly flush
    c = contacts_of(state, map_with(touching))
    assert not c["active"].any()
    just_overlapping = [Obstacle(200.0 + HALF_L + 0.999, 200.0)]
    c = contacts_of(state, map_with(just_overlapping))
    assert c["active"].sum() == 1


def test_normal_is_defined_when_the_disc_centre_is_inside_the_box():
    # the classic closest-point degeneracy: the closest point *is* the centre, so
    # a naive `delta / |delta|` would divide by zero
    state = VehicleState.create(x=200.0, y=200.0, heading=0.0)
    for cx, cy in [(200.05, 200.02), (200.0, 200.0), (200.4, 200.3), (199.9, 200.44)]:
        c = contacts_of(state, map_with([Obstacle(cx, cy)]))
        assert c["active"].sum() == 1
        idx = int(np.nonzero(c["active"])[0][0])
        normal = c["normals"][idx]
        depth = float(c["depths"][idx])
        assert np.all(np.isfinite(normal))
        assert np.linalg.norm(normal) == pytest.approx(1.0, abs=1e-6)
        assert np.isfinite(depth) and depth > 0.0
    # minimum translation for a disc just above the centre goes through the top face
    c = contacts_of(state, map_with([Obstacle(200.0, 200.2)]))
    idx = int(np.nonzero(c["active"])[0][0])
    assert c["normals"][idx] == pytest.approx([0.0, -1.0], abs=1e-6)


# --------------------------------------------------------------------------- #
# Geometry: box vs arena walls
# --------------------------------------------------------------------------- #
def test_wall_contact_is_a_two_point_manifold():
    # left wall of a 400 x 400 arena at x = 0; poke 0.2 m into it
    state = VehicleState.create(x=HALF_L - 0.2, y=200.0, heading=0.0)
    c = contacts_of(state, empty_map())
    idx = np.nonzero(c["active"])[0]
    assert len(idx) == 2                               # both corners of the face
    for i in idx:
        assert c["normals"][i] == pytest.approx([1.0, 0.0], abs=1e-6)
        assert c["depths"][i] == pytest.approx(0.2, abs=1e-4)
    ys = sorted(float(c["points"][i][1]) for i in idx)
    assert ys == pytest.approx([200.0 - HALF_W, 200.0 + HALF_W], abs=1e-4)


def test_wall_manifold_does_not_invent_torque_when_flush():
    # perfectly parallel overlap: the two symmetric contacts must cancel out
    state = VehicleState.create(x=HALF_L - 0.05, y=200.0, heading=0.0,
                                v_long=-1.0)
    c = contacts_of(state, empty_map())
    idx = np.nonzero(c["active"])[0]
    assert len(idx) == 2
    r = c["points"][idx] - np.array([state.x, state.y], dtype=float)
    j = c["normals"][idx] * 1.0                        # unit impulses
    torque = np.sum(r[:, 0] * j[:, 1] - r[:, 1] * j[:, 0])
    assert torque == pytest.approx(0.0, abs=1e-6)


def test_corner_of_the_arena_contact():
    # aim the nose into the bottom-left corner of the arena
    heading = np.deg2rad(225.0)
    state = VehicleState.create(x=1.0, y=1.0, heading=heading)
    c = contacts_of(state, empty_map())
    idx = np.nonzero(c["active"])[0]
    assert len(idx) >= 1
    # both walls are involved
    normals = [tuple(np.round(c["normals"][i], 3)) for i in idx]
    assert (1.0, 0.0) in normals and (0.0, 1.0) in normals


def test_non_rectangular_boundary_has_no_phantom_contacts():
    arena = Arena.l_shape(60.0, 60.0, 20.0, 20.0)
    # deep in the lower-left arm: no wall is within reach
    quiet = VehicleState.create(x=20.0, y=20.0, heading=0.0)
    c = contacts_of(quiet, empty_map(arena=arena))
    assert not c["active"].any()
    # ... but the same pose *in the notch* (outside the arena) is pushed back in
    notch = VehicleState.create(x=52.0, y=52.0, heading=0.0)
    c = contacts_of(notch, empty_map(arena=arena))
    assert c["active"].sum() >= 1


def test_polygon_wall_pushes_the_box_back_inside():
    arena = Arena.l_shape(60.0, 60.0, 20.0, 20.0)
    params, state = make_env(make_map(arena=arena, start=(30.0, 39.9, 0.0),
                                      goal=(15.0, 15.0)))
    roll = Rollout(params, state).step(act(0.0, 0.0), n=1)
    assert roll.max_penetration <= 1e-2


# --------------------------------------------------------------------------- #
# The new geometry is what the engine uses (box vs retired disc)
# --------------------------------------------------------------------------- #
def test_disc_proxy_would_have_hit_but_the_box_passes():
    """Lateral discriminator: the box is 0.9 m wide, the old proxy was 2 m wide."""
    obstacle = Obstacle(215.0, 201.9)      # 1.9 m above the centre line
    params, state = make_env(big_map(obstacles=(obstacle,)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=420)
    assert int(roll.info["collision_count"]) == 0
    depths = [box_depth(params, (p[0], p[1], h), (215.0, 201.9))
              for p, h in zip(roll.positions, roll.headings)]
    assert max(depths) < 0.0
    # the car really did drive past the obstacle
    assert max(p[0] for p in roll.positions) > 230.0


def test_body_corner_reaches_an_obstacle_the_disc_could_not():
    """Diagonal discriminator: centre distance 2.05 m > old disc contact 2.0 m."""
    direction = np.array([1.0, 0.45])
    direction = direction / np.linalg.norm(direction)     # towards the front-left corner
    centre = np.array([200.0, 200.0]) + direction * 2.05
    obstacle = Obstacle(float(centre[0]), float(centre[1]))

    # geometry: the corner is 0.95 m from the disc centre -> overlap
    assert depth_of(0.0, (float(centre[0]), float(centre[1]))) > 0.04
    # ... while the retired 1 m disc proxy would have been clear of it
    assert np.linalg.norm(centre - np.array([200.0, 200.0])) > 2.0

    params, state = make_env(big_map(obstacles=(obstacle,)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=240)
    assert int(roll.info["collision_count"]) > 0
    assert roll.max_penetration <= TOL


def test_box_vertices_rotate_with_the_body():
    state = VehicleState.create(x=10.0, y=10.0, heading=np.pi / 2)
    v = np.asarray(box_vertices(state, PARAMS))
    # rotated by 90 deg: length now runs along y
    assert v[:, 1].max() - v[:, 1].min() == pytest.approx(PARAMS.body_length, abs=1e-4)
    assert v[:, 0].max() - v[:, 0].min() == pytest.approx(PARAMS.body_width, abs=1e-4)


# --------------------------------------------------------------------------- #
# Impulses
# --------------------------------------------------------------------------- #
def _kinetic_energy(state) -> float:
    v = state.vehicle
    m = RobotaxiParams().vehicle.mass
    inertia = RobotaxiParams().vehicle.inertia_z
    return 0.5 * m * float(v.v_long ** 2 + v.v_lat ** 2) + \
        0.5 * inertia * float(v.yaw_rate ** 2)


def test_head_on_impact_reduces_longitudinal_speed():
    params, state = make_env(big_map(obstacles=(Obstacle(215.0, 200.0),)),
                             initial_speed=8.0)
    roll = Rollout(params, state).step(act(0.0, 0.0), n=180)
    v = np.asarray([info["v_long"] for info in roll.infos], dtype=float)
    assert v.min() <= 0.5                      # it stopped (or rebounded slightly)
    assert float(roll.info["last_collision_impulse"]) > 0.0
    assert abs(float(roll.state.vehicle.yaw_rate)) < 0.05   # symmetric hit: no spin


@pytest.mark.parametrize("side,sign", [(1.0, 1.0), (-1.0, -1.0)])
def test_non_central_impact_changes_the_yaw_rate(side, sign):
    # obstacle offset to one side -> only one front corner hits
    obstacle = Obstacle(215.0, 200.0 + side * (HALF_W + 0.75))
    params, state = make_env(big_map(obstacles=(obstacle,)), initial_speed=8.0)
    roll = Rollout(params, state).step(act(0.0, 0.0), n=200)
    yaw = np.asarray([info["yaw_rate"] for info in roll.infos], dtype=float)
    peak = yaw[np.argmax(np.abs(yaw))]
    assert abs(peak) > 0.1
    assert np.sign(peak) == pytest.approx(sign)


def test_sliding_contact_is_not_a_head_on_rebound():
    # front-right corner clips the obstacle: the car keeps most of its speed and
    # rotates away instead of bouncing backwards
    obstacle = Obstacle(215.0, 200.0 + (HALF_W + 0.9))
    params, state = make_env(big_map(obstacles=(obstacle,)), initial_speed=12.0)
    roll = Rollout(params, state).step(act(0.0, 0.0), n=120)
    v = np.asarray([info["v_long"] for info in roll.infos], dtype=float)
    assert int(roll.info["collision_count"]) > 0
    assert v.min() > 3.0                        # it slid, it did not stop dead
    assert roll.max_penetration <= TOL


@pytest.mark.parametrize("restitution", [0.0, 0.5, 1.0])
def test_passive_contact_never_adds_energy(restitution):
    from env.robotaxi import RobotaxiParams as RP
    from env.vehicle.collisions import CollisionParams

    base = RP()
    cp = CollisionParams(restitution=restitution, friction=base.collision.friction,
                         iterations=base.collision.iterations,
                         positional_correction=base.collision.positional_correction,
                         slop=base.collision.slop,
                         restitution_threshold=base.collision.restitution_threshold)
    params = RP(vehicle=base.vehicle, collision=cp, reward=base.reward,
                observation=base.observation, dt=base.dt, substeps=base.substeps,
                max_episode_time=base.max_episode_time,
                max_episode_steps=base.max_episode_steps)
    assert params.collision.restitution == restitution

    # no throttle anywhere: the only energy source is the initial motion
    obstacle = Obstacle(215.0, 200.0 + HALF_W * 0.5)
    params, state = make_env(big_map(obstacles=(obstacle,)), params=params,
                             initial_speed=10.0)
    energies = [_kinetic_energy(state)]
    collisions = 0
    from env.robotaxi import RobotaxiEnv
    for _ in range(240):
        _obs, state, _r, _done, info = RobotaxiEnv.step(
            None, state, act(0.0, 0.0), params)
        energies.append(_kinetic_energy(state))
        collisions = int(info["collision_count"])
    assert collisions > 0
    assert max(energies) <= energies[0] * (1.0 + 1e-3), (energies[0], max(energies))


def test_repeated_contacts_do_not_explode():
    obstacle = Obstacle(240.0, 200.0)
    params, state = make_env(big_map(obstacles=(obstacle,)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=900)   # 15 s pushing
    assert bool(roll.state.vehicle.is_finite())
    assert float(roll.state.vehicle.speed) < 15.0
    assert roll.max_penetration <= TOL
    for p, h in zip(roll.positions, roll.headings):
        assert box_depth(params, (p[0], p[1], h), (240.0, 200.0)) <= TOL


def test_collision_while_reversing_is_resolved():
    # reversing into an obstacle placed behind the start pose
    obstacle = Obstacle(180.0, 200.0)
    params, state = make_env(big_map(obstacles=(obstacle,)))
    roll = Rollout(params, state).step(act(-1.0, 0.0), n=400)
    assert int(roll.info["collision_count"]) > 0
    assert roll.max_penetration <= TOL
    for p, h in zip(roll.positions, roll.headings):
        assert box_depth(params, (p[0], p[1], h), (180.0, 200.0)) <= TOL
    assert float(roll.state.vehicle.x) > 180.0 + HALF_L
