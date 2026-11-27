"""Collision tests (spec section 14).

The car collides as an oriented box of ``2.0 x 0.9 m`` (see
``docs/PHYSICS.md``), obstacles are discs of radius 1.0.  For a *head-on*
approach along the heading the box reaches the obstacle when the centre
distance is ``half_length + obstacle_radius = 2.0``, so ``CONTACT_DISTANCE`` below
is still 2.0 -- but that is now a property of the box, not of a 1 m disc.
Assertions about the distance between the car centre and an obstacle are only
valid head-on; lateral contact is checked with :func:`helpers.box_depth`, since
the box side is 0.45 m from the centre and can legitimately come closer than
2.0 m to a disc centre.
"""

import numpy as np
import pytest

from env.maps.schema import Arena, Obstacle
from env.robotaxi import RobotaxiParams
from env.vehicle.collisions import CollisionParams

from helpers import Rollout, act, box_depth, make_env, make_map

CONTACT_DISTANCE = 2.0
TOL = 1e-3


def _params(restitution: float | None = None, friction: float | None = None):
    base = RobotaxiParams()
    if restitution is None and friction is None:
        return base
    cp = CollisionParams(
        restitution=base.collision.restitution if restitution is None else restitution,
        friction=base.collision.friction if friction is None else friction,
        iterations=base.collision.iterations,
        positional_correction=base.collision.positional_correction,
        slop=base.collision.slop,
    )
    return RobotaxiParams(vehicle=base.vehicle, collision=cp, reward=base.reward,
                          observation=base.observation, dt=base.dt,
                          substeps=base.substeps,
                          max_episode_time=base.max_episode_time,
                          max_episode_steps=base.max_episode_steps)


# --------------------------------------------------------------------------- #
# 14.1 head-on
# --------------------------------------------------------------------------- #
def test_head_on_collision_does_not_pass_through():
    obstacle = Obstacle(60.0, 20.0)
    params, state = make_env(make_map(obstacles=(obstacle,)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=600)

    xs = np.asarray([p[0] for p in roll.positions])
    distances = np.asarray([np.hypot(p[0] - 60.0, p[1] - 20.0) for p in roll.positions])
    assert distances.min() >= CONTACT_DISTANCE - TOL
    assert xs.max() <= 60.0 - CONTACT_DISTANCE + TOL
    assert roll.max_penetration <= TOL
    # the impact removes speed: the car is much slower than its free-run speed
    assert float(roll.state.vehicle.speed) < 6.0


def test_head_on_collision_stops_or_rebounds():
    obstacle = Obstacle(40.0, 20.0)
    params, state = make_env(make_map(obstacles=(obstacle,)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=400)
    v = float(roll.state.vehicle.v_long)
    assert v < 2.0                       # stopped or slightly rebounding
    assert bool(roll.state.vehicle.is_finite())


def test_restitution_changes_the_rebound():
    obstacle = Obstacle(40.0, 20.0)
    results = {}
    for name, rest in (("bouncy", 0.9), ("dead", 0.0)):
        params, state = make_env(make_map(obstacles=(obstacle,)),
                                 params=_params(restitution=rest))
        roll = Rollout(params, state).step(act(1.0, 0.0), n=400)
        # most negative longitudinal speed = strongest rebound away from the wall
        results[name] = min(float(info["v_long"]) for info in roll.infos)
    assert results["bouncy"] < results["dead"] - 0.5, results


# --------------------------------------------------------------------------- #
# 14.2 glancing
# --------------------------------------------------------------------------- #
def test_glancing_collision_changes_the_yaw_rate():
    # The obstacle overlaps the lane by 0.4 m.  With a 1 m disc the car could not
    # have come closer than 2.0 m to its centre; the box side is 0.45 m from the
    # centre of mass, so the *geometric* assertion has to be about the box.
    obstacle = Obstacle(60.0, 21.4)
    params, state = make_env(make_map(obstacles=(obstacle,)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=400)
    yaw_rates = np.asarray(roll.yaw_rates)
    depths = [box_depth(params, (p[0], p[1], h), (60.0, 21.4))
              for p, h in zip(roll.positions, roll.headings)]
    assert max(depths) <= TOL                    # the box never penetrated
    assert int(roll.info["collision_count"]) > 0  # ...but it did touch (glancing)
    assert np.abs(yaw_rates).max() > 0.1         # the car was deflected
    assert roll.max_penetration <= TOL


# --------------------------------------------------------------------------- #
# 14.3 boundary
# --------------------------------------------------------------------------- #
def test_straight_wall_is_impenetrable():
    params, state = make_env(make_map(40.0, 40.0, goal=(30.0, 20.0)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=400)
    xs = np.asarray([p[0] for p in roll.positions])
    assert xs.max() <= 40.0 - 1.0 + TOL
    assert roll.max_penetration <= TOL


def test_corner_is_impenetrable():
    # aim at the top-right corner of a small arena
    angle = np.deg2rad(45.0)
    params, state = make_env(make_map(50.0, 50.0, start=(20.0, 20.0, angle),
                                      goal=(25.0, 25.0)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=400)
    positions = np.asarray(roll.positions)
    assert np.all(positions[:, 0] <= 50.0 - 1.0 + TOL)
    assert np.all(positions[:, 1] <= 50.0 - 1.0 + TOL)
    assert roll.max_penetration <= TOL


def test_polygon_arena_boundary_is_impenetrable():
    arena = Arena.l_shape(60.0, 60.0, 20.0, 20.0)
    params, state = make_env(make_map(arena=arena, start=(30.0, 30.0, 0.0),
                                      goal=(50.0, 50.0)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=400)
    assert roll.max_penetration <= TOL
    from env.maps.geometry import distance_to_boundary
    for x, y in roll.positions:
        assert distance_to_boundary((x, y), arena.points) >= 1.0 - TOL


# --------------------------------------------------------------------------- #
# 14.4 multiple contacts
# --------------------------------------------------------------------------- #
def test_two_simultaneous_contacts_stay_finite_and_outside():
    obstacles = (Obstacle(60.0, 18.9), Obstacle(60.0, 21.1))
    params, state = make_env(make_map(obstacles=obstacles))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=500)
    assert bool(roll.state.vehicle.is_finite())
    for p in roll.positions:
        for o in obstacles:
            assert np.hypot(p[0] - o.x, p[1] - o.y) >= CONTACT_DISTANCE - TOL
    assert roll.max_penetration <= TOL


def test_solver_recovers_from_an_initially_penetrating_state():
    # The start pose is placed *inside* two overlapping obstacles (an illegal map,
    # used on purpose): the solver must push the car out, not explode.
    obstacles = (Obstacle(50.0, 19.4), Obstacle(50.0, 20.6))
    params, state = make_env(make_map(start=(50.0, 20.9, 0.0), obstacles=obstacles))
    roll = Rollout(params, state).step(act(0.0, 0.0), n=120)
    assert bool(roll.state.vehicle.is_finite())
    for o in obstacles:
        assert box_depth(params, roll.state.vehicle, (o.x, o.y)) <= 1e-2
    assert roll.max_penetration <= 1e-2


# --------------------------------------------------------------------------- #
# 14.5 high speed
# --------------------------------------------------------------------------- #
def test_no_tunnelling_at_max_speed():
    obstacle = Obstacle(80.0, 20.0)
    params, state = make_env(make_map(300.0, 60.0, goal=(200.0, 20.0),
                                      obstacles=(obstacle,)),
                             initial_speed=params_max_speed())
    roll = Rollout(params, state).step(act(1.0, 0.0), n=300)
    xs = np.asarray([p[0] for p in roll.positions])
    assert xs.max() <= 80.0 - CONTACT_DISTANCE + TOL
    assert roll.max_penetration <= TOL


def params_max_speed() -> float:
    return RobotaxiParams().vehicle.max_speed


# --------------------------------------------------------------------------- #
# 14.6 contact tolerance / episode semantics
# --------------------------------------------------------------------------- #
def test_collisions_do_not_end_the_episode():
    obstacle = Obstacle(45.0, 20.0)
    params, state = make_env(make_map(obstacles=(obstacle,)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=400)
    assert roll.done is False
    assert int(roll.info["collision_count"]) > 0
    assert float(roll.info["last_collision_impulse"]) > 0.0


def test_collision_count_is_monotonic_and_finite():
    obstacle = Obstacle(45.0, 20.0)
    params, state = make_env(make_map(obstacles=(obstacle,)))
    roll = Rollout(params, state).step(act(1.0, 0.0), n=300)
    counts = [int(info["collision_count"]) for info in roll.infos]
    assert all(b >= a for a, b in zip(counts, counts[1:]))
    assert np.isfinite(np.asarray([float(info["last_collision_impulse"])
                                   for info in roll.infos])).all()
