"""Map schema, serialization, validation and reachability tests."""

import json

import numpy as np
import pytest

from env.maps import geometry, serialization, validation
from env.maps.schema import (Arena, Goal, MapSchemaError, MapSpec, Obstacle, Pose,
                             map_from_dict, map_to_dict)


# --------------------------------------------------------------------------- #
# Schema + serialization
# --------------------------------------------------------------------------- #
def _simple_map(**kw):
    base = dict(seed=7, difficulty=2, arena=Arena.rectangle(20.0, 20.0),
                start=Pose(3.0, 10.0, 0.0), goal=Goal(17.0, 10.0),
                obstacles=(Obstacle(10.0, 6.0), Obstacle(10.0, 14.0)))
    base.update(kw)
    return MapSpec(**base)


def test_dict_roundtrip_preserves_geometry():
    spec = _simple_map()
    back = map_from_dict(map_to_dict(spec))
    assert back == spec
    assert np.allclose(back.obstacle_points, spec.obstacle_points)


def test_file_roundtrip(tmp_path):
    spec = _simple_map()
    path = serialization.save_map(spec, tmp_path / "nested" / "map.json")
    assert path.exists()
    assert serialization.load_map(path) == spec
    text = path.read_text()
    assert text.endswith("\n")


def test_dumps_is_deterministic():
    spec = _simple_map()
    assert serialization.dumps(spec) == serialization.dumps(serialization.loads(
        serialization.dumps(spec)))


def test_polygon_arena_roundtrip():
    arena = Arena.l_shape(32.0, 24.0, 10.0, 8.0)
    spec = _simple_map(arena=arena, difficulty=4)
    back = map_from_dict(json.loads(serialization.dumps(spec)))
    assert back.arena.kind == "l_shape"
    assert np.allclose(back.arena.points, arena.points)
    assert back.arena.vertices == arena.vertices


@pytest.mark.parametrize("payload", [
    {},
    {"version": 2},
    {"version": 1, "arena": {"type": "rectangle", "width": 0, "height": 10},
     "start": {"x": 1, "y": 1}, "goal": {"x": 2, "y": 2}, "obstacles": []},
    {"version": 1, "arena": {"type": "rectangle", "width": 10, "height": 10},
     "start": {"x": 1, "y": 1}, "goal": {"x": 2, "y": 2}, "obstacles": [],
     "unknown": 1},
    {"version": 1, "arena": {"type": "hexagon", "width": 10, "height": 10},
     "start": {"x": 1, "y": 1}, "goal": {"x": 2, "y": 2}, "obstacles": []},
    {"version": 1, "arena": {"type": "polygon", "width": 10, "height": 10,
                             "vertices": [[0, 0], [1, 1], [1, 0], [0, 1]]},
     "start": {"x": 5, "y": 1}, "goal": {"x": 5, "y": 2}, "obstacles": []},
    {"version": 1, "arena": {"type": "rectangle", "width": 10, "height": 10},
     "start": {"x": True, "y": 1}, "goal": {"x": 2, "y": 2}, "obstacles": []},
    {"version": 1, "difficulty": 5,
     "arena": {"type": "rectangle", "width": 10, "height": 10},
     "start": {"x": 1, "y": 1}, "goal": {"x": 2, "y": 2}, "obstacles": []},
    {"version": 1, "arena": {"type": "rectangle", "width": 10, "height": 10},
     "start": {"x": 1, "y": 1}, "goal": {"x": 2, "y": 2},
     "obstacles": [{"x": 5, "y": 5, "radius": 0}]},
])
def test_invalid_payloads_are_rejected(payload):
    with pytest.raises(MapSchemaError):
        map_from_dict(payload)


def test_nan_and_infinity_are_rejected():
    text = ('{"version": 1, "arena": {"type": "rectangle", "width": NaN, '
            '"height": 10}, "start": {"x": 1, "y": 1}, "goal": {"x": 2, "y": 2}, '
            '"obstacles": []}')
    with pytest.raises(MapSchemaError):
        serialization.loads(text)


def test_too_many_obstacles_is_rejected():
    payload = map_to_dict(_simple_map())
    payload["obstacles"] = [{"x": float(i), "y": 1.0, "radius": 1.0} for i in range(65)]
    with pytest.raises(MapSchemaError):
        map_from_dict(payload)


# --------------------------------------------------------------------------- #
# Geometric validation
# --------------------------------------------------------------------------- #
def test_valid_map_passes():
    report = validation.validate_map(_simple_map())
    assert report.ok, report.errors
    assert report.metrics["obstacle_count"] == 2
    assert report.metrics["path_length"] is not None


def test_overlapping_obstacles_rejected():
    spec = _simple_map(obstacles=(Obstacle(10.0, 10.0), Obstacle(10.5, 10.0)))
    report = validation.validate_map(spec)
    assert not report.ok
    assert any("overlap" in e for e in report.errors)


def test_obstacle_outside_arena_rejected():
    spec = _simple_map(obstacles=(Obstacle(0.5, 10.0),))
    report = validation.validate_map(spec)
    assert not report.ok
    assert any("arena" in e for e in report.errors)


def test_start_overlapping_obstacle_rejected():
    spec = _simple_map(obstacles=(Obstacle(4.0, 10.0),))
    report = validation.validate_map(spec)
    assert not report.ok
    assert any(e.startswith("start") for e in report.errors)


def test_goal_inside_obstacle_rejected():
    spec = _simple_map(obstacles=(Obstacle(17.0, 10.0),))
    report = validation.validate_map(spec)
    assert not report.ok
    assert any(e.startswith("goal") for e in report.errors)


def test_non_standard_radius_rejected():
    spec = _simple_map(obstacles=(Obstacle(10.0, 6.0, radius=0.5),))
    report = validation.validate_map(spec)
    assert not report.ok
    assert any("radius" in e for e in report.errors)


def test_start_too_close_to_boundary_rejected():
    spec = _simple_map(start=Pose(0.5, 10.0, 0.0))
    report = validation.validate_map(spec)
    assert not report.ok


# --------------------------------------------------------------------------- #
# Reachability
# --------------------------------------------------------------------------- #
def _wall_map(remove=()):
    """Vertical wall of touching discs at x = 10 across a 20x20 arena."""
    ys = [1.0 + 2.0 * i for i in range(10)]
    obstacles = tuple(Obstacle(10.0, y) for i, y in enumerate(ys) if i not in remove)
    return MapSpec(arena=Arena.rectangle(20.0, 20.0), start=Pose(3.0, 10.0, 0.0),
                   goal=Goal(17.0, 10.0), obstacles=obstacles)


def test_walled_off_goal_is_unreachable():
    spec = _wall_map()
    report = validation.validate_map(spec)
    # Every geometric invariant holds, but the goal cannot be reached, which is
    # reported as a validation error (this is what keeps the generator honest).
    assert not report.ok
    assert any("not reachable" in e for e in report.errors)
    assert report.metrics["path_length"] is None
    assert validation.plan_path(spec) is None


def test_gap_in_wall_makes_goal_reachable():
    spec = _wall_map(remove=(5, 6))          # remove 4 m of the wall
    report = validation.validate_map(spec)
    assert report.ok, report.errors
    assert report.metrics["path_length"] is not None
    assert report.metrics["detour_factor"] > 1.0
    path = validation.plan_path(spec)
    assert path is not None and path.shape[1] == 2


def test_clearance_makes_narrow_gap_impassable():
    # Removing one disc leaves a 2.0 m gap == exactly the vehicle diameter, so a
    # positive clearance must reject it while a 4.0 m gap stays passable.
    assert validation.plan_path(_wall_map(remove=(5,)), clearance=0.6) is None
    assert validation.plan_path(_wall_map(remove=(5, 6)), clearance=0.6) is not None


def test_occupancy_grid_marks_obstacle_centres_blocked():
    spec = _simple_map()
    grid = validation.build_occupancy_grid(spec, clearance=0.0, resolution=0.5)
    for obstacle in spec.obstacles:
        iy, ix = grid.world_to_cell((obstacle.x, obstacle.y))
        assert not grid.free[iy, ix]
    iy, ix = grid.world_to_cell((10.0, 10.0))   # midway between both obstacles
    assert grid.free[iy, ix]


def test_straight_line_blocked_detection():
    blocked = _simple_map(obstacles=(Obstacle(10.0, 10.0),))
    clear = _simple_map(obstacles=(Obstacle(10.0, 4.0),))
    assert validation.straight_line_blocked(blocked)
    assert not validation.straight_line_blocked(clear)
