"""Procedural map generation: determinism, invariants and batch statistics."""

import time

import numpy as np
import pytest

from env.maps import serialization, validation
from env.maps.generator import (FINAL_RESOLUTION, MapGenerationError, generate,
                                generate_and_validate, generate_map)
from env.maps.presets import resolve_config

LEVELS = [0, 1, 2, 3, 4]
BATCH = 100


def test_same_seed_reproduces_identical_map():
    a = generate_map(seed=1234, difficulty=3)
    b = generate_map(seed=1234, difficulty=3)
    assert serialization.dumps(a) == serialization.dumps(b)
    assert a == b


def test_different_seeds_produce_different_maps():
    maps = [serialization.dumps(generate_map(seed=s, difficulty=2)) for s in range(5)]
    assert len(set(maps)) == len(maps)


def test_generator_does_not_touch_global_rng():
    state = np.random.get_state()
    generate_map(seed=5, difficulty=2)
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1])


@pytest.mark.parametrize("level", LEVELS)
def test_batch_of_100_maps_is_valid_and_level_conformant(level):
    cfg = resolve_config(level, seed=0)
    detours = []
    counts = []
    generation_times = []
    started = time.perf_counter()

    for seed in range(BATCH):
        t0 = time.perf_counter()
        result = generate_and_validate(seed=seed, difficulty=level)
        generation_times.append(time.perf_counter() - t0)
        spec, report = result.spec, result.report
        # serialization must survive the round trip
        assert serialization.loads(serialization.dumps(spec)) == spec
        # every geometric invariant the validator knows about
        assert report.ok, (seed, report.errors)
        assert report.metrics["grid_resolution"] == FINAL_RESOLUTION
        assert validate_geometry(spec, cfg.min_clearance)

        n = len(spec.obstacles)
        counts.append(n)
        detours.append(report.metrics["detour_factor"])

        if level == 0:
            assert n == 0
        elif level == 1:
            assert n == 0
        elif level == 2:
            assert 1 <= n <= 3
        elif level == 3:
            assert 3 <= n <= 8
            assert report.metrics["straight_blocked"]
            assert report.metrics["detour_factor"] >= cfg.detour_factor
        else:
            assert 8 <= n <= 20
            assert report.metrics["detour_factor"] >= cfg.detour_factor

    total = time.perf_counter() - started
    print(f"\nlevel {level} ({cfg.difficulty}): generated={BATCH} valid={BATCH} failed=0 "
          f"avg_time={total / BATCH:.4f}s avg_obstacles={np.mean(counts):.1f} "
          f"avg_detour={np.mean(detours):.2f}")


def validate_geometry(spec, clearance):
    """Independent re-check of the invariants (does not reuse the generator)."""
    arena = spec.arena.points
    centers = spec.obstacle_points
    radii = spec.obstacle_radii
    for c, r in zip(centers, radii):
        if not (1.0 - 1e-9) <= r <= (1.0 + 1e-9):
            return False
        if not validation.points_in_polygon(c[None, :], arena)[0]:
            return False
        if validation.distance_to_edges(c[None, :], validation.geometry.polygon_edges(arena))[0] < r:
            return False
    if len(radii) > 1:
        gaps = validation.distances_to_circles(centers, centers, radii) - radii[:, None]
        gaps = np.where(np.eye(len(radii), dtype=bool), np.inf, gaps)
        if np.any(gaps < -1e-6):
            return False
    start = np.array([[spec.start.x, spec.start.y]])
    goal = np.array([[spec.goal.x, spec.goal.y]])
    if validation.distance_to_edges(start, validation.geometry.polygon_edges(arena))[0] < 1.0 - 1e-9:
        return False
    if len(radii):
        if np.any(validation.distances_to_circles(start, centers, radii + 1.0) < -1e-6):
            return False
        if np.any(validation.distances_to_circles(goal, centers, radii + spec.goal.radius) < -1e-6):
            return False
    return True


@pytest.mark.parametrize("level,count", [(0, 0), (2, 1), (2, 3), (3, 3), (3, 8),
                                         (4, 8), (4, 20)])
def test_obstacle_count_bounds(level, count):
    result = generate_and_validate(seed=99, difficulty=level, obstacle_count=count)
    assert len(result.spec.obstacles) == count
    assert result.report.ok, result.report.errors


@pytest.mark.parametrize("shape", ["rectangle", "l_shape", "ellipse"])
def test_arena_shapes(shape):
    result = generate_and_validate(seed=4, difficulty=4, arena_shape=shape)
    spec = result.spec
    assert result.report.ok, result.report.errors
    if shape == "rectangle":
        assert spec.arena.kind == "rectangle"
        assert len(spec.arena.vertices) == 4
    else:
        assert spec.arena.kind == shape
        assert len(spec.arena.vertices) > 4
    # geometry survives JSON
    assert serialization.loads(serialization.dumps(spec)) == spec


def test_auto_arena_produces_non_rectangular_maps():
    kinds = {generate_map(seed=s, difficulty=4).arena.kind for s in range(12)}
    assert kinds & {"l_shape", "ellipse", "polygon"}, kinds


def test_custom_dimensions_and_clearance_are_honoured():
    result = generate_and_validate(seed=8, difficulty=2, width=40.0, height=26.0,
                                   start_goal_distance=(14.0, 18.0))
    spec = result.spec
    xmin, ymin, xmax, ymax = spec.arena.bbox
    assert (xmax - xmin, ymax - ymin) == (pytest.approx(40.0), pytest.approx(26.0))
    d = float(np.linalg.norm(spec.goal.center - np.array([spec.start.x, spec.start.y])))
    assert 14.0 <= d <= 18.0


def test_impossible_request_raises_explicit_error():
    # Level 3 requires the straight route to be blocked, which zero obstacles
    # can never achieve: the generator must fail loudly instead of lying.
    with pytest.raises(MapGenerationError) as excinfo:
        generate_and_validate(seed=1, difficulty=3, obstacle_count=0, max_attempts=5)
    assert "could not generate" in str(excinfo.value)


def test_too_small_arena_is_rejected():
    with pytest.raises(ValueError):
        generate_and_validate(seed=1, difficulty=0, width=3.0, height=3.0)


def test_generation_never_returns_unreachable_map():
    # A dense crowd that cannot be traversed must be rejected, not returned.
    with pytest.raises(MapGenerationError):
        generate_and_validate(seed=2, difficulty=4, obstacle_count=60,
                              width=16.0, height=14.0, max_attempts=4)


def test_generate_result_carries_metadata():
    result = generate(resolve_config(2, seed=17))
    assert result.spec.meta["preset"] == "avoidance"
    assert result.spec.seed == 17
    assert result.spec.difficulty == 2
    assert result.attempts >= 1
    assert "metrics" in result.spec.meta["validation"]
    assert isinstance(result.rejections, dict)
