"""Pure geometry unit tests (no JAX)."""

import math

import numpy as np
import pytest

from env.maps import geometry as g
from env.maps import validation


def test_rectangle_area_and_orientation():
    v = g.rect_vertices(32.0, 24.0)
    assert g.polygon_area(v) == pytest.approx(768.0)
    assert g.is_ccw(v)
    assert g.polygon_is_simple(v)


def test_ensure_ccw_flips_clockwise_ring():
    v = g.rect_vertices(4.0, 3.0)[::-1]
    assert not g.is_ccw(v)
    vv = g.ensure_ccw(v)
    assert g.is_ccw(vv)
    assert g.polygon_area(vv) == pytest.approx(12.0)


def test_l_shape_and_ellipse_are_simple_ccw():
    l = g.l_shape_vertices(32.0, 24.0, 10.0, 8.0)
    assert g.polygon_is_simple(l)
    assert g.is_ccw(l)
    assert g.polygon_area(l) == pytest.approx(32.0 * 24.0 - 10.0 * 8.0)

    e = g.ellipse_vertices_ccw(20.0, 16.0, 16)
    assert g.polygon_is_simple(e)
    assert g.is_ccw(e)
    assert g.polygon_area(e) == pytest.approx(math.pi * 10.0 * 8.0, rel=0.05)


def test_l_shape_rejects_bad_cut():
    with pytest.raises(ValueError):
        g.l_shape_vertices(10.0, 10.0, 10.0, 2.0)


@pytest.mark.parametrize("point,expected", [
    ((5.0, 5.0), True),
    ((0.0, 0.0), True),      # on the boundary counts as inside
    ((32.0, 12.0), True),    # on the boundary counts as inside
    ((-0.1, 5.0), False),
    ((33.0, 5.0), False),
    ((16.0, 24.5), False),
])
def test_point_in_polygon(point, expected):
    v = g.rect_vertices(32.0, 24.0)
    assert g.point_in_polygon(point, v) is expected


def test_point_in_l_shape_notch():
    # The cut removes the corner x > 22, y > 16.
    l = g.l_shape_vertices(32.0, 24.0, 10.0, 8.0)
    assert g.point_in_polygon((27.0, 20.0), l) is False   # inside the removed corner
    assert g.point_in_polygon((27.0, 13.0), l) is True    # bottom arm, still inside
    assert g.point_in_polygon((15.0, 21.0), l) is True    # left arm, still inside


def test_distances():
    v = g.rect_vertices(10.0, 10.0)
    assert g.distance_to_boundary((5.0, 5.0), v) == pytest.approx(5.0)
    assert g.distance_to_boundary((0.0, 5.0), v) == pytest.approx(0.0)
    assert g.distance_point_to_segment((1.0, 1.0), (0.0, 0.0), (2.0, 0.0)) == pytest.approx(1.0)
    assert g.distance_point_to_segment((-1.0, 0.0), (0.0, 0.0), (2.0, 0.0)) == pytest.approx(1.0)
    assert g.distance_to_circle((3.0, 0.0), (0.0, 0.0), 1.0) == pytest.approx(2.0)
    assert g.distance_to_circle((0.5, 0.0), (0.0, 0.0), 1.0) == pytest.approx(-0.5)


def test_signed_distance_inside_outside():
    v = g.rect_vertices(10.0, 10.0)
    assert g.signed_distance_to_boundary((5.0, 5.0), v) == pytest.approx(5.0)
    assert g.signed_distance_to_boundary((-2.0, 5.0), v) == pytest.approx(-2.0)


def test_circle_inside_polygon():
    v = g.rect_vertices(10.0, 10.0)
    assert g.circle_inside_polygon((5.0, 5.0), 1.0, v)
    assert not g.circle_inside_polygon((0.5, 5.0), 1.0, v)
    assert g.circle_inside_polygon((1.0, 5.0), 1.0, v)


def test_segments_intersect():
    assert g.segments_intersect((0, 0), (2, 2), (0, 2), (2, 0))
    assert not g.segments_intersect((0, 0), (1, 0), (0, 1), (1, 1))
    # collinear overlap
    assert g.segments_intersect((0, 0), (2, 0), (1, 0), (3, 0))
    # touching endpoint
    assert g.segments_intersect((0, 0), (1, 1), (1, 1), (2, 0))


def test_polygon_is_simple_detects_bowtie():
    bowtie = np.array([[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    assert not g.polygon_is_simple(bowtie)


def test_ray_circle_and_arena_hits():
    assert g.ray_circle_hit((0, 0), (1, 0), (5, 0), 1.0) == pytest.approx(4.0)
    assert g.ray_circle_hit((0, 0), (1, 0), (5, 5), 1.0) == math.inf
    assert g.ray_circle_hit((0, 0), (1, 0), (-5, 0), 1.0) == math.inf
    v = g.rect_vertices(10.0, 10.0)
    assert g.ray_arena_hit((5, 5), (1, 0), v) == pytest.approx(5.0)
    assert g.ray_arena_hit((5, 5), (0, 1), v) == pytest.approx(5.0)
    diag = 1.0 / math.sqrt(2.0)
    assert g.ray_arena_hit((5, 5), (diag, diag), v) == pytest.approx(5.0 * math.sqrt(2.0))


def test_vectorised_predicates_match_scalar():
    v = g.rect_vertices(12.0, 9.0)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-2.0, 14.0, size=(200, 2))
    inside = validation.points_in_polygon(pts, v)
    for p, flag in zip(pts, inside):
        if g.distance_to_boundary(p, v) < 1e-6:
            continue  # boundary points may differ between the two tests
        assert bool(flag) == g.point_in_polygon(p, v)

    edges = g.polygon_edges(v)
    d_vec = validation.distance_to_edges(pts, edges)
    for p, d in zip(pts[:20], d_vec[:20]):
        assert d == pytest.approx(g.distance_to_boundary(p, v), abs=1e-9)


def test_distances_to_circles():
    pts = np.array([[0.0, 0.0], [3.0, 0.0]])
    centers = np.array([[0.0, 0.0]])
    gaps = validation.distances_to_circles(pts, centers, 1.0)
    assert gaps.shape == (2, 1)
    assert gaps[0, 0] == pytest.approx(-1.0)
    assert gaps[1, 0] == pytest.approx(2.0)
