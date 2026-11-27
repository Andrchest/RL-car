import jax
import numpy as np
from algorithms.map_pool import build_pool
from algorithms.parallel_map_pool import build_pool_parallel
from env.robotaxi import RobotaxiParams


def test_parallel_pool_matches_existing_semantics():
    params = RobotaxiParams()
    original = build_pool([0, 2, 4], [0, 1], params, split='comparison')
    new = build_pool_parallel([0, 2, 4], [0, 1], params, split='comparison', workers=2, chunk_size=2)
    assert original.manifest == new.manifest
    np.testing.assert_array_equal(original.levels, new.levels)
    np.testing.assert_array_equal(original.seeds, new.seeds)
    for a, b in zip(jax.tree_util.tree_leaves(original.states), jax.tree_util.tree_leaves(new.states), strict=True):
        np.testing.assert_array_equal(a, b)
