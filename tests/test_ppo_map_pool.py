import numpy as np
import jax
import jax.numpy as jnp
import pytest
from algorithms.map_pool import MapPool, validate_splits, build_pool
from algorithms.rollout import batch_reset
from env.robotaxi import RobotaxiParams


def test_disjoint_seed_splits():
    validate_splits([1, 2], [3], [4])
    with pytest.raises(ValueError): validate_splits([1], [2], [1])
    with pytest.raises(ValueError): validate_splits([], [2], [3])


def test_configured_level_weights():
    pool = MapPool(jnp.array([11, 12, 21, 22, 31, 32]), np.array([0, 0, 1, 1, 2, 2]),
                   np.array([0, 1, 0, 1, 0, 1]), {})
    probabilities = pool.probabilities([0, 1, 0])
    assert np.isclose(probabilities.sum(), 1)
    states, indices, _ = batch_reset(jnp.zeros(32, dtype=jnp.int32), jnp.ones(32, dtype=bool),
                                     pool.states, jax.random.PRNGKey(1), probabilities)
    assert np.all(np.asarray(pool.levels)[np.asarray(indices)] == 1)
    assert np.all(np.isin(states, [21, 22]))
    with pytest.raises(ValueError): pool.probabilities([0, 0, 0])


def test_fullmap_pool_weights_and_split():
    pool = build_pool([0, 1, 2, 3, 4], [91], RobotaxiParams(), split='validation')
    assert pool.levels.tolist() == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(pool.probabilities([0, 0, 0, 1, 1]), [0, 0, 0, .5, .5])
    with pytest.raises(ValueError): pool.probabilities([1, 1, 1])


def test_pool_manifest_reproducibility():
    first = build_pool([0, 1, 2], [91], RobotaxiParams(), split='validation')
    second = build_pool([0, 1, 2], [91], RobotaxiParams(), split='validation')
    assert first.manifest == second.manifest
    assert len(first.manifest['maps']) == 3
    assert len(first.manifest['sha256']) == 64
