import numpy as np
import pytest

from algorithms.fresh_validation import (FreshValidationGenerator, validation_seeds,
                                         FRESH_VALIDATION_SEED_MIN, FRESH_VALIDATION_SEED_MAX,
                                         validation_records)
from algorithms.streaming_maps import TRAIN_STREAM_SEED_MIN


def test_fresh_seed_ranges_are_disjoint_and_bounded():
    first, second = validation_seeds(0, 512), validation_seeds(1, 512)
    assert first.start == FRESH_VALIDATION_SEED_MIN
    assert first.stop == second.start
    assert FRESH_VALIDATION_SEED_MAX == TRAIN_STREAM_SEED_MIN
    assert not set(first).intersection(second)
    custom = validation_seeds(1, 512, start_seed=620000)
    assert (custom.start, custom.stop) == (620512, 621024)
    with pytest.raises(ValueError):
        validation_seeds(0, 512, start_seed=499999)
    with pytest.raises(ValueError):
        validation_seeds(0, 512, start_seed=999900)
    with pytest.raises(ValueError, match='exhausted'):
        validation_seeds(1_000_000, 512)
    with pytest.raises(ValueError):
        validation_seeds(0, 0)


def test_producer_prefetches_distinct_sets_and_closes():
    with FreshValidationGenerator(count=1, max_episode_steps=3, start_seed=620000) as producer:
        first, second = producer.get(), producer.get()
        assert len(first.levels) == len(second.levels) == 5
        np.testing.assert_array_equal(first.levels, np.arange(5))
        assert set(first.seeds).isdisjoint(second.seeds)
        assert len(first.manifest['maps']) == 5
        results = {'goal_reached': [True, True, False, False, True], 'sim_time': [1.] * 5,
                   'collisions': [0, 2, 0, 0, 0], 'mean_speed': [2.] * 5,
                   'episode_return': [0.] * 5, 'completed': [True] * 5}
        rows = validation_records(first, results, physics_steps=123)
        assert [row['clean_goal'] for row in rows] == [True, False, False, False, True]
        assert rows[0]['seed'] == 620000
        assert rows[0]['map_sha256'] == first.manifest['maps'][0]['sha256']
        with pytest.raises(ValueError, match='pool size'):
            validation_records(first, {**results, 'sim_time': [1.]}, physics_steps=123)
        assert producer.process.is_alive()
    assert not producer.process.is_alive()
