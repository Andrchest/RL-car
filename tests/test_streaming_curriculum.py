import numpy as np
import pytest
from algorithms.curriculum import TrainingSuccessController, ProgressiveGroupController


def test_progressive_groups_count_repeated_completions_and_unlock_at_boundary():
    c = ProgressiveGroupController(num_envs=2, seed=12)
    np.testing.assert_allclose(c.probabilities(), [1, 0, 0, 0, 0])
    c.record_rollout(0, [[1, 0], [1, 0]], [[1, 0], [0, 0]])
    assert c.success[0] == .5 and c.group_episodes[0] == 2
    c.record_rollout(0, [[0, 1]], [[0, 1]])
    assert c.last_group_size[0] == 3
    assert c.success[0] == pytest.approx(.5 * .5 + .5 * (2 / 3))
    assert c.highest_unlocked == 0
    for _ in range(2):
        c.record_rollout(0, [[1, 1]], [[1, 1]])
    assert c.success[0] >= .85 and c.highest_unlocked == 1
    np.testing.assert_allclose(c.probabilities(), [.05, .95, 0, 0, 0])
    for level in (1, 2, 3):
        for _ in range(2):
            c.record_rollout(level, [[1, 1]], [[1, 1]])
        assert c.highest_unlocked == level + 1
    np.testing.assert_allclose(c.probabilities(), [.05, .05, .05, .05, .8])


def test_progressive_group_keeps_partial_and_handles_multiple_batches():
    c = ProgressiveGroupController(num_envs=2)
    c.record_rollout(0, [[1, 0]], [[1, 0]])
    c.record_rollout(0, [[0, 1], [1, 1]], [[0, 1], [0, 0]])
    assert c.success[0] == pytest.approx(.375)
    assert c.completed_groups[0] == 2
    assert c.last_group_mean[0] == 0
    assert c.group_episodes[0] == 0


def test_progressive_stream_accounting_preserves_lane_identity():
    from algorithms.streaming_training import record_training_outcomes
    c = ProgressiveGroupController(num_envs=2)
    data = {'done': [[True, False], [True, True]], 'episode_goal': [[True, False], [False, True]],
            'episode_map_index': [[1, 2], [3, 4]]}
    summary = record_training_outcomes(c, 0, data)
    assert summary['episodes'] == 3
    assert c.last_group_size[0] == 3
    assert c.last_group_mean[0] == pytest.approx(2 / 3)
    assert c.success[0] == pytest.approx(.5 * .5 + .5 * (2 / 3))


def test_sampling_prioritizes_training_failures_with_floor():
    c = TrainingSuccessController(seed=12, minimum_probability=.05)
    before = c.probabilities().copy()
    assert np.allclose(before, .2)
    c.record(0, [True] * 100)
    c.record(1, [False] * 100)
    p = c.probabilities()
    assert p[1] > p[0]
    assert np.all(p >= .05) and np.isclose(p.sum(), 1)
    assert c.episodes.tolist() == [100, 100, 0, 0, 0]


def test_empty_episode_batch_is_noop_and_invalid_inputs_fail():
    c = TrainingSuccessController(seed=4)
    c.record(3, [])
    np.testing.assert_allclose(c.probabilities(), [.2] * 5)
    with pytest.raises(ValueError): c.record(5, [True])
    with pytest.raises(ValueError): c.record(0, [0.7])
    with pytest.raises(ValueError): TrainingSuccessController(minimum_probability=.21)


def test_rng_and_results_are_reproducible_and_validation_is_not_an_input():
    a, b = TrainingSuccessController(seed=8), TrainingSuccessController(seed=8)
    for c in (a, b):
        c.record(2, [True, False, True])
    assert [a.choose() for _ in range(40)] == [b.choose() for _ in range(40)]
    assert not hasattr(a, 'validation')
