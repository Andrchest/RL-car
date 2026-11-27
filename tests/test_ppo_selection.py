import pytest
from algorithms.selection import summarize_levels, is_better


def row(success, duration=5):
    return {'goal_reached': success, 'time_to_goal': duration, 'episode_return': 1., 'collisions': 0}


def test_equal_level_success_and_tiebreak():
    by_level = {0: [row(True), row(True)], 1: [row(False), row(True, 10)], 2: [row(False), row(False)]}
    levels, score = summarize_levels(by_level)
    assert score[0] == .5
    assert levels[2]['time_to_goal_mean'] is None
    assert is_better((.5, -2), score)
    assert not is_better((.49, -1), score)
    with pytest.raises(ValueError): summarize_levels({0: [row(True)]})


def test_five_level_selection_is_equally_weighted():
    result = {i: [row(i < 4)] for i in range(5)}
    summaries, score = summarize_levels(result)
    assert score[0] == pytest.approx(.8)
    assert summaries[4]['time_to_goal_mean'] is None
