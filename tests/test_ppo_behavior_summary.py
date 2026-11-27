import pytest
from algorithms.behavior import summarize_behavior_levels


def row(goal, t, events):
    return {'success': goal, 'duration': t, 'episode_return': 2.0,
            'contact_samples': 3, 'contact_step_fraction': .1, 'contact_time_upper_seconds': 1.,
            'impact_event_estimate': events, 'impact_event_peak_sum': 10.,
            'impact_event_peak_max': 10., 'reverse_time_fraction': .2, 'reverse_distance_approx': 1.,
            'mean_speed': 2., 'max_speed': 3., 'mean_abs_lateral_velocity': .3,
            'max_abs_lateral_velocity': .4, 'action_saturation_fraction': .1, 'steering_abs_mean': .2,
            'throttle_abs_mean': .3, 'low_speed_time_seconds': 1., 'distance_traveled_approx': 2.,
            'moving_away_time_seconds': .5}


def test_five_level_summary_and_no_fabricated_success_time():
    rows = {i: [row(i != 4, 10., 1)] for i in range(5)}
    summary = summarize_behavior_levels(rows)
    assert summary[4]['success_rate'] == 0
    assert summary[4]['time_to_goal_mean'] is None
    assert summary[4]['time_to_goal_median'] is None
    assert summary['overall']['success_rate'] == pytest.approx(.8)
    assert summary['overall']['impact_event_estimate_mean'] == 1


def test_requires_equal_nonempty_levels():
    with pytest.raises(ValueError): summarize_behavior_levels({0: [row(True, 1, 1)], 1: []})
