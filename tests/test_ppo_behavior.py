import numpy as np
import pytest
from algorithms.behavior import summarize_behavior, BehaviorConfig


def data(contact, impulse):
    n = len(contact)
    return {'contact_count': np.array(contact), 'contact_impulse': np.array(impulse),
            'v_long': np.zeros(n), 'v_lat': np.zeros(n), 'speed': np.zeros(n),
            'x': np.arange(n, dtype=float), 'y': np.zeros(n),
            'throttle': np.zeros(n), 'steering': np.zeros(n),
            'goal_distance': np.ones(n)}


def test_contacts_are_not_events_and_time_is_coarse():
    out = summarize_behavior(data([0, 3, 4, 1, 0], [0, 10, 20, 10, 0]), BehaviorConfig(dt=.1, impulse_threshold=5, separation_seconds=.2))
    assert out['contact_samples'] == 8
    assert out['contact_step_count'] == 3
    assert out['contact_time_upper_seconds'] == pytest.approx(.3)
    assert out['impact_event_estimate'] == 1
    assert out['impact_event_peak_max'] == 20


def test_debounce_and_impulse_threshold():
    out = summarize_behavior(data([1, 0, 1, 0, 0, 1], [2, 0, 8, 0, 0, 12]), BehaviorConfig(dt=.1, impulse_threshold=5, separation_seconds=.2))
    assert out['impact_event_estimate'] == 2
    assert out['impact_event_peak_sum'] == 20


def test_zero_impulse_contact_is_not_impact():
    out = summarize_behavior(data([2, 2], [0, 0]), BehaviorConfig())
    assert out['contact_step_count'] == 2
    assert out['impact_event_estimate'] == 0
    assert out['impact_event_peak_p95'] is None


def test_terminal_flushes_active_event_and_short_gap_merges():
    out = summarize_behavior(data([1, 0, 1], [8, 0, 11]), BehaviorConfig(dt=.1, impulse_threshold=5, separation_seconds=.2))
    assert out['impact_event_estimate'] == 1
    assert out['impact_event_peak_max'] == 11


def test_negative_or_nonfinite_inputs_fail():
    with pytest.raises(ValueError):
        summarize_behavior(data([1], [float('nan')]))
    with pytest.raises(ValueError):
        summarize_behavior(data([-1], [0]))
