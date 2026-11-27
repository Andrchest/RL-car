import pytest
from algorithms.curriculum import Curriculum, Phase, AdaptiveState, update_adaptive


def test_adaptive_requires_consecutive_current_and_global_scores():
    state = AdaptiveState()
    state = update_adaptive(state, [.8, 0, 0, 0, 0])
    assert (state.level, state.passing_streak) == (0, 1)
    state = update_adaptive(state, [.79, 0, 0, 0, 0])
    assert state.passing_streak == 0
    for level in range(4):
        scores = [0.] * 5
        scores[level] = .8
        state = update_adaptive(update_adaptive(state, scores), scores)
        assert state.level == level + 1 and state.passing_streak == 0
    state = update_adaptive(state, [.96] * 5)
    assert state.goal_streak == 1 and not state.finished
    state = update_adaptive(state, [.96, .96, .94, .96, .96])
    assert state.goal_streak == 0 and not state.finished
    state = update_adaptive(update_adaptive(state, [.96] * 5), [.96] * 5)
    assert state.finished


def test_adaptive_rejects_nonfinite_or_wrong_sized_scores():
    with pytest.raises(ValueError): update_adaptive(AdaptiveState(), [.9] * 4)
    with pytest.raises(ValueError): update_adaptive(AdaptiveState(), [.9, .9, float('nan'), .9, .9])


def test_fixed_schedule_and_hard_budget():
    a = Phase('A', 10, (1, 0, 0))
    b = Phase('B', 20, (1, 1, 0))
    c = Phase('C', 30, (1, 1, 1))
    schedule = Curriculum([a, b, c])
    assert schedule.phase_at(0) == (0, a)
    assert schedule.phase_at(9) == (0, a)
    assert schedule.phase_at(10) == (1, b)
    assert schedule.phase_at(30) == (2, c)
    assert schedule.phase_at(60) is None
    with pytest.raises(ValueError): schedule.phase_at(-1)
    with pytest.raises(ValueError): Curriculum([Phase('bad', 1, (0, 0, 0))])


def test_five_level_curriculum_and_consistent_width():
    phases = [Phase('basic', 10, (1, 1, 0, 0, 0)), Phase('full', 20, (1, 1, 1, 1, 1))]
    schedule = Curriculum(phases)
    assert schedule.phase_at(9) == (0, phases[0])
    assert schedule.phase_at(10) == (1, phases[1])
    assert schedule.phase_at(30) is None
    with pytest.raises(ValueError): Curriculum([phases[0], Phase('bad', 1, (1, 1, 1))])
