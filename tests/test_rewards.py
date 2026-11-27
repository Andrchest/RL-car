"""Reward tests (spec section 16)."""

import numpy as np
import pytest
import jax.numpy as jnp

from env.maps.schema import Obstacle
from env.rewards import (REWARD_MODES, STAGE_1_DRIVE, STAGE_2_CRAZY_TAXI,
                         RewardParams, compute)
from env.robotaxi import RobotaxiEnv, RobotaxiParams

from helpers import Rollout, act, make_env, make_map

DT = 1.0 / 60.0
STAGE1 = RewardParams()


def _f(x):
    return float(np.asarray(x))


def _compute(prev, cur, reached=False, done=False, params=STAGE1, dt=DT):
    reward, terms = compute(jnp.asarray(prev, dtype=jnp.float32),
                            jnp.asarray(cur, dtype=jnp.float32),
                            jnp.asarray(reached), jnp.asarray(done), params, dt)
    return _f(reward), {k: _f(v) for k, v in terms.items()}


def test_episode_contact_penalty_only_at_end_and_once():
    params = RewardParams(contact_penalty=1., episode_contact_penalty=50.)
    for contact, ended, finished, expected in [
        (True, False, False, 0.), (True, True, False, -50.),
        (False, True, False, 0.), (True, True, True, 0.),
    ]:
        reward, terms = compute(jnp.float32(10), jnp.float32(10), False, finished,
                                params, DT, False, contact, ended)
        assert _f(terms['episode_contact']) == expected
        assert _f(reward) == pytest.approx(sum(_f(x) for x in terms.values()))
    assert params.with_mode('stage2').episode_contact_penalty == 50.


def test_configured_contact_penalty_and_finished_mask():
    params = RewardParams(contact_penalty=1.0)
    reward, terms = compute(jnp.float32(10), jnp.float32(10), False, False,
                            params, DT, True)
    assert _f(reward) == pytest.approx(-1.0 - 2.0 * DT)
    assert _f(terms['contact']) == pytest.approx(-1.0)
    reward, terms = compute(jnp.float32(10), jnp.float32(10), False, True,
                            params, DT, True)
    assert _f(reward) == 0.0
    assert _f(terms['contact']) == 0.0
    assert params.with_mode('stage2').contact_penalty == 1.0


# --------------------------------------------------------------------------- #
# 16.1 stage 1 formula
# --------------------------------------------------------------------------- #
def test_stage1_moving_towards_the_goal():
    reward, terms = _compute(20.0, 19.5)
    assert reward == pytest.approx(2.0 * 0.5 - 2.0 * DT)
    assert terms["progress"] == pytest.approx(1.0)
    assert terms["time"] == pytest.approx(-2.0 * DT)
    assert terms["goal_bonus"] == 0.0


def test_stage1_moving_away_from_the_goal():
    reward, _ = _compute(20.0, 20.5)
    assert reward == pytest.approx(-2.0 * 0.5 - 2.0 * DT)


def test_stage1_standing_still_costs_time():
    reward, terms = _compute(20.0, 20.0)
    assert reward == pytest.approx(-2.0 * DT)
    assert terms["progress"] == pytest.approx(0.0)


def test_stage1_goal_bonus_is_exactly_one_hundred():
    reward, terms = _compute(3.0, 0.0, reached=True)
    assert reward == pytest.approx(100.0 + 2.0 * 3.0 - 2.0 * DT)
    assert terms["goal_bonus"] == 100.0


def test_no_reward_after_the_episode_ended():
    for reached, done in ((False, True), (True, True)):
        reward, terms = _compute(5.0, 1.0, reached=reached, done=done)
        assert reward == 0.0
        assert all(v == 0.0 for v in terms.values())


def test_stage1_reward_is_negative_when_idle_forever():
    total = sum(_compute(20.0, 20.0)[0] for _ in range(60))
    assert total == pytest.approx(-2.0, abs=1e-5)      # -2 points per second


# --------------------------------------------------------------------------- #
# 16.2 stage 2 formula
# --------------------------------------------------------------------------- #
def test_stage2_has_no_progress_term():
    params = STAGE1.with_mode("stage2")
    towards, terms_t = _compute(20.0, 10.0, params=params)
    away, terms_a = _compute(20.0, 30.0, params=params)
    assert towards == pytest.approx(away) == pytest.approx(-2.0 * DT)
    assert terms_t["progress"] == 0.0 and terms_a["progress"] == 0.0


def test_stage2_keeps_the_completion_bonus():
    params = STAGE1.with_mode("stage2")
    reward, _ = _compute(3.0, 0.0, reached=True, params=params)
    assert reward == pytest.approx(100.0 - 2.0 * DT)


def test_mode_selection_by_name_and_index():
    assert STAGE1.with_mode("stage1").mode == STAGE_1_DRIVE
    assert STAGE1.with_mode("stage2").mode == STAGE_2_CRAZY_TAXI
    assert STAGE1.with_mode(1).mode == STAGE_2_CRAZY_TAXI
    assert STAGE1.with_mode("stage2").name == "stage2"
    assert set(REWARD_MODES) == {"stage1", "stage2"}


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        STAGE1.with_mode("taxi")
    with pytest.raises(ValueError):
        STAGE1.with_mode(7)


# --------------------------------------------------------------------------- #
# 16.3 episode level
# --------------------------------------------------------------------------- #
def test_reward_terms_sum_to_the_reward():
    params, state = make_env(make_map(obstacles=(Obstacle(60.0, 20.0),)))
    roll = Rollout(params, state)
    for _ in range(400):
        roll.step(act(1.0, 0.0), n=1)
        info = roll.info
        terms = info["reward_terms"]
        total = (float(terms["goal_bonus"]) + float(terms["progress"])
                 + float(terms["time"]))
        assert total == pytest.approx(float(roll.rewards[-1]), abs=1e-5)
        if roll.done:
            break


def test_return_matches_the_step_rewards():
    params, state = make_env(make_map(goal=(40.0, 20.0)))
    roll = Rollout(params, state).step(act(0.5, 0.0), n=400)
    assert float(roll.state.episode_return) == pytest.approx(roll.return_, abs=1e-3)


def test_collision_has_no_explicit_penalty():
    """The reward must depend on distance and time only, not on contacts."""
    obstacle = Obstacle(45.0, 20.0)
    params, state = make_env(make_map(obstacles=(obstacle,)))
    roll = Rollout(params, state)
    previous_distance = float(np.asarray(state.prev_goal_distance))
    collided = False
    for _ in range(400):
        roll.step(act(1.0, 0.0), n=1)
        info = roll.info
        current_distance = float(info["goal_distance"])
        expected = 2.0 * (previous_distance - current_distance) - 2.0 * DT
        assert float(roll.rewards[-1]) == pytest.approx(expected, abs=1e-4)
        previous_distance = current_distance
        collided |= int(info["collision_count"]) > 0
        if roll.done:
            break
    assert collided, "the rollout was supposed to hit the obstacle"


def test_timeout_charges_prior_contact_once():
    from dataclasses import replace
    import equinox as eqx
    params, state = make_env(make_map())
    params = replace(params, max_episode_steps=1,
                     reward=RewardParams(episode_contact_penalty=50.))
    state = eqx.tree_at(lambda s: s.collision_count, state, jnp.int32(1))
    _, state, reward, done, info = RobotaxiEnv.step(None, state, act(0., 0.), params)
    assert bool(done) and bool(info['truncated'])
    assert float(info['reward_terms']['episode_contact']) == -50.
    _, _, reward, _, info = RobotaxiEnv.step(None, state, act(0., 0.), params)
    assert float(reward) == 0.
    assert float(info['reward_terms']['episode_contact']) == 0.


def test_configured_contact_penalty_is_applied_by_environment():
    params, state = make_env(make_map(obstacles=(Obstacle(45.0, 20.0),)))
    from dataclasses import replace
    params = replace(params, reward=RewardParams(contact_penalty=1.0))
    roll = Rollout(params, state)
    for _ in range(400):
        roll.step(act(1.0, 0.0), n=1)
        terms = roll.info['reward_terms']
        contact = bool(roll.info['contact_occurred'])
        assert float(terms['contact']) == (-1.0 if contact else 0.0)
        assert sum(float(x) for x in terms.values()) == pytest.approx(float(roll.rewards[-1]), abs=1e-4)
        if contact:
            break
    else:
        pytest.fail('expected a contact')


def test_goal_bonus_is_paid_once():
    params, state = make_env(make_map(goal=(40.0, 20.0)))
    roll = Rollout(params, state).step(act(0.5, 0.0), n=400)
    assert roll.done
    bonuses = [float(info["reward_terms"]["goal_bonus"]) for info in roll.infos]
    assert bonuses.count(100.0) == 1
    assert sum(bonuses) == pytest.approx(100.0)
    # The terminal step still includes progress and time.
    last = roll.infos[-1]["reward_terms"]
    assert float(roll.rewards[-1]) == pytest.approx(100.0 + float(last["progress"]) - 2.0 * DT)
    assert float(last["time"]) == pytest.approx(-2.0 * DT)


def test_faster_episodes_score_higher_stage1():
    """Same map, both policies finish: the quicker one must earn more."""
    result = {}
    for name, throttle in (("fast", 1.0), ("slow", 0.25)):
        p, s = make_env(make_map(goal=(40.0, 20.0)))
        roll = Rollout(p, s).step(act(throttle, 0.0), n=2400)
        assert roll.done, name
        result[name] = (roll.return_, len(roll.rewards))
    assert result["fast"][1] < result["slow"][1], result
    assert result["fast"][0] > result["slow"][0], result


def test_stage2_return_equals_bonus_minus_time():
    params, state = make_env(make_map(goal=(40.0, 20.0)),
                             params=RobotaxiParams().with_reward_mode("stage2"))
    roll = Rollout(params, state).step(act(0.6, 0.0), n=600)
    assert roll.done
    steps = len(roll.rewards)
    expected = 100.0 - 2.0 * DT * steps
    assert roll.return_ == pytest.approx(expected, abs=1e-3)


def test_stage2_ignores_progress_over_the_same_trajectory():
    """Two identical-duration episodes with different distances score equally."""
    results = []
    for goal in ((40.0, 20.0), (100.0, 20.0)):
        params, state = make_env(make_map(goal=goal),
                                 params=RobotaxiParams().with_reward_mode("stage2"))
        roll = Rollout(params, state).step(act(0.0, 0.0), n=120)  # stand still
        results.append(roll.return_)
    assert results[0] == pytest.approx(results[1])
    assert results[0] == pytest.approx(-2.0 * 2.0, abs=1e-4)   # 2 s of idling


def test_time_penalty_scales_with_configured_dt():
    params = RewardParams(time_penalty=10.0)
    reward, _ = _compute(10.0, 10.0, params=params, dt=1.0 / 30.0)
    assert reward == pytest.approx(-10.0 / 30.0)
