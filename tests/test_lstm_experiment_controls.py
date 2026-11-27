import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('lstm_experiment_cli', Path(__file__).resolve().parents[1] / 'scripts' / 'ppo_lstm_stream_train.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_clean_reward_preserves_other_terms():
    for level in range(5):
        first = module.reward_params_for_level(level)
        second = module.stage2_reward_params_for_level(level)
        assert first.reward.contact_penalty == 1.
        assert second.reward.contact_penalty == 15.
        assert second.reward.episode_contact_penalty == 50.
        assert second.reward.goal_bonus == 100.
        assert second.reward.time_penalty == pytest.approx(100 / 60)
        assert second.reward.mode == 1  # No distance shaping at any level.
        assert second.reward.progress_gain == 0.
    import jax.numpy as jnp
    from env.rewards import compute
    p = module.stage2_reward_params_for_level(3).reward
    value, terms = compute(jnp.float32(5), jnp.float32(5), False, False, p,
                           contact=True, episode_contact=True, episode_ended=False)
    assert float(terms['contact']) == -15.
    assert float(terms['episode_contact']) == 0.
    value, terms = compute(jnp.float32(5), jnp.float32(5), True, False, p,
                           contact=True, episode_contact=True, episode_ended=True)
    assert float(terms['contact']) == -15.
    assert float(terms['episode_contact']) == -50.
    assert float(value) == pytest.approx(100 - 15 - 50 - (100 / 60) / 60, rel=1e-6)
    for level in range(5):
        p = module.stage2_reward_params_for_level(level).reward
        _, terms = compute(jnp.float32(5), jnp.float32(2), False, False, p)
        assert float(terms['progress']) == 0.


def test_contact_penalty_override_is_stage2_opt_in():
    assert module.stage2_reward_params_for_level(4).reward.contact_penalty == 15.
    penalty = module.stage2_reward_params_for_level(4, contact_penalty=30.).reward
    assert penalty.contact_penalty == 30.
    import jax.numpy as jnp
    from env.rewards import compute
    _, terms = compute(jnp.float32(5), jnp.float32(5), False, False, penalty,
                       contact=True, episode_contact=True, episode_ended=False)
    assert float(terms['contact']) == -30.
    args = module.parse_args(['--checkpoint-dir', '/tmp/check', '--stage2-clean', '--mixed-slots',
                              '--init-checkpoint', '/tmp/source.eqx', '--stage2-contact-penalty', '30'])
    assert args.stage2_contact_penalty == 30.
    for extra in (['--stage2-contact-penalty', '30'], ['--stage2-contact-penalty', 'nan']):
        with pytest.raises(SystemExit):
            module.parse_args(['--checkpoint-dir', '/tmp/check', *extra])


def test_stage2_requires_mixed_and_source_checkpoint():
    with pytest.raises(SystemExit):
        module.parse_args(['--checkpoint-dir', '/tmp/check', '--stage2-clean'])
    with pytest.raises(SystemExit):
        module.parse_args(['--checkpoint-dir', '/tmp/check', '--stage2-clean', '--mixed-slots'])
    args = module.parse_args(['--checkpoint-dir', '/tmp/check', '--stage2-clean', '--mixed-slots',
                              '--init-checkpoint', '/tmp/source.eqx'])
    assert args.stage2_clean and args.init_checkpoint == '/tmp/source.eqx'


def test_fresh_validation_is_opt_in_and_requires_clean_stage():
    default = module.parse_args(['--checkpoint-dir', '/tmp/check'])
    assert not default.fresh_validation
    with pytest.raises(SystemExit):
        module.parse_args(['--checkpoint-dir', '/tmp/check', '--fresh-validation'])
    args = module.parse_args(['--checkpoint-dir', '/tmp/check', '--stage2-clean', '--mixed-slots',
                              '--init-checkpoint', '/tmp/source.eqx', '--fresh-validation',
                              '--validation-stop-checks', '2'])
    assert args.fresh_validation and args.validation_stop_checks == 2
    custom = module.parse_args(['--checkpoint-dir', '/tmp/check', '--stage2-clean', '--mixed-slots',
                                '--init-checkpoint', '/tmp/source.eqx', '--fresh-validation',
                                '--fresh-validation-seed-start', '620000', '--train-stream-seed-start', '2000000'])
    assert (custom.fresh_validation_seed_start, custom.train_stream_seed_start) == (620000, 2000000)
    for extra in (['--validation-stop-checks', '0'], ['--fresh-validation-seed-start', '620000'],
                  ['--train-stream-seed-start', '999999']):
        with pytest.raises(SystemExit):
            module.parse_args(['--checkpoint-dir', '/tmp/check', *extra])


def test_stage2_validation_targets_clean_goals():
    summaries = [{'success_rate': 1., 'clean_goal_rate': .94} for _ in range(5)]
    assert module.validation_goal_rates(summaries, False) == [1.] * 5
    assert module.validation_goal_rates(summaries, True) == [.94] * 5
    assert module.next_goal_streak(0, module.validation_goal_rates(summaries, True)) == 0
    assert module.next_goal_streak(0, module.validation_goal_rates(summaries, False)) == 1


def test_mixed_slots_is_opt_in_and_exclusive():
    default = module.parse_args(['--checkpoint-dir', '/tmp/check'])
    assert not default.mixed_slots
    mixed = module.parse_args(['--checkpoint-dir', '/tmp/check', '--mixed-slots'])
    assert mixed.mixed_slots
    with pytest.raises(SystemExit):
        module.parse_args(['--checkpoint-dir', '/tmp/check', '--mixed-slots', '--progressive-curriculum'])


def test_bounded_experiment_options():
    args = module.parse_args(['--checkpoint-dir', '/tmp/check', '--max-physics-steps', '200000000',
                              '--learning-rate', '0.0001', '--run-label', 'lr-low'])
    assert args.max_physics_steps == 200000000
    assert args.learning_rate == .0001 and args.run_label == 'lr-low'
    with pytest.raises(SystemExit):
        module.parse_args(['--checkpoint-dir', '/tmp/check', '--max-physics-steps', '0'])
    with pytest.raises(SystemExit):
        module.parse_args(['--checkpoint-dir', '/tmp/check', '--learning-rate', 'nan'])
