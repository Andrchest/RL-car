"""Streaming reward configuration and contact bookkeeping."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('stream_train_protocol', Path(__file__).resolve().parents[1] / 'scripts/ppo_stream_train.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def test_default_validation_pool_and_batch_size():
    args = module.parse_args(['--checkpoint-dir', '/tmp/test'])
    assert args.validation_maps_per_level == 100
    assert args.validation_batch_size == 100


@pytest.mark.parametrize('level', range(5))
def test_level_reward_configuration(level):
    params = module.reward_params_for_level(level)
    assert params.reward.mode == (0 if level < 3 else 1)
    assert params.reward.goal_bonus == 100
    assert params.reward.progress_gain == 2
    assert params.reward.contact_penalty == 1
    assert params.reward.episode_contact_penalty == 50
    assert params.reward.time_penalty * 60 == pytest.approx(100)
