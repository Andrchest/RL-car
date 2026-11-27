import jax
import jax.numpy as jnp
import numpy as np
from algorithms.checkpoint import save_checkpoint
from algorithms.normalization import RunningStats
from algorithms.recurrent_inference import load_recurrent_policy, recurrent_action
from algorithms.recurrent_ppo import RecurrentActorCritic


def test_recurrent_checkpoint_roundtrip(tmp_path):
    model = RecurrentActorCritic(jax.random.PRNGKey(3), hidden_size=8)
    config = {'format': 'lstm-stream-policy-v1', 'resumable': False, 'seed': 3, 'model': {'hidden_width': 8}}
    path = tmp_path / 'model.eqx'
    save_checkpoint(path, (model, RunningStats.create()), config)
    restored, normalizer, saved = load_recurrent_policy(path)
    obs = jnp.ones((43,))
    before, _ = recurrent_action(model, normalizer, obs, model.initial_state())
    after, _ = recurrent_action(restored, normalizer, obs, restored.initial_state())
    np.testing.assert_allclose(before, after, atol=1e-6)
    assert saved == config
