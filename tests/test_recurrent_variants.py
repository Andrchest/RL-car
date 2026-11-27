import jax
import jax.numpy as jnp
import numpy as np
import pytest
from algorithms.checkpoint import save_checkpoint
from algorithms.normalization import RunningStats
from algorithms.recurrent_inference import load_recurrent_policy
from algorithms.recurrent_ppo import run_sequence
from algorithms.recurrent_variants import (SharedLSTMMLPHeads, SeparateLSTMActorCritic,
                                            SeparateLSTMDeepEncoder, SeparateLSTMDeepHeads,
                                            SeparateLSTMDeepEncoderHeads)


@pytest.mark.parametrize('name,cls', [('mlp-heads', SharedLSTMMLPHeads), ('separate', SeparateLSTMActorCritic),
                                     ('separate-deep-encoder', SeparateLSTMDeepEncoder),
                                     ('separate-deep-heads', SeparateLSTMDeepHeads),
                                     ('separate-deep-encoder-heads', SeparateLSTMDeepEncoderHeads)])
def test_recurrent_variant_unroll_reset_and_checkpoint(tmp_path, name, cls):
    model = cls(jax.random.PRNGKey(0), hidden_size=8)
    obs = jax.random.normal(jax.random.PRNGKey(2), (4, 2, 43))
    starts = jnp.array([[False, False], [True, False], [False, False], [False, True]])
    final, (mean, values) = run_sequence(model, obs, model.initial_state((2,)), starts)
    independently, _, _ = model(obs[1, 0], model.initial_state())
    np.testing.assert_allclose(mean[1, 0], independently, atol=1e-6)
    assert mean.shape == (4, 2, 2) and values.shape == (4, 2)
    path = tmp_path / 'test.eqx'
    config = {'format': 'lstm-stream-policy-v1', 'resumable': False, 'seed': 0,
              'model': {'hidden_width': 8, 'architecture': name}}
    save_checkpoint(path, (model, RunningStats.create()), config)
    loaded, _, _ = load_recurrent_policy(path)
    restored, _ = run_sequence(loaded, obs, loaded.initial_state((2,)), starts)
    np.testing.assert_allclose(restored[0], final[0], atol=1e-6)


@pytest.mark.parametrize('cls', [SeparateLSTMActorCritic, SeparateLSTMDeepEncoder, SeparateLSTMDeepHeads,
                                 SeparateLSTMDeepEncoderHeads])
def test_separate_actor_does_not_depend_on_critic_parameters(cls):
    import equinox as eqx
    model = cls(jax.random.PRNGKey(0), hidden_size=8)
    obs, state = jnp.ones(43), model.initial_state()
    mean, value, _ = model(obs, state)
    changed = eqx.tree_at(lambda m: m.critic.weight, model, jnp.zeros_like(model.critic.weight))
    mean2, _, _ = changed(obs, state)
    np.testing.assert_allclose(mean, mean2)


def test_combined_variant_independent_encoder_memory_and_heads():
    import equinox as eqx
    model = SeparateLSTMDeepEncoderHeads(jax.random.PRNGKey(7), hidden_size=8)
    obs = jnp.linspace(-1., 1., 43)
    state = (jnp.arange(16, dtype=jnp.float32) / 16, jnp.arange(16, dtype=jnp.float32) / 8)
    mean, value, (h, c) = model(obs, state)
    changed_critic = eqx.tree_at(lambda m: (m.critic_encoder2.weight, m.critic_hidden.weight), model,
        (jnp.zeros_like(model.critic_encoder2.weight), jnp.zeros_like(model.critic_hidden.weight)))
    mean2, value2, (h2, c2) = changed_critic(obs, state)
    np.testing.assert_allclose(mean, mean2)
    np.testing.assert_allclose(h[:8], h2[:8])
    np.testing.assert_allclose(c[:8], c2[:8])
    assert not np.isclose(float(value), float(value2))
    changed_actor = eqx.tree_at(lambda m: (m.actor_encoder2.weight, m.actor_hidden.weight), model,
        (jnp.zeros_like(model.actor_encoder2.weight), jnp.zeros_like(model.actor_hidden.weight)))
    _, value3, (h3, c3) = changed_actor(obs, state)
    np.testing.assert_allclose(value, value3)
    np.testing.assert_allclose(h[8:], h3[8:])
    np.testing.assert_allclose(c[8:], c3[8:])
