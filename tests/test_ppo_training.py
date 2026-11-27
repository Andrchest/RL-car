import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import optax

from algorithms.ppo import ActorCritic
from algorithms.training import optimize_rollout


def test_masked_ppo_loss_ignores_invalid_samples():
    from algorithms.ppo import ppo_loss
    model = ActorCritic(jax.random.PRNGKey(0), hidden_width=16)
    batch = {'obs': jnp.zeros((2, 43)), 'pre_tanh': jnp.zeros((2, 2)),
             'old_log_prob': jnp.zeros(2), 'advantages': jnp.array([1., 1.]),
             'targets': jnp.array([0., 0.]), 'mask': jnp.array([True, False])}
    loss1, _ = ppo_loss(model, batch)
    changed = dict(batch, obs=batch['obs'].at[1].set(100),
                   targets=jnp.array([0., 1000.]), advantages=jnp.array([1., -1000.]))
    loss2, _ = ppo_loss(model, changed)
    np.testing.assert_allclose(loss1, loss2, atol=1e-7)


def test_empty_minibatch_does_not_advance_adam():
    model = ActorCritic(jax.random.PRNGKey(0), hidden_width=16)
    opt = optax.adam(.0003)
    state = opt.init(eqx.filter(model, eqx.is_inexact_array))
    data = dict(obs=jnp.zeros((2, 1, 43)), pre_tanh=jnp.zeros((2, 1, 2)),
                old_log_prob=jnp.zeros((2, 1)), values=jnp.zeros((2, 1)),
                next_values=jnp.zeros((2, 1)), reward=jnp.zeros((2, 1)),
                done=jnp.zeros((2, 1), dtype=bool), truncated=jnp.zeros((2, 1), dtype=bool),
                discount=jnp.full((2, 1), .99), valid=jnp.zeros((2, 1), dtype=bool))
    model2, state2, metrics, _ = optimize_rollout(model, state, opt, data, jax.random.PRNGKey(3), num_epochs=1, minibatch_size=1)
    for a, b in zip(jax.tree_util.tree_leaves((model, state)), jax.tree_util.tree_leaves((model2, state2))):
        np.testing.assert_array_equal(a, b)
    assert bool(metrics['finite'])


def test_jitted_updates_use_minibatches_and_change_both_networks():
    model = ActorCritic(jax.random.PRNGKey(0), hidden_width=16)
    obs = jnp.ones((4, 2, 43), jnp.float32) * .1
    flat = obs.reshape(-1, 43)
    means, values = jax.vmap(model)(flat)
    from algorithms.ppo import squashed_log_prob
    pre = jnp.zeros((8, 2))
    logs = jax.vmap(squashed_log_prob, in_axes=(0, 0, None))(pre, means, model.log_std)
    data = dict(obs=obs, pre_tanh=pre.reshape(4, 2, 2), old_log_prob=logs.reshape(4, 2),
                values=values.reshape(4, 2), next_values=jnp.zeros((4, 2)),
                reward=jnp.arange(8, dtype=jnp.float32).reshape(4, 2),
                done=jnp.zeros((4, 2), dtype=bool), truncated=jnp.zeros((4, 2), dtype=bool),
                discount=jnp.full((4, 2), .99))
    optimizer = optax.chain(optax.clip_by_global_norm(.5), optax.adam(.0003))
    state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    run = eqx.filter_jit(lambda model, state, key: optimize_rollout(
        model, state, optimizer, data, key, num_epochs=2, minibatch_size=4))
    updated, _, metrics, _ = run(model, state, jax.random.PRNGKey(3))
    assert bool(metrics['finite'])
    assert not np.array_equal(model.actor.layers[0].weight, updated.actor.layers[0].weight)
    assert not np.array_equal(model.critic.layers[0].weight, updated.critic.layers[0].weight)
    assert all(np.isfinite(np.asarray(value)).all() for value in metrics.values())
