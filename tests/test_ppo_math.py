import numpy as np
import pytest
import jax
import jax.numpy as jnp
import equinox as eqx

from algorithms.ppo import ActorCritic, gaussian_log_prob, squashed_log_prob, sample_action, gae, ppo_loss, update_minibatch


def test_gaussian_and_squashing():
    z = jnp.array([0., 1.])
    actual = gaussian_log_prob(z, jnp.zeros(2), jnp.zeros(2))
    np.testing.assert_allclose(actual, -np.log(2 * np.pi) - .5, rtol=1e-6)
    assert np.isfinite(squashed_log_prob(jnp.array([40., -40.]), jnp.zeros(2), jnp.zeros(2)))
    action, sample, logp = sample_action(jax.random.PRNGKey(9), jnp.zeros(2), jnp.zeros(2))
    assert np.all(np.abs(action) <= 1)
    np.testing.assert_allclose(logp, squashed_log_prob(sample, jnp.zeros(2), jnp.zeros(2)))


@pytest.mark.parametrize('width', [128, 192, 256])
def test_network(width):
    model = ActorCritic(jax.random.PRNGKey(0), hidden_width=width)
    mean, value = model(jnp.zeros(43))
    assert mean.shape == (2,) and value.shape == ()
    assert jnp.all(jnp.isfinite(mean)) and jnp.isfinite(value)
    assert jnp.all(jnp.abs(jnp.tanh(mean)) <= 1)


@pytest.mark.parametrize('width', [128, 192, 256])
def test_update_and_checkpoint(width, tmp_path):
    optax = pytest.importorskip('optax')
    model = ActorCritic(jax.random.PRNGKey(1), hidden_width=width)
    obs = jnp.ones((8, 43)) * .1
    means, values = jax.vmap(model)(obs)
    samples = jnp.zeros((8, 2))
    logp = jax.vmap(squashed_log_prob, in_axes=(0, 0, None))(samples, means, model.log_std)
    batch = dict(obs=obs, pre_tanh=samples, old_log_prob=logp,
                 advantages=jnp.ones(8), targets=values + 1)
    optimizer = optax.chain(optax.clip_by_global_norm(.5), optax.adam(.0003))
    state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    updated, state, metrics = eqx.filter_jit(update_minibatch)(model, state, optimizer, batch)
    assert metrics['finite']
    assert not np.array_equal(model.actor.layers[0].weight, updated.actor.layers[0].weight)
    assert not np.array_equal(model.critic.layers[0].weight, updated.critic.layers[0].weight)
    path = tmp_path / 'policy.eqx'
    eqx.tree_serialise_leaves(path, updated)
    restored = eqx.tree_deserialise_leaves(path, model)
    np.testing.assert_allclose(updated.actor(obs[0]), restored.actor(obs[0]))


def test_gae_no_leak_and_bootstrap():
    # Transition 1 is a truncation: bootstrap from terminal observation but
    # do not carry GAE into the next episode.
    rewards = jnp.array([1., 2., 9.])
    values = jnp.array([.5, .7, 1.])
    next_values = jnp.array([.7, 3., 0.])
    discounts = jnp.array([.9, .9, 0.])
    boundaries = jnp.array([False, True, True])
    advantages, targets = gae(rewards, values, next_values, discounts, boundaries, .8)
    delta1 = 2 + .9 * 3 - .7
    np.testing.assert_allclose(advantages, [1 + .9 * .7 - .5 + .9 * .8 * delta1, delta1, 8.], rtol=1e-6)
    np.testing.assert_allclose(targets, advantages + values)


def test_policy_clipping_and_importance_ratio():
    model = ActorCritic(jax.random.PRNGKey(3), hidden_width=128)
    obs = jnp.zeros((2, 43))
    means, values = jax.vmap(model)(obs)
    z = jnp.zeros((2, 2))
    current = jax.vmap(squashed_log_prob, in_axes=(0, 0, None))(z, means, model.log_std)
    ratios = jnp.array([1.5, .5])
    batch = dict(obs=obs, pre_tanh=z, old_log_prob=current - jnp.log(ratios),
                 advantages=jnp.array([1., -1.]), targets=values)
    _, metrics = ppo_loss(model, batch, entropy_coef=0.)
    # min(1.5, 1.2) for positive advantage; min(-.5, -.8) for negative.
    np.testing.assert_allclose(metrics['policy_loss'], -.2, atol=1e-6)
    np.testing.assert_allclose(metrics['clip_fraction'], 1., atol=1e-6)


def test_loss_gradient_and_clipping():
    model = ActorCritic(jax.random.PRNGKey(0), hidden_width=128)
    obs = jnp.ones((4, 43)) * .1
    means, values = jax.vmap(model)(obs)
    samples = jnp.zeros((4, 2))
    old = jax.vmap(squashed_log_prob, in_axes=(0, 0, None))(samples, means, model.log_std)
    batch = dict(obs=obs, pre_tanh=samples, old_log_prob=old, advantages=jnp.array([1., -1., 1., -1.]), targets=values + 1.)
    (loss, metrics), grad = eqx.filter_value_and_grad(ppo_loss, has_aux=True)(model, batch)
    assert np.isfinite(loss)
    assert np.isfinite(metrics['approx_kl'])
    assert all(np.all(np.isfinite(x)) for x in jax.tree_util.tree_leaves(grad) if eqx.is_array(x))
    assert float(metrics['clip_fraction']) == 0.
