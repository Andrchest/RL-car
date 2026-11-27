"""Pure JAX/Equinox building blocks for clipped PPO.

Log probabilities use stored pre-tanh samples; the stable Jacobian remains
finite even when floating-point tanh saturates to exactly one.
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp


class ActorCritic(eqx.Module):
    actor: eqx.nn.MLP
    critic: eqx.nn.MLP
    log_std: jax.Array

    def __init__(self, key, hidden_width=128, obs_size=43, action_size=2, log_std_init=0.0):
        actor_key, critic_key = jax.random.split(key)
        self.actor = eqx.nn.MLP(obs_size, action_size, hidden_width, depth=2,
                                activation=jax.nn.tanh, key=actor_key)
        self.critic = eqx.nn.MLP(obs_size, 1, hidden_width, depth=2,
                                 activation=jax.nn.tanh, key=critic_key)
        self.log_std = jnp.full((action_size,), log_std_init, dtype=jnp.float32)

    def __call__(self, observation):
        return self.actor(observation), self.critic(observation)[0]


def gaussian_log_prob(pre_tanh, mean, log_std):
    return jnp.sum(-0.5 * ((pre_tanh - mean) * jnp.exp(-log_std)) ** 2
                   - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


def squashed_log_prob(pre_tanh, mean, log_std):
    # log(1 - tanh(x)^2) = 2(log 2 - x - softplus(-2x)).
    log_jacobian = 2 * (jnp.log(2.) - pre_tanh - jax.nn.softplus(-2 * pre_tanh))
    return gaussian_log_prob(pre_tanh, mean, log_std) - jnp.sum(log_jacobian, axis=-1)


def sample_action(key, mean, log_std):
    pre_tanh = mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)
    return jnp.tanh(pre_tanh), pre_tanh, squashed_log_prob(pre_tanh, mean, log_std)


def gae(rewards, values, next_values, discounts, episode_boundaries, gae_lambda):
    """Return advantages and targets, independently masking bootstrap and trace.

    discounts is zero on true termination, gamma**duration otherwise; a time
    limit can bootstrap while episode_boundaries still prevents trace leakage.
    Arrays are time-major with arbitrary trailing batch dimensions.
    """
    deltas = rewards + discounts * next_values - values
    def backward(carry, item):
        delta, discount, boundary = item
        result = delta + discount * gae_lambda * (1 - boundary.astype(delta.dtype)) * carry
        return result, result
    _, advantages = jax.lax.scan(backward, jnp.zeros_like(values[0]),
                                 (deltas, discounts, episode_boundaries), reverse=True)
    return advantages, advantages + values


def ppo_loss(model, batch, clip_epsilon=0.2, value_coef=0.5, entropy_coef=0.01):
    means, values = jax.vmap(model)(batch['obs'])
    logp = jax.vmap(squashed_log_prob, in_axes=(0, 0, None))(
        batch['pre_tanh'], means, model.log_std)
    log_ratio = logp - batch['old_log_prob']
    ratio = jnp.exp(log_ratio)
    adv = batch['advantages']
    mask = batch.get('mask', jnp.ones_like(adv)).astype(adv.dtype)
    denominator = jnp.maximum(jnp.sum(mask), 1.)
    def mean(x): return jnp.sum(jnp.where(mask > 0, x, 0.)) / denominator
    policy_loss = -mean(jnp.minimum(ratio * adv,
        jnp.clip(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * adv))
    value_loss = 0.5 * mean(jnp.square(values - batch['targets']))
    # Monte Carlo cross-entropy estimated on old-policy samples with importance
    # weighting; gradients include the current log-density and ratio.
    entropy = -mean(ratio * logp)
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
    return loss, {'policy_loss': policy_loss, 'value_loss': value_loss,
                  'entropy': entropy, 'approx_kl': mean((ratio - 1) - log_ratio),
                  'clip_fraction': mean((jnp.abs(ratio - 1) > clip_epsilon).astype(jnp.float32))}


def update_minibatch(model, opt_state, optimizer, batch, clip_epsilon=0.2,
                     value_coef=0.5, entropy_coef=0.01):
    """Perform one Optax update; callers must reject non-finite diagnostics."""
    import optax
    (loss, metrics), grads = eqx.filter_value_and_grad(ppo_loss, has_aux=True)(
        model, batch, clip_epsilon, value_coef, entropy_coef)
    grad_norm = optax.tree.norm(grads)
    updates, next_opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
    next_model = eqx.apply_updates(model, updates)
    finite = jnp.isfinite(loss) & jnp.isfinite(grad_norm)
    finite = finite & jax.tree_util.tree_reduce(
        jnp.logical_and, jax.tree_util.tree_map(lambda x: jnp.all(jnp.isfinite(x)),
                                                eqx.filter(next_model, eqx.is_inexact_array)),
        initializer=jnp.asarray(True))
    return next_model, next_opt_state, {**metrics, 'total_loss': loss,
                                          'grad_norm': grad_norm, 'finite': finite}
