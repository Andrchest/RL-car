"""PPO optimization over a fixed time-major rollout."""
from __future__ import annotations
import equinox as eqx
import jax
import jax.numpy as jnp
from .ppo import gae, update_minibatch


def optimize_rollout(model, opt_state, optimizer, data, key, *, num_epochs=4,
                     minibatch_size=1024, gae_lambda=.95, clip_epsilon=.2,
                     value_coef=.5, entropy_coef=.01, bootstrap_timeout=False):
    """Optimize on shuffled minibatches, returning finite-update diagnostics.

    By default a 60-second Robotaxi time limit is a hard task horizon: both
    goal and timeout set bootstrap discount to zero. Set bootstrap_timeout for
    an artificial time limit; trace recursion still stops at every boundary.
    """
    done = data['done']
    mask = data.get('valid', jnp.ones_like(done, dtype=jnp.bool_))
    terminal = done & ~(data['truncated'] & bootstrap_timeout)
    discounts = data['discount'] * (~terminal) * mask
    advantages, targets = gae(jnp.where(mask, data['reward'], 0.),
                              jnp.where(mask, data['values'], 0.),
                              jnp.where(mask, data['next_values'], 0.),
                              discounts, done | ~mask, gae_lambda)
    count = jnp.maximum(jnp.sum(mask), 1)
    advantage_mean = jnp.sum(jnp.where(mask, advantages, 0.)) / count
    advantage_std = jnp.sqrt(jnp.sum(jnp.where(mask, (advantages - advantage_mean) ** 2, 0.)) / count)
    normalized = (advantages - advantage_mean) / (advantage_std + 1e-8)
    n = advantages.size
    if n % minibatch_size:
        raise ValueError('rollout size must be divisible by minibatch size')
    batch = {'obs': data['obs'].reshape(n, -1),
             'pre_tanh': data['pre_tanh'].reshape(n, -1),
             'old_log_prob': data['old_log_prob'].reshape(n),
             'advantages': normalized.reshape(n), 'targets': targets.reshape(n),
             'mask': mask.reshape(n)}
    minibatches = n // minibatch_size
    model_arrays, model_static = eqx.partition(model, eqx.is_array)

    def epoch(carry, _):
        arrays, state, key, valid = carry
        key, shuffle_key = jax.random.split(key)
        indices = jax.random.permutation(shuffle_key, n).reshape(minibatches, minibatch_size)
        def one_minibatch(carry, index):
            arrays, state, valid = carry
            selected = jax.tree_util.tree_map(lambda x: x[index], batch)
            new_model, new_state, metrics = update_minibatch(eqx.combine(arrays, model_static), state, optimizer,
                selected, clip_epsilon, value_coef, entropy_coef)
            new_arrays, _ = eqx.partition(new_model, eqx.is_array)
            good = valid & metrics['finite']
            apply = good & jnp.any(selected['mask'])
            arrays = jax.tree_util.tree_map(lambda old, new: jnp.where(apply, new, old), arrays, new_arrays)
            state = jax.tree_util.tree_map(lambda old, new: jnp.where(apply, new, old), state, new_state)
            return (arrays, state, good), metrics
        (arrays, state, valid), metrics = jax.lax.scan(one_minibatch, (arrays, state, valid), indices)
        return (arrays, state, key, valid), metrics

    (arrays, opt_state, key, finite), metrics = jax.lax.scan(
        epoch, (model_arrays, opt_state, key, jnp.asarray(True)), None, length=num_epochs)
    model = eqx.combine(arrays, model_static)
    metrics = jax.tree_util.tree_map(jnp.mean, metrics)
    def masked_var(x):
        mean = jnp.sum(jnp.where(mask, x, 0.)) / count
        return jnp.sum(jnp.where(mask, (x - mean) ** 2, 0.)) / count
    variance = masked_var(targets)
    explained = jnp.where(variance > 1e-8, 1 - masked_var(targets - data['values']) / variance, 0.)
    metrics.update(finite=finite, advantage_mean=advantage_mean, advantage_std=advantage_std,
                   value_explained_variance=explained)
    return model, opt_state, metrics, key
