"""Truncated BPTT PPO over shuffled whole recurrent sequences."""
from __future__ import annotations
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from .ppo import gae, squashed_log_prob
from .recurrent_ppo import run_sequence


def make_sequence_batch(data, sequence_length=64, gae_lambda=.95, burn_in=0):
    """Build (sequence, time, lane-feature) chunks without crossing lanes."""
    t, lanes = data['done'].shape
    if t % sequence_length:
        raise ValueError('rollout length must be divisible by sequence length')
    discounts = data['discount'] * (~data['done'])
    advantages, targets = gae(data['reward'], data['values'], data['next_values'],
                              discounts, data['done'], gae_lambda)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    def chunks(x):
        x = x.reshape((t // sequence_length, sequence_length, lanes) + x.shape[2:])
        x = jnp.swapaxes(x, 1, 2)
        return x.reshape((-1, sequence_length) + x.shape[3:])
    result = {k: chunks(data[k]) for k in ('obs', 'pre_tanh', 'old_log_prob', 'episode_starts')}
    result['advantages'] = chunks(advantages)
    result['targets'] = chunks(targets)
    if burn_in < 0:
        raise ValueError('burn_in must be nonnegative')
    start = jnp.arange(0, t, sequence_length)
    memory_index = jnp.maximum(start - burn_in, 0)
    result['memory_h'] = data['memory_h'][memory_index].reshape((-1, data['memory_h'].shape[-1]))
    result['memory_c'] = data['memory_c'][memory_index].reshape((-1, data['memory_c'].shape[-1]))
    if burn_in:
        indices = start[:, None] - burn_in + jnp.arange(burn_in)[None, :]
        valid = indices >= 0
        safe = jnp.maximum(indices, 0)
        def burn_chunks(x):
            picked = x[safe]
            return jnp.swapaxes(picked, 1, 2).reshape((-1, burn_in) + x.shape[2:])
        result['burn_obs'] = burn_chunks(data['obs'])
        result['burn_starts'] = burn_chunks(data['episode_starts'])
        result['burn_valid'] = jnp.broadcast_to(valid[:, None, :], (len(start), lanes, burn_in)).reshape((-1, burn_in))
    return result


def recurrent_loss(model, batch, clip_epsilon=.2, value_coef=.5, entropy_coef=.01):
    obs = jnp.swapaxes(batch['obs'], 0, 1)
    starts = jnp.swapaxes(batch['episode_starts'], 0, 1)
    state = (batch['memory_h'], batch['memory_c'])
    if 'burn_obs' in batch:
        def burn_step(state, item):
            obs_i, starts_i, valid_i = item
            reset = starts_i & valid_i
            initial = jax.tree_util.tree_map(lambda x: jnp.where(reset[:, None], 0., x), state)
            _, _, next_state = jax.vmap(model)(obs_i, initial)
            state = jax.tree_util.tree_map(lambda new, old: jnp.where(valid_i[:, None], new, old), next_state, state)
            return state, None
        state, _ = jax.lax.scan(burn_step, state, (jnp.swapaxes(batch['burn_obs'], 0, 1),
                                  jnp.swapaxes(batch['burn_starts'], 0, 1),
                                  jnp.swapaxes(batch['burn_valid'], 0, 1)))
        state = jax.lax.stop_gradient(state)
    _, (means, values) = run_sequence(model, obs, state, starts)
    means, values = jnp.swapaxes(means, 0, 1), jnp.swapaxes(values, 0, 1)
    logp = jax.vmap(jax.vmap(squashed_log_prob, in_axes=(0, 0, None)), in_axes=(0, 0, None))(
        batch['pre_tanh'], means, model.log_std)
    log_ratio = logp - batch['old_log_prob']
    ratio = jnp.exp(log_ratio)
    adv = batch['advantages']
    policy = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1-clip_epsilon, 1+clip_epsilon) * adv))
    value = .5 * jnp.mean((values - batch['targets']) ** 2)
    entropy = -jnp.mean(ratio * logp)
    loss = policy + value_coef * value - entropy_coef * entropy
    return loss, {'policy_loss': policy, 'value_loss': value, 'entropy': entropy,
                  'approx_kl': jnp.mean((ratio - 1) - log_ratio),
                  'clip_fraction': jnp.mean((jnp.abs(ratio - 1) > clip_epsilon).astype(jnp.float32))}


def optimize_recurrent(model, opt_state, optimizer, data, key, *, sequence_length=64,
                       minibatch_sequences=16, num_epochs=4, burn_in=0):
    batch = make_sequence_batch(data, sequence_length, burn_in=burn_in)
    n = batch['obs'].shape[0]
    if n % minibatch_sequences:
        raise ValueError('number of sequences must be divisible by minibatch_sequences')
    def epoch(carry, _):
        model, state, key = carry
        key, subkey = jax.random.split(key)
        indices = jax.random.permutation(subkey, n).reshape((-1, minibatch_sequences))
        def update(carry, index):
            model, state = carry
            selected = jax.tree_util.tree_map(lambda x: x[index], batch)
            (loss, metrics), grads = eqx.filter_value_and_grad(recurrent_loss, has_aux=True)(model, selected)
            updates, state = optimizer.update(grads, state, eqx.filter(model, eqx.is_inexact_array))
            model = eqx.apply_updates(model, updates)
            return (model, state), {**metrics, 'total_loss': loss, 'grad_norm': optax.tree.norm(grads)}
        (model, state), metrics = jax.lax.scan(update, (model, state), indices)
        return (model, state, key), metrics
    (model, opt_state, key), metrics = jax.lax.scan(epoch, (model, opt_state, key), None, length=num_epochs)
    max_kl = jnp.max(metrics['approx_kl'])
    max_grad_norm = jnp.max(metrics['grad_norm'])
    metrics = jax.tree_util.tree_map(jnp.mean, metrics)
    metrics.update(max_minibatch_kl=max_kl, max_minibatch_grad_norm=max_grad_norm)
    metrics['finite'] = jnp.all(jnp.array([jnp.isfinite(x) for x in metrics.values()])) & jax.tree_util.tree_reduce(
        jnp.logical_and, jax.tree_util.tree_map(lambda x: jnp.all(jnp.isfinite(x)), eqx.filter(model, eqx.is_inexact_array)), initializer=jnp.asarray(True))
    return model, opt_state, metrics, key
