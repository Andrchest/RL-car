"""Terminal-safe recurrent rollout; one memory state per environment lane."""
from __future__ import annotations
import jax
import jax.numpy as jnp
from .normalization import normalize
from .ppo import sample_action
from .rollout import batch_reset, repeat_step


def collect_recurrent_rollout(step, observe, states, observations, memory, episode_starts,
                              pool, key, model, normalizer, rollout_length,
                              action_repeat=3, gamma=.999):
    """Gather time-major experience and carry live memory across rollouts.

    `memory` is the state before processing the current observation. Stored
    states are inputs for truncated BPTT; episode_starts masks reset boundaries.
    Terminal next values use terminal observations and pre-reset memory.
    """
    def policy_step(carry, _):
        states, obs, memory, starts, key = carry
        key, action_key, reset_key = jax.random.split(key, 3)
        memory = jax.tree_util.tree_map(lambda x: jnp.where(starts[:, None], 0., x), memory)
        normalized, _ = normalize(normalizer, obs)
        means, values, next_memory = jax.vmap(model)(normalized, memory)
        keys = jax.random.split(action_key, obs.shape[0])
        actions, pre_tanh, logp = jax.vmap(sample_action, in_axes=(0, 0, None))(
            keys, means, model.log_std)
        trans = jax.vmap(lambda s, o, a: repeat_step(
            step, s, o, a, action_repeat, gamma))(states, obs, actions)
        terminal_obs, _ = normalize(normalizer, trans.observation)
        _, next_values, _ = jax.vmap(model)(terminal_obs, next_memory)
        reset_states, indices, _ = batch_reset(trans.state, trans.done, pool, reset_key)
        reset_obs = jax.vmap(observe)(reset_states)
        next_obs = jnp.where(trans.done[:, None], reset_obs, trans.observation)
        next_memory = jax.tree_util.tree_map(
            lambda x: jnp.where(trans.done[:, None], 0., x), next_memory)
        data = {'obs': normalized, 'raw_obs': obs, 'pre_tanh': pre_tanh,
                'old_log_prob': logp, 'values': values, 'next_values': next_values,
                'reward': trans.reward, 'done': trans.done, 'truncated': trans.truncated,
                'steps': trans.steps, 'discount': trans.discount, 'terminal_obs': trans.observation,
                'memory_h': memory[0], 'memory_c': memory[1], 'episode_starts': starts,
                'map_indices': indices}
        if isinstance(trans.state, tuple) and len(trans.state) == 2 and hasattr(trans.state[0], 'goal_reached'):
            terminal, seeds = trans.state
            data.update(episode_map_index=seeds, episode_return=terminal.episode_return,
                        episode_collisions=terminal.collision_count, episode_time=terminal.sim_time,
                        episode_goal=terminal.goal_reached)
        return (reset_states, next_obs, next_memory, trans.done, key), data
    return jax.lax.scan(policy_step, (states, observations, memory, episode_starts, key),
                        None, length=rollout_length)
