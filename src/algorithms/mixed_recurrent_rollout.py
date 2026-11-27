"""Recurrent rollout with independently resetting, mixed-level slots."""
import jax
import jax.numpy as jnp
from .mixed_curriculum import update_mixed_curriculum
from .normalization import normalize
from .ppo import sample_action
from .rollout import repeat_step


def collect_mixed_recurrent_rollout(step, observe, states, observations, memory, episode_starts,
                                    levels, curriculum, pool, offsets, lengths, key, model,
                                    normalizer, rollout_length, action_repeat=3, gamma=.999,
                                    clean_success=False):
    """Collect steps with a frozen policy; sample level and map per completed lane.

    Pool is flattened across five levels. Offsets and lengths identify each
    nonempty level's segment, allowing different pool sizes without padding.
    """
    def policy_step(carry, _):
        states, obs, memory, starts, levels, curriculum, key = carry
        key, action_key, level_key, map_key = jax.random.split(key, 4)
        memory = jax.tree_util.tree_map(lambda x: jnp.where(starts[:, None], 0., x), memory)
        normalized, _ = normalize(normalizer, obs)
        means, values, next_memory = jax.vmap(model)(normalized, memory)
        keys = jax.random.split(action_key, obs.shape[0])
        actions, pre_tanh, logp = jax.vmap(sample_action, in_axes=(0, 0, None))(keys, means, model.log_std)
        trans = jax.vmap(lambda s, o, a, level: repeat_step(
            lambda state, action: step(state, action, level), s, o, a, action_repeat, gamma))(
                states, obs, actions, levels)
        terminal_obs, _ = normalize(normalizer, trans.observation)
        _, next_values, _ = jax.vmap(model)(terminal_obs, next_memory)
        terminal, seeds = trans.state
        clean_goal = terminal.goal_reached & (terminal.collision_count == 0)
        curriculum_outcome = clean_goal if clean_success else terminal.goal_reached
        curriculum = update_mixed_curriculum(curriculum, trans.done, levels, curriculum_outcome,
                                             softmax_sampling=clean_success)
        logits = jnp.where(curriculum.probabilities > 0, jnp.log(curriculum.probabilities), -jnp.inf)
        new_levels = jax.random.categorical(level_key, logits, shape=levels.shape).astype(jnp.int32)
        draws = jax.random.uniform(map_key, levels.shape)
        indices = offsets[new_levels] + (draws * lengths[new_levels]).astype(jnp.int32)
        samples = jax.tree_util.tree_map(lambda x: x[indices], pool)
        def select(old, new):
            mask = trans.done.reshape(trans.done.shape + (1,) * (old.ndim - trans.done.ndim))
            return jnp.where(mask, new, old)
        reset_states = jax.tree_util.tree_map(select, trans.state, samples)
        reset_obs = jax.vmap(observe)(reset_states)
        next_obs = jnp.where(trans.done[:, None], reset_obs, trans.observation)
        next_memory = jax.tree_util.tree_map(lambda x: jnp.where(trans.done[:, None], 0., x), next_memory)
        data = {'obs': normalized, 'raw_obs': obs, 'pre_tanh': pre_tanh, 'old_log_prob': logp,
                'values': values, 'next_values': next_values, 'reward': trans.reward,
                'done': trans.done, 'truncated': trans.truncated, 'steps': trans.steps,
                'discount': trans.discount, 'terminal_obs': trans.observation,
                'memory_h': memory[0], 'memory_c': memory[1], 'episode_starts': starts,
                'map_indices': indices, 'level': levels, 'next_level': jnp.where(trans.done, new_levels, levels),
                'episode_map_index': seeds, 'episode_return': terminal.episode_return,
                'episode_collisions': terminal.collision_count, 'episode_time': terminal.sim_time,
                'episode_goal': terminal.goal_reached, 'episode_clean_goal': clean_goal}
        return (reset_states, next_obs, next_memory, trans.done, jnp.where(trans.done, new_levels, levels),
                curriculum, key), data
    return jax.lax.scan(policy_step, (states, observations, memory, episode_starts, levels, curriculum, key),
                        None, length=rollout_length)
