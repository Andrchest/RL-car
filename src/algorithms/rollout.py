"""JAX environment transitions with terminal-safe action repetition and resets."""
from __future__ import annotations
from typing import NamedTuple
import jax
import jax.numpy as jnp
from env.robotaxi import RobotaxiEnv
from .normalization import normalize
from .ppo import sample_action


class RepeatedTransition(NamedTuple):
    observation: jax.Array
    state: object
    reward: jax.Array
    done: jax.Array
    truncated: jax.Array
    steps: jax.Array
    discount: jax.Array


def robotaxi_step(state, action, params):
    obs, state, reward, done, info = RobotaxiEnv.step(None, state, action, params)
    return obs.as_vector(), state, reward, done, info['truncated']


def repeat_step(step, state, observation, action, action_repeat, gamma, max_steps=None):
    """Repeat action, returning the final *pre-reset* observation and state.

    Rewards are discounted by gamma**(1/action_repeat) per physical step.
    ``discount`` is the continuation discount for the actual step count;
    callers must separately mask bootstrap for true termination and stop GAE
    recursion on every episode boundary, including truncation.
    """
    gamma_physics = jnp.asarray(gamma, jnp.float32) ** (1. / action_repeat)
    initial = (observation, state, jnp.float32(0), jnp.bool_(False),
               jnp.bool_(False), jnp.int32(0))

    def substep(carry, _):
        obs, s, reward, done, truncated, steps = carry
        def active(_):
            next_obs, next_state, r, ended, cut = step(s, action)
            return (next_obs, next_state, reward + gamma_physics ** steps * r,
                    ended, cut, steps + 1)
        blocked = done if max_steps is None else (done | (steps >= max_steps))
        next_carry = jax.lax.cond(blocked, lambda _: carry, active, operand=None)
        return next_carry, None

    (obs, state, reward, done, truncated, steps), _ = jax.lax.scan(
        substep, initial, None, length=action_repeat)
    return RepeatedTransition(obs, state, reward, done, truncated, steps,
                              gamma_physics ** steps)


def batch_reset(states, done, initial_state_pool, key, probabilities=None):
    """Sample independently per lane, replacing only finished states.

    The caller must first preserve terminal observations and episode metrics.
    The pool is a leading-axis batch of preconstructed initial state pytrees.
    """
    next_key, sample_key = jax.random.split(key)
    pool_size = jax.tree_util.tree_leaves(initial_state_pool)[0].shape[0]
    if probabilities is None:
        indices = jax.random.randint(sample_key, done.shape, 0, pool_size)
    else:
        indices = jax.random.choice(sample_key, pool_size, shape=done.shape, p=probabilities)
    samples = jax.tree_util.tree_map(lambda x: x[indices], initial_state_pool)
    def select(old, new):
        mask = done.reshape(done.shape + (1,) * (old.ndim - done.ndim))
        return jnp.where(mask, new, old)
    return jax.tree_util.tree_map(select, states, samples), indices, next_key


def collect_rollout(step, observe, states, observations, pool, key, model,
                    normalizer, rollout_length, action_repeat, gamma, probabilities=None,
                    remaining_budget=None):
    """Collect time-major transitions using scan and independent lane keys.

    Normalizer is frozen over the rollout, so log-probability ratios compare
    identical inputs. Terminal observations are evaluated before resetting.
    """
    def policy_step(carry, _):
        states, obs, key, budget = carry
        key, action_key, reset_key = jax.random.split(key, 3)
        norm_obs, _ = normalize(normalizer, obs)
        means, values = jax.vmap(model)(norm_obs)
        keys = jax.random.split(action_key, obs.shape[0])
        actions, pre_tanh, logp = jax.vmap(sample_action, in_axes=(0, 0, None))(
            keys, means, model.log_std)
        if remaining_budget is None:
            trans = jax.vmap(lambda s, o, a: repeat_step(
                step, s, o, a, action_repeat, gamma))(states, obs, actions)
        else:
            # Allocate at most the remaining physical-step budget across lanes;
            # early terminal transitions leave unused steps for later scan rows.
            limits = jnp.clip(budget - action_repeat * jnp.arange(obs.shape[0]), 0, action_repeat)
            trans = jax.vmap(lambda s, o, a, limit: repeat_step(
                step, s, o, a, action_repeat, gamma, max_steps=limit))(states, obs, actions, limits)
        norm_terminal, _ = normalize(normalizer, trans.observation)
        _, next_values = jax.vmap(model)(norm_terminal)
        reset_states, indices, _ = batch_reset(trans.state, trans.done, pool, reset_key, probabilities)
        reset_obs = jax.vmap(observe)(reset_states)
        next_obs = jnp.where(trans.done[:, None], reset_obs, trans.observation)
        data = {'obs': norm_obs, 'raw_obs': obs, 'action': actions, 'pre_tanh': pre_tanh,
                'old_log_prob': logp, 'values': values, 'next_values': next_values,
                'reward': trans.reward, 'done': trans.done, 'truncated': trans.truncated,
                'steps': trans.steps, 'discount': trans.discount,
                'terminal_obs': trans.observation, 'map_indices': indices}
        # Training may wrap a RobotaxiState with its pool index. Preserve the
        # completed episode's identity and counters before the lane is reset.
        if isinstance(trans.state, tuple) and len(trans.state) == 2 and hasattr(trans.state[0], 'goal_reached'):
            terminal_state, old_map_indices = trans.state
            data.update(episode_map_index=old_map_indices, episode_return=terminal_state.episode_return,
                        episode_collisions=terminal_state.collision_count,
                        episode_time=terminal_state.sim_time, episode_goal=terminal_state.goal_reached)
        if remaining_budget is not None:
            data['valid'] = trans.steps > 0
            budget = budget - jnp.sum(trans.steps)
        return (reset_states, next_obs, key, budget), data
    initial_budget = jnp.int32(0) if remaining_budget is None else jnp.asarray(remaining_budget, jnp.int32)
    (states, observations, key, _), data = jax.lax.scan(
        policy_step, (states, observations, key, initial_budget), None, length=rollout_length)
    return (states, observations, key), data
