"""Deterministic recurrent validation with independent memory per episode."""
import jax
import jax.numpy as jnp
from .normalization import normalize
from .rollout import repeat_step, robotaxi_step
from env.robotaxi import RobotaxiEnv


def evaluate_recurrent(model, normalizer, states, params, action_repeat=3):
    def one(state):
        obs = RobotaxiEnv.get_observation(state, params)[0].as_vector()
        memory = model.initial_state()
        def body(carry, _):
            state, obs, memory, finished, speed_sum, steps = carry
            def run(_):
                normalized, _ = normalize(normalizer, obs)
                mean, _, next_memory = model(normalized, memory)
                action = jnp.tanh(mean)
                def step(wrapped, action):
                    state, total, count = wrapped
                    obs, state, reward, done, truncated = robotaxi_step(state, action, params)
                    return obs, (state, total + state.vehicle.speed, count + 1), reward, done, truncated
                transition = repeat_step(step, (state, speed_sum, steps), obs, action, action_repeat, 1.)
                new_state, new_speed_sum, new_steps = transition.state
                return new_state, transition.observation, next_memory, transition.done, new_speed_sum, new_steps
            return jax.lax.cond(finished, lambda _: carry, run, operand=None), None
        rounds = (params.max_episode_steps + action_repeat - 1) // action_repeat
        (state, _, _, finished, total, steps), _ = jax.lax.scan(
            body, (state, obs, memory, jnp.bool_(False), jnp.float32(0), jnp.int32(0)), None, length=rounds)
        return {'goal_reached': state.goal_reached, 'sim_time': state.sim_time,
                'collisions': state.collision_count, 'mean_speed': total / jnp.maximum(steps, 1),
                'episode_return': state.episode_return, 'completed': finished}
    return jax.vmap(one)(states)


def evaluate_recurrent_batched(model, normalizer, states, params, action_repeat=3):
    """Validate independent episodes with a batched policy outside per-lane conditionals.

    Numerical trajectories can differ slightly from ``evaluate_recurrent``:
    XLA may use different matrix kernels. Finished lanes retain their final
    state and counters, including when another lane continues to run.
    """
    count = jax.tree_util.tree_leaves(states)[0].shape[0]
    obs = jax.vmap(lambda s: RobotaxiEnv.get_observation(s, params)[0].as_vector())(states)
    memory = model.initial_state((count,))

    def physics(state, observation, action, speed, steps):
        def step(wrapped, action):
            state, total, count = wrapped
            obs, state, reward, done, truncated = robotaxi_step(state, action, params)
            return obs, (state, total + state.vehicle.speed, count + 1), reward, done, truncated
        transition = repeat_step(step, (state, speed, steps), observation, action, action_repeat, 1.)
        new_state, new_speed, new_steps = transition.state
        return new_state, transition.observation, transition.done, new_speed, new_steps

    def body(carry, _):
        state, observation, memory, finished, speed, steps = carry
        normalized = jax.vmap(lambda x: normalize(normalizer, x)[0])(observation)
        mean, _, next_memory = jax.vmap(model)(normalized, memory)
        next_state, next_obs, next_done, next_speed, next_steps = jax.vmap(physics)(
            state, observation, jnp.tanh(mean), speed, steps)
        def keep(old, new):
            mask = finished.reshape(finished.shape + (1,) * (old.ndim - 1))
            return jnp.where(mask, old, new)
        return (jax.tree_util.tree_map(keep, state, next_state), keep(observation, next_obs),
                jax.tree_util.tree_map(keep, memory, next_memory), finished | next_done,
                keep(speed, next_speed), keep(steps, next_steps)), None

    initial = (states, obs, memory, jnp.zeros(count, dtype=bool),
               jnp.zeros(count, dtype=jnp.float32), jnp.zeros(count, dtype=jnp.int32))
    rounds = (params.max_episode_steps + action_repeat - 1) // action_repeat
    (state, _, _, finished, total, steps), _ = jax.lax.scan(body, initial, None, length=rounds)
    return {'goal_reached': state.goal_reached, 'sim_time': state.sim_time,
            'collisions': state.collision_count, 'mean_speed': total / jnp.maximum(steps, 1),
            'episode_return': state.episode_return, 'completed': finished}
