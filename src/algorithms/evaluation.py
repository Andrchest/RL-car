"""Deterministic evaluation, independent of training map sampling."""
from __future__ import annotations
import jax
import jax.numpy as jnp
from .rollout import repeat_step, robotaxi_step
from env.robotaxi import RobotaxiEnv


def evaluate(policy, states, params, action_repeat=3):
    """Evaluate each initial state through the actual episode horizon.

    Returns one row per map. The reward is the undiscounted environment
    episode_return; failed episodes report NaN time-to-goal rather than a
    fabricated time. No normalization statistics are updated.
    """
    def one(state):
        obs = RobotaxiEnv.get_observation(state, params)[0].as_vector()
        def body(carry, _):
            state, obs, finished, speed_sum, speed_steps = carry
            def run(_):
                action = policy(obs)
                def step_with_speed(wrapped, a):
                    s, total, count = wrapped
                    next_obs, next_state, reward, done, truncated = robotaxi_step(s, a, params)
                    return next_obs, (next_state, total + next_state.vehicle.speed, count + 1), reward, done, truncated
                transition = repeat_step(step_with_speed, (state, speed_sum, speed_steps),
                                         obs, action, action_repeat, 1.)
                new_state, total, count = transition.state
                return new_state, transition.observation, transition.done, total, count
            return jax.lax.cond(finished, lambda _: carry, run, operand=None), None
        rounds = (params.max_episode_steps + action_repeat - 1) // action_repeat
        (state, _, finished, speed_sum, speed_steps), _ = jax.lax.scan(
            body, (state, obs, jnp.bool_(False), jnp.float32(0), jnp.int32(0)), None, length=rounds)
        return {'goal_reached': state.goal_reached, 'episode_return': state.episode_return,
                'steps': state.time, 'sim_time': state.sim_time,
                'time_to_goal': jnp.where(state.goal_reached, state.sim_time, jnp.nan),
                'collisions': state.collision_count, 'completed': finished,
                'mean_speed': speed_sum / jnp.maximum(speed_steps, 1),
                'final_goal_distance': state.prev_goal_distance}
    return jax.vmap(one)(states)
