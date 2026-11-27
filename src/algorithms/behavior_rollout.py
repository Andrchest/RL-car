"""Fixed-horizon per-external-step diagnostic rollouts without modifying physics."""
import jax
import jax.numpy as jnp
from env.robotaxi import RobotaxiEnv


def trace_episode(policy, state, params, action_repeat=3):
    obs = RobotaxiEnv.get_observation(state, params)[0].as_vector()
    def body(carry, i):
        state, obs, done, old_action = carry
        action = jax.lax.cond(i % action_repeat == 0, lambda _: policy(obs), lambda _: old_action, operand=None)
        def step(_):
            observation, next_state, _, finished, info = RobotaxiEnv.step(None, state, action, params)
            return next_state, observation.as_vector(), finished, info
        def frozen(_):
            observation, next_state, _, _, info = RobotaxiEnv.step(None, state, action, params)
            return next_state, observation.as_vector(), done, info
        new_state, new_obs, new_done, info = jax.lax.cond(done, frozen, step, operand=None)
        data = {'contact_count': info['contact_count'], 'contact_impulse': info['contact_impulse'],
                'v_long': info['v_long'], 'v_lat': info['v_lat'], 'speed': info['speed'],
                'x': info['x'], 'y': info['y'], 'goal_distance': info['goal_distance'],
                'throttle': action[0], 'steering': action[1]}
        return (new_state, new_obs, done | new_done, action), data
    (end, _, _, _), trace = jax.lax.scan(body, (state, obs, jnp.bool_(False), jnp.zeros(2)),
                                        jnp.arange(params.max_episode_steps))
    return end, trace
