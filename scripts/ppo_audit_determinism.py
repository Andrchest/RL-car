#!/usr/bin/env python3
"""Compare equivalent repeated-action scan layouts on one difficult held-out map."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from env.maps.generator import generate_map
from env.robotaxi import RobotaxiEnv
from ppo_test_eval import load_policy
from ppo_behavior_audit import trace_episode


def grouped(policy, state, params):
    obs = RobotaxiEnv.get_observation(state, params)[0].as_vector()
    def outer(carry, _):
        state, obs, done = carry
        action = policy(obs)
        def inner(c, _):
            state, obs, done = c
            def active(_):
                observation, next_state, _, ended, _ = RobotaxiEnv.step(None, state, action, params)
                return next_state, observation.as_vector(), ended
            state, obs, done = jax.lax.cond(done, lambda _: c, active, None)
            return (state, obs, done), jnp.array([state.vehicle.x, state.vehicle.y, state.vehicle.v_long, state.vehicle.v_lat, state.episode_return])
        (state, obs, done), points = jax.lax.scan(inner, (state, obs, done), None, length=3)
        return (state, obs, done), points
    (state, _, _), samples = jax.lax.scan(outer, (state, obs, jnp.bool_(False)), None, length=params.max_episode_steps // 3)
    return state, samples.reshape((-1, 5))


def main():
    policy, params, _, _ = load_policy('/home/andreipc/IAEML/ppo-runs/equal-time-600s-128/best.eqx')
    _, state = RobotaxiEnv.init_params(None, generate_map(seed=300036, difficulty=2), params=params)
    end1, samples1 = eqx.filter_jit(trace_episode)(policy, state, params)
    end2, samples2 = eqx.filter_jit(grouped)(policy, state, params)
    a = np.stack([np.asarray(samples1['x']), np.asarray(samples1['y']), np.asarray(samples1['v_long']), np.asarray(samples1['v_lat'])], axis=1)
    b = np.asarray(samples2)[:, :4]
    diff = np.max(np.abs(a-b), axis=1)
    for tol in [0, 1e-6, 1e-4, 1e-2, 1.]:
        found = np.flatnonzero(diff > tol)
        print('tolerance', tol, 'first step', int(found[0]) if len(found) else None, 'max', float(diff.max()))
    print('audit:', bool(end1.goal_reached), int(end1.time), float(end1.episode_return))
    print('grouped:', bool(end2.goal_reached), int(end2.time), float(end2.episode_return))


if __name__ == '__main__': main()
