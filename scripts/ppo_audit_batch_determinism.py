#!/usr/bin/env python3
"""Inspect scan/batch-layout reproducibility on the same held-out trajectory."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import equinox as eqx
import jax
import numpy as np
from algorithms.evaluation import evaluate
from algorithms.map_pool import build_pool
from ppo_test_eval import load_policy
from ppo_behavior_audit import trace_episode


def main():
    policy, params, _, _ = load_policy('/home/andreipc/IAEML/ppo-runs/equal-time-600s-128/best.eqx')
    pool = build_pool([2], range(300030, 300040), params, split='previously-inspected-test')
    audit = eqx.filter_jit(jax.vmap(lambda state: trace_episode(policy, state, params)))
    prior = eqx.filter_jit(lambda policy, states: evaluate(policy, states, params))
    recordings = {}
    for label, indices, index in [('batch1', np.array([6]), 0), ('batch10', np.arange(10), 6)]:
        states = jax.tree_util.tree_map(lambda x: x[indices], pool.states)
        from env.robotaxi import RobotaxiEnv
        obs = jax.vmap(lambda s: RobotaxiEnv.get_observation(s, params)[0].as_vector())(states)
        print(label, 'initial observation', np.asarray(obs[index]).tolist(),
              'direct action', np.asarray(jax.vmap(policy)(obs)[index]).tolist(), flush=True)
        for repeat in range(2):
            end, trace = jax.device_get(audit(states))
            recordings[label] = {name: np.asarray(value[index]) for name, value in trace.items()}
            print(label, 'first action', recordings[label]['throttle'][0], recordings[label]['steering'][0], flush=True)
            eval_result = jax.device_get(prior(policy, states))
            print(label, 'repeat', repeat, 'audit', bool(end.goal_reached[index]), int(end.time[index]),
                  float(end.episode_return[index]), 'prior', bool(eval_result['goal_reached'][index]),
                  int(eval_result['steps'][index]), float(eval_result['episode_return'][index]), flush=True)
    for name in ('x', 'y', 'v_long', 'v_lat', 'throttle', 'steering'):
        diff = np.abs(recordings['batch1'][name] - recordings['batch10'][name])
        print(name, 'max difference', float(diff.max()), 'first >1e-5',
              next((int(i) for i in np.flatnonzero(diff > 1e-5)), None), flush=True)


if __name__ == '__main__': main()
