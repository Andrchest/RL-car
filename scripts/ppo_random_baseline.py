#!/usr/bin/env python3
"""Evaluate reproducible random actions on held-out test maps, tracking in MLflow."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from algorithms.map_pool import build_pool
from algorithms.rollout import repeat_step, robotaxi_step
from algorithms.selection import summarize_levels
from env.robotaxi import RobotaxiEnv, RobotaxiParams
from tracking.mlflow_tracker import tracked_run, check_server


def random_evaluate(states, keys, params):
    def one(state, key):
        obs = RobotaxiEnv.get_observation(state, params)[0].as_vector()
        def body(carry, _):
            state, obs, done, key = carry
            key, sample = jax.random.split(key)
            action = jax.random.uniform(sample, (2,), minval=jnp.array([-1., -.7]), maxval=jnp.array([1., .7]))
            def run(_):
                t = repeat_step(lambda s, a: robotaxi_step(s, a, params), state, obs, action, 3, 1.)
                return t.state, t.observation, t.done
            s, o, d = jax.lax.cond(done, lambda _: (state, obs, done), run, operand=None)
            return (s, o, d, key), None
        (state, _, done, _), _ = jax.lax.scan(body, (state, obs, jnp.bool_(False), key), None,
                                               length=(params.max_episode_steps + 2) // 3)
        return {'goal_reached': state.goal_reached, 'episode_return': state.episode_return,
                'time_to_goal': jnp.where(state.goal_reached, state.sim_time, jnp.nan),
                'collisions': state.collision_count, 'completed': done}
    return jax.vmap(one)(states, keys)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--maps-per-level', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=10)
    p.add_argument('--seed', type=int, default=12345)
    args = p.parse_args()
    if min(args.maps_per_level, args.batch_size) < 1 or args.maps_per_level > 100:
        p.error('map count must be 1..100 and batch size positive')
    if not check_server(): raise RuntimeError('MLflow unavailable')
    params = RobotaxiParams()
    pool = build_pool([0, 1, 2], range(200000, 200000 + args.maps_per_level), params, split='test')
    fn = eqx.filter_jit(lambda s, k: random_evaluate(s, k, params))
    rows = {0: [], 1: [], 2: []}
    with tracked_run(run_name='random-heldout-test', tags={'kind': 'baseline', 'algorithm': 'random', 'split': 'test'},
                     log_system_metrics=True) as tr:
        print('run_id:', tr.run_id, flush=True)
        tr.log_dict({'random_seed': args.seed, 'action_repeat': 3, 'action_low': [-1, -.7],
                     'action_high': [1, .7]}, 'config/random.json')
        tr.log_dict(pool.manifest, 'maps/test.json')
        for level in range(3):
            idx = np.flatnonzero(pool.levels == level)
            for start in range(0, len(idx), args.batch_size):
                chosen = idx[start:start + args.batch_size]
                batch = jax.tree_util.tree_map(lambda x: x[chosen], pool.states)
                keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(args.seed), i))(jnp.asarray(chosen))
                result = jax.device_get(fn(batch, keys))
                rows[level].extend({k: float(v[i]) for k, v in result.items()} for i in range(len(chosen)))
            print('level', level, 'complete', flush=True)
        summary, score = summarize_levels(rows)
        metrics = {'test/random/overall/success_rate': score[0]}
        for level, values in summary.items():
            metrics.update({f'test/random/level{level}/{k}': v for k, v in values.items() if v is not None})
        tr.log_metrics(metrics, step=0)
        tr.log_dict({'rows': rows}, 'evaluation/test-random.json')
        print(summary, flush=True)


if __name__ == '__main__': main()
