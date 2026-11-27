#!/usr/bin/env python3
"""Independent held-out test evaluation of one fixed checkpoint and P-controller."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from algorithms.checkpoint import load_checkpoint, read_checkpoint_config
from algorithms.evaluation import evaluate
from algorithms.inference import InferencePolicy
from algorithms.map_pool import build_pool, validate_splits
from algorithms.normalization import RunningStats
from algorithms.ppo import ActorCritic
from algorithms.selection import summarize_levels
from env.robotaxi import RobotaxiParams
from ppo_baseline_eval import PController
from tracking.mlflow_tracker import tracked_run, check_server


def load_policy(path):
    config = read_checkpoint_config(path)
    if config.get('checkpoint_state_version') not in (2, 3) or config['model']['hidden_layers'] != 2:
        raise ValueError('unsupported checkpoint architecture/version')
    env, ppo = config['env'], config['ppo']
    params = RobotaxiParams(max_episode_steps=env['max_episode_steps'],
                            max_episode_time=env['max_episode_steps'] / 60.)
    # Reconstruct the full checkpoint tree, not just an unchecked array prefix.
    template_pool = build_pool([0], [config['seeds']['train'][0]], params, split='template')
    n = env['num_envs']
    states = (jax.tree_util.tree_map(lambda x: jnp.repeat(x, n, axis=0), template_pool.states),
              jnp.zeros(n, dtype=jnp.int32))
    model = ActorCritic(jax.random.PRNGKey(config['seed']), hidden_width=config['model']['hidden_width'])
    opt = optax.chain(optax.clip_by_global_norm(ppo['max_grad_norm']), optax.adam(ppo['learning_rate']))
    template = (model, opt.init(eqx.filter(model, eqx.is_inexact_array)), RunningStats.create(),
                states, jnp.zeros((n, 43), jnp.float32), jax.random.PRNGKey(0),
                jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.float32(-1),
                jnp.float32(-jnp.inf), jnp.int32(0))
    if config['checkpoint_state_version'] == 3:
        template = (*template[:6], np.asarray(0, np.int64), np.asarray(0, np.int64), np.asarray(0, np.int64),
                    *template[9:11], np.asarray(0, np.int64), np.zeros(4, np.int64))
    saved, _ = load_checkpoint(path, template, expected_config=config)
    return InferencePolicy(saved[0].actor, saved[2]), params, config, int(saved[6])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--maps-per-level', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=10)
    p.add_argument('--fresh-seed-start', type=int, default=None,
                   help='fresh test seeds; must not overlap train, validation, or the original reserved test seeds')
    args = p.parse_args()
    if min(args.maps_per_level, args.batch_size) <= 0: p.error('sizes must be positive')
    if not check_server(): raise RuntimeError('MLflow unavailable')
    policy, params, config, step = load_policy(args.checkpoint)
    if args.fresh_seed_start is None:
        seeds = config['seeds']['test'][:args.maps_per_level]
        if len(seeds) != args.maps_per_level: p.error('not enough reserved test seeds')
    else:
        seeds = list(range(args.fresh_seed_start, args.fresh_seed_start + args.maps_per_level))
        if set(seeds) & set(config['seeds']['test']): p.error('fresh seeds overlap original test seeds')
    validate_splits(config['seeds']['train'], config['seeds']['validation'], seeds)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    pool = build_pool([0, 1, 2], seeds, params, split='test')
    repeat = config['env']['action_repeat']
    if repeat != 3: raise ValueError('baseline comparison expects action_repeat=3')
    with tracked_run(run_name='ppo-vs-pcontroller-heldout-test',
                     tags={'kind': 'independent-test', 'source_checkpoint_sha256': digest},
                     log_system_metrics=True) as tr:
        print('run_id:', tr.run_id, 'checkpoint_step:', step, 'sha256:', digest, flush=True)
        tr.log_dict({'checkpoint': str(args.checkpoint), 'checkpoint_sha256': digest,
                     'checkpoint_physics_steps': step, 'seeds': seeds, 'action_repeat': repeat,
                     'baseline': 'scripts/run_simulation.py:pcontroller'}, 'config/test.json')
        tr.log_dict(pool.manifest, 'maps/test.json')
        for name, candidate in [('ppo', policy), ('pcontroller', PController(params.observation.goal_distance_scale))]:
            fn = eqx.filter_jit(lambda policy, state: evaluate(policy, state, params, action_repeat=repeat))
            rows = {0: [], 1: [], 2: []}
            started = time.perf_counter()
            for level in range(3):
                indices = np.flatnonzero(pool.levels == level)
                for start in range(0, len(indices), args.batch_size):
                    batch = jax.tree_util.tree_map(lambda x: x[indices[start:start + args.batch_size]], pool.states)
                    result = jax.device_get(fn(candidate, batch))
                    rows[level].extend({k: float(v[i]) for k, v in result.items()} for i in range(len(next(iter(result.values())))))
                print(name, 'level', level, 'complete', flush=True)
            summaries, score = summarize_levels(rows)
            metrics = {f'test/{name}/overall/success_rate': score[0],
                       f'perf/{name}_eval_seconds': time.perf_counter() - started}
            for level, summary in summaries.items():
                metrics.update({f'test/{name}/level{level}/{k}': v for k, v in summary.items() if v is not None})
            tr.log_metrics(metrics, step=step)
            tr.log_dict({'rows': rows}, f'evaluation/test-{name}.json')
            print(name, summaries, flush=True)


if __name__ == '__main__': main()
