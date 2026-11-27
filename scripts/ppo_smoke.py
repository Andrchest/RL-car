#!/usr/bin/env python3
"""Small tracked PPO integration smoke, not a full curriculum trainer.

Uses disjoint Level-0 seed pools and saves a resumable update-boundary state.
This intentionally does not register or promote a model.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from algorithms.ppo import ActorCritic
from algorithms.training import optimize_rollout
from algorithms.rollout import collect_rollout, robotaxi_step
from algorithms.normalization import RunningStats, update_stats
from algorithms.checkpoint import save_checkpoint, load_checkpoint
from algorithms.evaluation import evaluate
from algorithms.inference import InferencePolicy
from algorithms.resources import ResourceSampler
from env.maps.generator import generate_map
from env.robotaxi import RobotaxiEnv, RobotaxiParams
from tracking.mlflow_tracker import tracked_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-envs', type=int, default=2)
    p.add_argument('--rollout-length', type=int, default=4)
    p.add_argument('--minibatch-size', type=int, default=4)
    p.add_argument('--updates', type=int, default=1)
    p.add_argument('--max-episode-steps', type=int, default=8)
    p.add_argument('--checkpoint', default='/tmp/iaeml-ppo-smoke.eqx')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if min(args.num_envs, args.rollout_length, args.minibatch_size, args.updates, args.max_episode_steps) <= 0:
        p.error('all sizes must be positive')
    if args.num_envs * args.rollout_length % args.minibatch_size:
        p.error('rollout size must be divisible by minibatch size')
    config = {'seed': args.seed, 'num_envs': args.num_envs, 'rollout_length': args.rollout_length,
              'minibatch_size': args.minibatch_size, 'max_episode_steps': args.max_episode_steps,
              'hidden_width': 128, 'gamma': .999, 'gae_lambda': .95, 'action_repeat': 3,
              'learning_rate': .0003, 'epochs': 4, 'reward_mode': 'stage1',
              'train_seeds': [0, 1, 2, 3], 'validation_seeds': [100000], 'level': 0}
    if set(config['train_seeds']) & set(config['validation_seeds']):
        raise ValueError('train and validation seed sets overlap')
    params = RobotaxiParams(max_episode_steps=args.max_episode_steps,
                            max_episode_time=args.max_episode_steps / 60.)
    specs = [generate_map(seed=s, difficulty=0) for s in config['train_seeds']]
    initial = [RobotaxiEnv.init_params(None, spec, params=params)[1] for spec in specs]
    pool = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *initial)
    validation = [RobotaxiEnv.init_params(None, generate_map(seed=s, difficulty=0), params=params)[1]
                  for s in config['validation_seeds']]
    validation_states = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *validation)
    key = jax.random.PRNGKey(args.seed)
    key, model_key, init_key = jax.random.split(key, 3)
    model = ActorCritic(model_key)
    optimizer = optax.chain(optax.clip_by_global_norm(.5), optax.adam(config['learning_rate']))
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    indices = jax.random.randint(init_key, (args.num_envs,), 0, len(initial))
    states = jax.tree_util.tree_map(lambda a: a[indices], pool)
    def observe(s): return RobotaxiEnv.get_observation(s, params)[0].as_vector()
    observations = jax.vmap(observe)(states)
    normalizer = RunningStats.create()
    training_state = (model, opt_state, normalizer, states, observations, key,
                      jnp.int32(0), jnp.int32(0), jnp.int32(0))
    if args.resume:
        training_state, _ = load_checkpoint(args.checkpoint, training_state, expected_config=config)
    model, opt_state, normalizer, states, observations, key, global_physics, global_policy, update = training_state
    def gather(states, observations, key, model, normalizer):
        return collect_rollout(lambda s, a: robotaxi_step(s, a, params), observe,
                               states, observations, pool, key, model, normalizer,
                               args.rollout_length, 3, .999)
    gather = eqx.filter_jit(gather)
    def optimize(model, opt_state, data, key):
        return optimize_rollout(model, opt_state, optimizer, data, key, num_epochs=4,
                                minibatch_size=args.minibatch_size)
    optimize = eqx.filter_jit(optimize)
    import mlflow
    mlflow.set_system_metrics_sampling_interval(5)
    sampler = ResourceSampler(interval_seconds=5.)
    with tracked_run(run_name=f'ppo-128-l0-smoke-seed{args.seed}', log_system_metrics=True,
                     tags={'algorithm': 'ppo', 'stage': 2, 'kind': 'smoke', 'model': 'mlp',
                           'hidden_width': 128, 'seed': args.seed, 'device': str(jax.devices()[0]),
                           'curriculum': 'smoke-level0'}) as tr:
        tr.log_config(config)
        tr.log_dict(config, 'config/resolved.json')
        tr.log_dict({'train_seeds': config['train_seeds'], 'validation_seeds': config['validation_seeds'],
                     'note': 'smoke only; one validation map, not a quality measurement'}, 'maps/manifest.json')
        print('run_id:', tr.run_id, flush=True)
        for _ in range(args.updates):
            start = time.perf_counter()
            (states, observations, key), data = gather(states, observations, key, model, normalizer)
            jax.block_until_ready(data['reward'])
            rollout_s = time.perf_counter() - start
            start = time.perf_counter()
            model2, opt_state2, metrics, key = optimize(model, opt_state, data, key)
            jax.block_until_ready(metrics['total_loss'])
            optim_s = time.perf_counter() - start
            normalizer2, bad = update_stats(normalizer, data['raw_obs'])
            if int(bad) or not bool(metrics['finite']):
                raise FloatingPointError(f'nonfinite observations={int(bad)} or PPO update={not bool(metrics["finite"])}')
            model, opt_state, normalizer = model2, opt_state2, normalizer2
            global_physics = global_physics + jnp.sum(data['steps'])
            global_policy = global_policy + args.num_envs * args.rollout_length
            update = update + 1
            step = int(global_physics)
            vals = {f'train/{k}': float(v) for k, v in metrics.items()}
            vals.update({'train/global_physics_steps': step, 'train/global_policy_steps': int(global_policy),
                         'train/update_index': int(update), 'perf/rollout_seconds': rollout_s,
                         'perf/optimization_seconds': optim_s})
            sample = sampler.sample()
            if sample:
                vals.update(sample)
            tr.log_metrics(vals, step=step)
            training_state = (model, opt_state, normalizer, states, observations, key,
                              global_physics, global_policy, update)
            save_checkpoint(args.checkpoint, training_state, config)
            tr.log_artifact(args.checkpoint, 'checkpoints')
            policy = InferencePolicy(model.actor, normalizer)
            result = eqx.filter_jit(lambda policy, states: evaluate(policy, states, params))(policy, validation_states)
            result = jax.device_get(result)
            rows = [{k: float(v[i]) for k, v in result.items()} for i in range(len(validation))]
            tr.log_metrics({'eval/level0/episodes': len(rows),
                            'eval/level0/success_rate': float(np.mean([row['goal_reached'] for row in rows])),
                            'eval/level0/return_mean': float(np.mean([row['episode_return'] for row in rows])),
                            'eval/level0/collisions_mean': float(np.mean([row['collisions'] for row in rows]))}, step=step)
            tr.log_dict({'seeds': config['validation_seeds'], 'rows': rows}, 'evaluation/smoke.json')
            print(json.dumps({'step': step, 'metrics': vals}), flush=True)
        tr.log_metrics(sampler.summary(), step=int(global_physics))
    sampler.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
