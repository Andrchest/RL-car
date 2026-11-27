#!/usr/bin/env python3
"""One isolated GPU PPO capacity measurement, logged to MLflow.

Use a fresh process per configuration and XLA_PYTHON_CLIENT_PREALLOCATE=false.
Device-wide NVML memory includes other processes; samples are lower-bound peaks.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import equinox as eqx
import jax
import jax.numpy as jnp
import mlflow
import optax
from algorithms.normalization import RunningStats
from algorithms.ppo import ActorCritic
from algorithms.resources import ResourceSampler
from algorithms.provenance import runtime_manifest
from algorithms.rollout import collect_rollout, robotaxi_step
from algorithms.training import optimize_rollout
from env.maps.generator import generate_map
from env.robotaxi import RobotaxiEnv, RobotaxiParams
from tracking.mlflow_tracker import tracked_run, check_server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width', type=int, choices=[128, 192, 256], required=True)
    p.add_argument('--envs', type=int, required=True)
    p.add_argument('--rollout', type=int, default=256)
    p.add_argument('--minibatch', type=int, default=1024)
    p.add_argument('--updates', type=int, default=3)
    args = p.parse_args()
    if min(args.envs, args.rollout, args.minibatch, args.updates) <= 0 or args.envs * args.rollout % args.minibatch:
        p.error('positive dimensions and rollout batch divisible by minibatch are required')
    if not check_server():
        raise RuntimeError('MLflow unavailable; profile cancelled')
    if not any(d.platform == 'gpu' for d in jax.devices()):
        raise RuntimeError('CUDA GPU is not available to JAX')
    params = RobotaxiParams()
    spec = generate_map(seed=42, difficulty=0)
    _, init = RobotaxiEnv.init_params(None, spec, params=params)
    pool = jax.tree_util.tree_map(lambda a: a[None], init)
    states = jax.tree_util.tree_map(lambda a: jnp.repeat(a[None], args.envs, axis=0), init)
    def observe(s): return RobotaxiEnv.get_observation(s, params)[0].as_vector()
    obs = jax.vmap(observe)(states)
    key = jax.random.PRNGKey(42)
    key, model_key = jax.random.split(key)
    model = ActorCritic(model_key, hidden_width=args.width)
    optimizer = optax.chain(optax.clip_by_global_norm(.5), optax.adam(.0003))
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    normalizer = RunningStats.create()
    gather = eqx.filter_jit(lambda s, o, k, m: collect_rollout(
        lambda x, a: robotaxi_step(x, a, params), observe, s, o, pool, k, m,
        normalizer, args.rollout, 3, .999))
    optimize = eqx.filter_jit(lambda m, s, d, k: optimize_rollout(
        m, s, optimizer, d, k, minibatch_size=args.minibatch, num_epochs=4))
    mlflow.set_system_metrics_sampling_interval(5)
    sampler = ResourceSampler(0.)
    sampler.start_background(interval_seconds=.5)
    with tracked_run(run_name=f'ppo-{args.width}-profile-n{args.envs}-t{args.rollout}',
        tags={'algorithm': 'ppo', 'kind': 'profile', 'stage': 2, 'hidden_width': args.width,
              'device': str(jax.devices()[0]), 'seed': 42}, log_system_metrics=True) as tr:
        config = {'width': args.width, 'envs': args.envs, 'rollout': args.rollout,
                  'minibatch': args.minibatch, 'updates_measured': args.updates,
                  'warmup_updates': 1, 'action_repeat': 3,
                  'preallocation': os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE', 'default'),
                  'memory_scope': 'device and NVML current process sampled independently',
                  'background_sampling_interval_seconds': .5,
                  'precision': str(jax.config.jax_default_matmul_precision)}
        tr.log_config(config)
        tr.log_dict(config, 'config/profile.json')
        tr.log_dict(runtime_manifest(ROOT, model), 'config/runtime-provenance.json')
        print('run_id:', tr.run_id, flush=True)
        start = time.perf_counter()
        (states, obs, key), data = gather(states, obs, key, model)
        jax.block_until_ready(data['reward'])
        compile_rollout = time.perf_counter() - start
        tr.log_metrics(sampler.sample(force=True), step=0)
        start = time.perf_counter()
        model, opt_state, metrics, key = optimize(model, opt_state, data, key)
        jax.block_until_ready(metrics['total_loss'])
        compile_optimization = time.perf_counter() - start
        if not bool(metrics['finite']): raise FloatingPointError('nonfinite warmup')
        tr.log_metrics(sampler.sample(force=True), step=0)
        total_steps, total_rollout, total_opt = 0, 0., 0.
        for i in range(args.updates):
            start = time.perf_counter()
            (states, obs, key), data = gather(states, obs, key, model)
            jax.block_until_ready(data['reward'])
            rollout_s = time.perf_counter() - start
            start = time.perf_counter()
            model, opt_state, metrics, key = optimize(model, opt_state, data, key)
            jax.block_until_ready(metrics['total_loss'])
            opt_s = time.perf_counter() - start
            if not bool(metrics['finite']): raise FloatingPointError('nonfinite update')
            count = int(jnp.sum(data['steps']))
            total_steps += count
            total_rollout += rollout_s
            total_opt += opt_s
            m = {'perf/rollout_seconds': rollout_s, 'perf/optimization_seconds': opt_s,
                 'perf/physics_steps_per_second': count / rollout_s,
                 'perf/end_to_end_physics_steps_per_second': count / (rollout_s + opt_s),
                 'perf/rollout_plus_optimization_policy_steps_per_second': args.envs * args.rollout / (rollout_s + opt_s),
                 'perf/rollout_plus_optimization_updates_per_second': 1. / (rollout_s + opt_s)}
            m.update(sampler.sample(force=True))
            tr.log_metrics(m, step=total_steps)
            print(f'update={i} physics={count} rollout={rollout_s:.3f}s optimize={opt_s:.3f}s', flush=True)
        result = {'perf/physics_steps_per_second': total_steps / total_rollout,
                  'perf/end_to_end_physics_steps_per_second': total_steps / (total_rollout + total_opt),
                  'perf/rollout_plus_optimization_updates_per_second': args.updates / (total_rollout + total_opt),
                  'perf/compile_and_first_rollout_seconds': compile_rollout,
                  'perf/compile_and_first_optimization_seconds': compile_optimization,
                  **sampler.summary()}
        tr.log_metrics(result, step=total_steps)
        tr.log_dict(result, 'profile/summary.json')
        print(result, flush=True)
    sampler.close()


if __name__ == '__main__': main()
