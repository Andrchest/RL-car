#!/usr/bin/env python3
"""Scratch PPO with rolling training maps and validation-only stopping.

This mode intentionally does not support resume: exact stream and five live
state banks would have to be checkpointed. Saved files contain policy and
normalizer for inference, not resumable optimizer/stream state.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from algorithms.checkpoint import save_checkpoint
from algorithms.curriculum import TrainingSuccessController
from algorithms.evaluation import evaluate
from algorithms.inference import InferencePolicy
from algorithms.map_pool import validate_splits
from algorithms.parallel_map_pool import build_pool_parallel
from algorithms.normalization import RunningStats, update_stats
from algorithms.ppo import ActorCritic
from algorithms.rollout import collect_rollout, robotaxi_step
from algorithms.resources import ResourceSampler
from algorithms.streaming_maps import BackgroundMapGenerator, RollingMapStore, TRAIN_STREAM_SEED_MIN
from algorithms.reverse_maps import reverse_level_zero
from algorithms.streaming_training import record_training_outcomes, next_goal_streak, summarize_validation
from algorithms.training import optimize_rollout
from env.robotaxi import RobotaxiEnv, RobotaxiParams
from env.rewards import RewardParams
from tracking.mlflow_tracker import tracked_run, check_server


@contextmanager
def resource_scope():
    sampler = ResourceSampler(5.)
    sampler.start_background(interval_seconds=.5)
    try:
        yield sampler
    finally:
        sampler.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-dir', required=True)
    p.add_argument('--hidden-width', type=int, choices=(128, 192, 256), default=128)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-envs', type=int, default=1024)
    p.add_argument('--rollout-length', type=int, default=256)
    p.add_argument('--minibatch-size', type=int, default=1024)
    p.add_argument('--initial-maps-per-level', type=int, default=256)
    p.add_argument('--rolling-maps-per-level', type=int, default=1024)
    p.add_argument('--validation-maps-per-level', type=int, default=100)
    p.add_argument('--validation-every-steps', type=int, default=20_000_000)
    p.add_argument('--validation-batch-size', type=int, default=100)
    p.add_argument('--max-episode-steps', type=int, default=3600)
    p.add_argument('--map-worker-delay', type=float, default=.01)
    p.add_argument('--startup-map-workers', type=int, default=4)
    p.add_argument('--checkpoint-every-updates', type=int, default=10)
    p.add_argument('--async-mlflow', action='store_true')
    p.add_argument('--smoke-updates', type=int, default=None,
                   help='bounded test only; produces a smoke-tagged run, not a training result')
    args = p.parse_args(argv)
    if min(args.num_envs, args.rollout_length, args.minibatch_size, args.initial_maps_per_level,
           args.rolling_maps_per_level, args.validation_maps_per_level, args.validation_every_steps,
           args.validation_batch_size, args.max_episode_steps, args.startup_map_workers,
           args.checkpoint_every_updates) <= 0:
        p.error('sizes and intervals must be positive')
    if args.initial_maps_per_level > args.rolling_maps_per_level:
        p.error('initial pool cannot exceed rolling pool')
    if args.num_envs * args.rollout_length % args.minibatch_size:
        p.error('rollout size must be divisible by minibatch size')
    if args.map_worker_delay < 0 or (args.smoke_updates is not None and args.smoke_updates <= 0):
        p.error('invalid worker delay or smoke update count')
    if 100_000 + args.validation_maps_per_level > 400_000:
        p.error('validation seeds overlap the reserved test range')
    if args.initial_maps_per_level > 100_000:
        p.error('initial train seeds overlap the validation range')
    return args


def reward_params_for_level(level, max_episode_steps=3600):
    if level not in range(5):
        raise ValueError('level must be 0..4')
    reward = RewardParams(mode=0 if level < 3 else 1, goal_bonus=100.,
                          progress_gain=2., time_penalty=100. / 60., contact_penalty=1.,
                          episode_contact_penalty=50.)
    return RobotaxiParams(reward=reward, max_episode_steps=max_episode_steps,
                          max_episode_time=max_episode_steps / 60.)


def _unstack(pool, level):
    indices = np.flatnonzero(pool.levels == level)
    host = jax.device_get(jax.tree_util.tree_map(lambda a: a[indices], pool.states))
    return [(jax.tree_util.tree_map(lambda x: x[i], host), int(pool.seeds[index]))
            for i, index in enumerate(indices)]


def main(argv=None):
    args = parse_args(argv)
    disabled = os.environ.get('MLFLOW_DISABLED', '').lower() in ('1', 'true', 'yes')
    if not disabled and not check_server():
        raise RuntimeError('MLflow is unavailable; no training started')
    directory = Path(args.checkpoint_dir)
    latest = directory / 'stream-policy.eqx'
    if latest.exists():
        raise FileExistsError('refusing to overwrite an existing stream policy; choose a new checkpoint directory')
    train_seeds = list(range(args.initial_maps_per_level))
    validation_seeds = list(range(100_000, 100_000 + args.validation_maps_per_level))
    test_seeds = list(range(400_000, 400_100))
    validate_splits(train_seeds, validation_seeds, test_seeds)
    assert max(test_seeds) < TRAIN_STREAM_SEED_MIN
    params = RobotaxiParams(max_episode_steps=args.max_episode_steps,
                            max_episode_time=args.max_episode_steps / 60.)
    print('Preparing initial train and validation pools...', flush=True)
    map_start = time.perf_counter()
    train = build_pool_parallel(range(5), train_seeds, params, split='train-initial', workers=args.startup_map_workers, reverse_level0=True)
    validation = build_pool_parallel(range(5), validation_seeds, params, split='validation', workers=args.startup_map_workers, reverse_level0=True)
    map_seconds = time.perf_counter() - map_start
    initial_manifest = train.manifest
    store = RollingMapStore([_unstack(train, level) for level in range(5)],
                            capacity=args.rolling_maps_per_level, seed=args.seed)
    del train
    cache = [None] * 5
    def get_pool(level):
        version = store.version(level)
        if cache[level] is None or cache[level][0] != version:
            pairs = store.active(level)
            leaves = [item[0] for item in pairs]
            states = jax.tree_util.tree_map(lambda *x: jnp.asarray(np.stack(x)), *leaves)
            seeds = jnp.asarray([item[1] for item in pairs], dtype=jnp.int32)
            cache[level] = (version, (states, seeds))
        return cache[level][1]
    controller = TrainingSuccessController(seed=args.seed)
    key = jax.random.PRNGKey(args.seed)
    key, model_key = jax.random.split(key)
    model = ActorCritic(model_key, hidden_width=args.hidden_width)
    optimizer = optax.chain(optax.clip_by_global_norm(.5), optax.adam(.0003))
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    normalizer = RunningStats.create()
    def observe(wrapped): return RobotaxiEnv.get_observation(wrapped[0], params)[0].as_vector()
    level_params = [reward_params_for_level(i, args.max_episode_steps) for i in range(5)]
    def make_gather(level_param):
        def step(wrapped, action):
            obs, state, reward, done, truncated = robotaxi_step(wrapped[0], action, level_param)
            return obs, (state, wrapped[1]), reward, done, truncated
        @eqx.filter_jit
        def gather(states, obs, key, model, norm, pool):
            return collect_rollout(step, observe, states, obs, pool, key, model, norm,
                                   args.rollout_length, 3, .999)
        return gather
    gatherers = [make_gather(level_params[0]), make_gather(level_params[3])]
    banks = []
    for level in range(5):
        pool = get_pool(level)
        key, sample_key, bank_key = jax.random.split(key, 3)
        idx = jax.random.randint(sample_key, (args.num_envs,), 0, len(store.active(level)))
        states = jax.tree_util.tree_map(lambda a: a[idx], pool)
        banks.append((states, jax.vmap(observe)(states), bank_key))
    optimize = eqx.filter_jit(lambda m, s, d, k: optimize_rollout(m, s, optimizer, d, k,
                                                                 num_epochs=4, minibatch_size=args.minibatch_size))
    evaluators = [eqx.filter_jit(lambda policy, batch: evaluate(policy, batch, level_params[0])),
                  eqx.filter_jit(lambda policy, batch: evaluate(policy, batch, level_params[3]))]
    config = {'format': 'stream-policy-v1', 'resumable': False,
              'reason': 'live map stream, controller and environment banks are not checkpointed',
              'model': {'hidden_width': args.hidden_width, 'hidden_layers': 2},
              'seed': args.seed, 'num_envs': args.num_envs, 'rollout_length': args.rollout_length,
              'max_episode_steps': args.max_episode_steps,
              'initial_maps_per_level': args.initial_maps_per_level, 'rolling_maps_per_level': args.rolling_maps_per_level,
              'validation_maps_per_level': args.validation_maps_per_level,
              'validation_every_physics_steps': args.validation_every_steps,
              'validation_stop': {'threshold': .95, 'consecutive_checks': 2},
              'validation_seed_start': 100_000, 'test_seed_start': 400_000,
              'stream_seed_start': TRAIN_STREAM_SEED_MIN,
              'level0_reverse_start': 'odd map seeds, initial heading rotated 180 degrees',
              'reward': {'goal_bonus': 100., 'progress_gain': 2., 'progress_levels': [0, 1, 2],
                         'time_penalty_per_second': 100. / 60., 'contact_penalty_per_step': 1.,
                         'episode_contact_penalty': 50.},
              'curriculum': 'completed training episode success EMA, minimum level probability 0.05',
              'ppo': {'learning_rate': .0003, 'epochs': 4, 'gamma': .999, 'action_repeat': 3},
              'smoke': args.smoke_updates is not None}
    physics = update = goal_streak = last_eval = 0
    kind = 'smoke' if args.smoke_updates is not None else 'train'
    with tracked_run(run_name=f'ppo-stream-{args.hidden_width}-{kind}-seed{args.seed}',
                     tags={'algorithm': 'ppo', 'kind': kind, 'curriculum': 'training-success-stream',
                           'training_origin': 'scratch', 'task': 'robotaxi'},
                     log_system_metrics=True, async_metrics=args.async_mlflow) as tr, resource_scope() as sampler:
        tr.log_config(config)
        tr.log_dict(config, 'config/resolved.json')
        tr.log_dict(initial_manifest, 'maps/train-initial.json')
        tr.log_dict(validation.manifest, 'maps/validation.json')
        tr.log_metrics({'perf/initial_pool_seconds': map_seconds}, step=0)
        print('run_id:', tr.run_id, flush=True)
        with BackgroundMapGenerator(delay=args.map_worker_delay) as generator:
            while True:
                # Only the main thread mutates pools, before choosing a rollout.
                for _ in range(32):
                    item = generator.get(timeout=0)
                    if item is None: break
                    level, seed, spec = item
                    spec = reverse_level_zero(spec, level, seed)
                    with jax.default_device(jax.devices('cpu')[0]):
                        state = jax.device_get(RobotaxiEnv.init_params(None, spec, params=params)[1])
                    store.add(level, seed, (state, seed))
                level = controller.choose()
                states, observations, bank_key = banks[level]
                rollout_start = time.perf_counter()
                (states, observations, bank_key), data = gatherers[int(level >= 3)](states, observations, bank_key,
                                                                 model, normalizer, get_pool(level))
                jax.block_until_ready(data['reward'])
                rollout_seconds = time.perf_counter() - rollout_start
                if not all(bool(jnp.all(jnp.isfinite(data[name]))) for name in ('raw_obs', 'terminal_obs', 'action', 'reward', 'values')):
                    raise FloatingPointError('nonfinite rollout')
                banks[level] = (states, observations, bank_key)
                key, optimize_key = jax.random.split(key)
                optimize_start = time.perf_counter()
                model, opt_state, metrics, _ = optimize(model, opt_state, data, optimize_key)
                jax.block_until_ready(metrics['total_loss'])
                optimize_seconds = time.perf_counter() - optimize_start
                normalizer, bad = update_stats(normalizer, data['raw_obs'])
                if int(bad) or not bool(metrics['finite']): raise FloatingPointError('nonfinite PPO update')
                physics += int(jnp.sum(data['steps']))
                update += 1
                episode = record_training_outcomes(controller, level, data)
                values = {f'train/{name}': float(value) for name, value in metrics.items()}
                values.update({'train/global_physics_steps': physics, 'train/update_index': update,
                          'train/selected_level': level, 'train/completed_episodes': episode['episodes'],
                          'train/completed_unique_maps': episode['unique_maps'],
                          'perf/rollout_seconds': rollout_seconds, 'perf/optimization_seconds': optimize_seconds})
                if episode['success_rate'] is not None:
                    values['train/episode_success_rate'] = episode['success_rate']
                    completed = np.asarray(data['done'], dtype=bool)
                    values['train/episode_return_mean'] = float(np.asarray(data['episode_return'])[completed].mean())
                    values['train/episode_contact_steps_mean'] = float(np.asarray(data['episode_collisions'])[completed].mean())
                    values['train/episode_duration_seconds_mean'] = float(np.asarray(data['episode_time'])[completed].mean())
                for i, probability in enumerate(controller.probabilities()):
                    values[f'curriculum/level{i}_probability'] = float(probability)
                    values[f'curriculum/level{i}_train_success_ema'] = float(controller.success[i])
                    values[f'maps/level{i}_buffer_fill'] = store.fill(i)
                    values[f'maps/level{i}_generated'] = store.generated[i]
                sample = sampler.sample(force=True)
                if sample:
                    values.update(sample)
                tr.log_metrics(values, step=physics)
                print(f'update={update} steps={physics} level={level} completed={episode["episodes"]} success={episode["success_rate"]}', flush=True)
                if update % args.checkpoint_every_updates == 0:
                    save_checkpoint(latest, (model, normalizer), dict(config, checkpoint_physics_steps=physics))
                if physics - last_eval >= args.validation_every_steps:
                    evaluation_start = time.perf_counter()
                    policy = InferencePolicy(model.actor, normalizer)
                    rates, eval_metrics = [], {}
                    for i in range(5):
                        indices = np.flatnonzero(validation.levels == i)
                        batches = []
                        for start in range(0, len(indices), args.validation_batch_size):
                            selected = indices[start:start + args.validation_batch_size]
                            batch = jax.tree_util.tree_map(lambda x: x[selected], validation.states)
                            batches.append(jax.device_get(evaluators[int(i >= 3)](policy, batch)))
                        results = {key: np.concatenate([np.asarray(batch[key]) for batch in batches])
                                   for key in ('goal_reached', 'sim_time', 'collisions', 'mean_speed')}
                        summary = summarize_validation(results)
                        rates.append(summary['success_rate'])
                        eval_metrics.update({f'eval/level{i}/{key}': value for key, value in summary.items()})
                        print(f'validation level={i} metrics={summary}', flush=True)
                    goal_streak = next_goal_streak(goal_streak, rates)
                    tr.log_metrics({**eval_metrics, 'eval/goal_streak': goal_streak,
                                    'perf/evaluation_seconds': time.perf_counter() - evaluation_start}, step=physics)
                    print(f'validation steps={physics} rates={rates} goal_streak={goal_streak}', flush=True)
                    last_eval = physics
                    if goal_streak >= 2:
                        save_checkpoint(latest, (model, normalizer), dict(config, checkpoint_physics_steps=physics))
                        break
                if args.smoke_updates is not None and update >= args.smoke_updates:
                    save_checkpoint(latest, (model, normalizer), dict(config, checkpoint_physics_steps=physics))
                    break
        tr.log_metrics(sampler.summary(), step=physics)
        tr.log_artifact(latest, 'checkpoints/inference')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
