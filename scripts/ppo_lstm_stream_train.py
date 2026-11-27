#!/usr/bin/env python3
"""Separate recurrent PPO streaming trainer. Never overwrites MLP checkpoints."""
from __future__ import annotations
import argparse
from dataclasses import replace
from contextlib import nullcontext
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
# Also support loading this script by file path (e.g. from pytest).
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from algorithms.checkpoint import save_checkpoint
from algorithms.curriculum import TrainingSuccessController, ProgressiveGroupController
from algorithms.map_pool import validate_splits
from algorithms.normalization import RunningStats, update_stats
from algorithms.parallel_map_pool import build_pool_parallel
from algorithms.recurrent_ppo import RecurrentActorCritic
from algorithms.recurrent_variants import (SharedLSTMMLPHeads, SeparateLSTMActorCritic,
                                           SeparateLSTMDeepEncoder, SeparateLSTMDeepHeads, SeparateLSTMDeepEncoderHeads)
from algorithms.recurrent_rollout import collect_recurrent_rollout
from algorithms.mixed_recurrent_rollout import collect_mixed_recurrent_rollout
from algorithms.mixed_curriculum import initial_mixed_curriculum
from algorithms.recurrent_training import optimize_recurrent
from algorithms.recurrent_evaluation import evaluate_recurrent, evaluate_recurrent_batched
from algorithms.fresh_validation import FreshValidationGenerator, FRESH_VALIDATION_SEED_MIN, validation_records, validation_seeds
from algorithms.recurrent_inference import load_recurrent_policy
from algorithms.reverse_maps import reverse_level_zero
from algorithms.streaming_maps import BackgroundMapGenerator, RollingMapStore, TRAIN_STREAM_SEED_MIN
from algorithms.streaming_training import record_training_outcomes, next_goal_streak, summarize_validation
from env.robotaxi import RobotaxiEnv, RobotaxiParams
from tracking.mlflow_tracker import tracked_run, check_server
from ppo_stream_train import reward_params_for_level, _unstack
from algorithms.rollout import robotaxi_step


def stage2_reward_params_for_level(level, max_episode_steps=3600, contact_penalty=15.):
    params = reward_params_for_level(level, max_episode_steps)
    return replace(params, reward=replace(params.reward, mode=1, progress_gain=0., contact_penalty=contact_penalty))


def validation_goal_rates(summaries, clean_stage):
    key = 'clean_goal_rate' if clean_stage else 'success_rate'
    return [summary[key] for summary in summaries]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-dir', required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--stage2-clean', action='store_true', help='clean-goal curriculum and validation; requires mixed slots and checkpoint')
    p.add_argument('--stage2-contact-penalty', type=float, help='override stage 2 penalty per contact step (default 15)')
    p.add_argument('--init-checkpoint', help='trusted stage 1 inference checkpoint for stage 2 warm start')
    p.add_argument('--hidden-width', type=int, default=256)
    p.add_argument('--architecture', choices=('baseline', 'mlp-heads', 'separate',
                                                'separate-deep-encoder', 'separate-deep-heads',
                                                'separate-deep-encoder-heads'), default='baseline')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--progressive-curriculum', action='store_true',
                       help='unlock levels progressively using completed-episode group EMA')
    modes.add_argument('--mixed-slots', action='store_true',
                       help='independent per-slot levels with adaptive per-episode curriculum')
    p.add_argument('--num-envs', type=int, default=512)
    p.add_argument('--rollout-length', type=int, default=256)
    p.add_argument('--sequence-length', type=int, default=64)
    p.add_argument('--burn-in', type=int, default=0, help='replay preceding decisions within each rollout; no gradient')
    p.add_argument('--minibatch-sequences', type=int, default=16)
    p.add_argument('--initial-maps-per-level', type=int, default=256)
    p.add_argument('--rolling-maps-per-level', type=int, default=1024)
    p.add_argument('--validation-maps-per-level', type=int, default=100)
    p.add_argument('--validation-batch-size', type=int, default=100)
    p.add_argument('--fresh-validation', action='store_true', help='stage 2: prefetch fresh CPU maps and use fast batched validation')
    p.add_argument('--fresh-validation-seed-start', type=int, default=FRESH_VALIDATION_SEED_MIN)
    p.add_argument('--train-stream-seed-start', type=int, default=TRAIN_STREAM_SEED_MIN)
    p.add_argument('--validation-stop-checks', type=int, help='consecutive successful validations before stopping')
    p.add_argument('--validation-every-steps', type=int, default=20_000_000)
    p.add_argument('--max-episode-steps', type=int, default=3600)
    p.add_argument('--startup-map-workers', type=int, default=4)
    p.add_argument('--map-worker-delay', type=float, default=.01)
    p.add_argument('--checkpoint-every-updates', type=int, default=10)
    p.add_argument('--async-mlflow', action='store_true')
    p.add_argument('--smoke-updates', type=int)
    p.add_argument('--max-physics-steps', type=int, help='stop after the first complete rollout reaching this budget')
    p.add_argument('--budget-only', action='store_true', help='do not stop early on validation success')
    p.add_argument('--learning-rate', type=float, default=.0003)
    p.add_argument('--run-label', default='baseline')
    a = p.parse_args(argv)
    values = (a.hidden_width, a.num_envs, a.rollout_length, a.sequence_length, a.minibatch_sequences,
              a.initial_maps_per_level, a.rolling_maps_per_level, a.validation_maps_per_level,
              a.validation_batch_size, a.validation_every_steps, a.max_episode_steps,
              a.startup_map_workers, a.checkpoint_every_updates)
    if min(values) <= 0 or a.rollout_length % a.sequence_length:
        p.error('sizes must be positive and rollout length divisible by sequence length')
    if (a.rollout_length // a.sequence_length * a.num_envs) % a.minibatch_sequences:
        p.error('number of sequences must be divisible by minibatch sequences')
    if a.initial_maps_per_level > a.rolling_maps_per_level or a.initial_maps_per_level > 100000:
        p.error('invalid initial map count')
    if 100000 + a.validation_maps_per_level > 400000 or a.map_worker_delay < 0:
        p.error('invalid validation or worker settings')
    if a.smoke_updates is not None and a.smoke_updates <= 0:
        p.error('smoke updates must be positive')
    if a.fresh_validation and not a.stage2_clean:
        p.error('--fresh-validation currently requires --stage2-clean')
    if not a.fresh_validation and a.fresh_validation_seed_start != FRESH_VALIDATION_SEED_MIN:
        p.error('--fresh-validation-seed-start requires --fresh-validation')
    try:
        validation_seeds(0, a.validation_maps_per_level, start_seed=a.fresh_validation_seed_start)
    except ValueError as exc:
        p.error(str(exc))
    if not TRAIN_STREAM_SEED_MIN <= a.train_stream_seed_start <= 2_147_483_647:
        p.error('train stream start must be in the signed 32-bit training seed range')
    if a.stage2_contact_penalty is not None and (not a.stage2_clean or not np.isfinite(a.stage2_contact_penalty) or a.stage2_contact_penalty <= 0):
        p.error('--stage2-contact-penalty requires stage 2 and a positive finite value')
    if a.validation_stop_checks is not None and a.validation_stop_checks <= 0:
        p.error('--validation-stop-checks must be positive')
    if a.stage2_clean and (not a.mixed_slots or not a.init_checkpoint):
        p.error('--stage2-clean requires --mixed-slots and --init-checkpoint')
    if a.init_checkpoint and not a.stage2_clean:
        p.error('--init-checkpoint requires --stage2-clean')
    if a.budget_only and a.max_physics_steps is None:
        p.error('--budget-only requires --max-physics-steps')
    if a.burn_in < 0 or a.burn_in > a.rollout_length:
        p.error('burn-in must be between zero and rollout length')
    if (a.max_physics_steps is not None and a.max_physics_steps <= 0) or not np.isfinite(a.learning_rate) or a.learning_rate <= 0:
        p.error('budget and learning rate must be positive')
    return a


def main(argv=None):
    args = parse_args(argv)
    if os.environ.get('MLFLOW_DISABLED', '').lower() not in ('1', 'true', 'yes') and not check_server():
        raise RuntimeError('MLflow unavailable; training not started')
    latest = Path(args.checkpoint_dir) / 'lstm-stream-policy.eqx'
    if latest.exists():
        raise FileExistsError('refusing to overwrite existing recurrent checkpoint')
    source = None
    if args.stage2_clean:
        source_path = Path(args.init_checkpoint).resolve(strict=True)
        if source_path == latest.resolve():
            raise ValueError('source checkpoint must differ from output checkpoint')
        model, normalizer, source_config = load_recurrent_policy(source_path)
        source_model = source_config['model']
        if source_model.get('architecture', 'baseline') != args.architecture or source_model['hidden_width'] != args.hidden_width:
            raise ValueError('checkpoint architecture and width must match requested model')
        source = {'path': str(source_path), 'sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(),
                  'checkpoint_physics_steps': source_config.get('checkpoint_physics_steps'),
                  'source_seed': source_config.get('seed'), 'optimizer_reset': True,
                  'curriculum_reset': True, 'environment_reset': True}
    train_seeds = list(range(args.initial_maps_per_level))
    val_seeds = list(range(100000, 100000 + args.validation_maps_per_level))
    validate_splits(train_seeds, val_seeds, list(range(400000, 400100)))
    params = RobotaxiParams(max_episode_steps=args.max_episode_steps, max_episode_time=args.max_episode_steps / 60.)
    print('Preparing map pools', flush=True)
    train = build_pool_parallel(range(5), train_seeds, params, split='train-initial', workers=args.startup_map_workers, reverse_level0=True)
    validation = (None if args.fresh_validation else
                  build_pool_parallel(range(5), val_seeds, params, split='validation', workers=args.startup_map_workers, reverse_level0=True))
    manifest = train.manifest
    store = RollingMapStore([_unstack(train, i) for i in range(5)], capacity=args.rolling_maps_per_level, seed=args.seed)
    del train
    cache = [None] * 5
    def get_pool(level):
        version = store.version(level)
        if cache[level] is None or cache[level][0] != version:
            pairs = store.active(level)
            states = jax.tree_util.tree_map(lambda *x: jnp.asarray(np.stack(x)), *(x[0] for x in pairs))
            cache[level] = (version, (states, jnp.asarray([x[1] for x in pairs], dtype=jnp.int32)))
        return cache[level][1]
    controller = (ProgressiveGroupController(args.num_envs, seed=args.seed) if args.progressive_curriculum
                  else TrainingSuccessController(seed=args.seed))
    key, model_key = jax.random.split(jax.random.PRNGKey(args.seed))
    model_type = {'baseline': RecurrentActorCritic, 'mlp-heads': SharedLSTMMLPHeads,
                  'separate': SeparateLSTMActorCritic, 'separate-deep-encoder': SeparateLSTMDeepEncoder,
                  'separate-deep-heads': SeparateLSTMDeepHeads,
              'separate-deep-encoder-heads': SeparateLSTMDeepEncoderHeads}[args.architecture]
    if not args.stage2_clean:
        model = model_type(model_key, hidden_size=args.hidden_width)
        normalizer = RunningStats.create()
    optimizer = optax.chain(optax.clip_by_global_norm(.5), optax.adam(args.learning_rate))
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    def observe(wrapped): return RobotaxiEnv.get_observation(wrapped[0], params)[0].as_vector()
    contact_penalty = args.stage2_contact_penalty if args.stage2_contact_penalty is not None else 15.
    level_params = ([stage2_reward_params_for_level(i, args.max_episode_steps, contact_penalty) for i in range(5)]
                    if args.stage2_clean else [reward_params_for_level(i, args.max_episode_steps) for i in range(5)])
    def make_gather(param):
        def step(wrapped, action):
            obs, state, reward, done, truncated = robotaxi_step(wrapped[0], action, param)
            return obs, (state, wrapped[1]), reward, done, truncated
        return eqx.filter_jit(lambda s, o, m, starts, p, k, model, norm: collect_recurrent_rollout(
            step, observe, s, o, m, starts, p, k, model, norm, args.rollout_length, 3, .999))
    gatherers = [make_gather(level_params[0]), make_gather(level_params[3])]
    def mixed_step(wrapped, action, level):
        def with_params(param):
            obs, state, reward, done, truncated = robotaxi_step(wrapped[0], action, param)
            return obs, (state, wrapped[1]), reward, done, truncated
        return jax.lax.cond(level >= 3, lambda _: with_params(level_params[3]),
                            lambda _: with_params(level_params[0]), operand=None)
    mixed_gather = eqx.filter_jit(lambda s, o, m, starts, levels, curriculum, p, offsets, lengths, k, model, norm:
        collect_mixed_recurrent_rollout(mixed_step, observe, s, o, m, starts, levels, curriculum,
                                        p, offsets, lengths, k, model, norm, args.rollout_length, 3, .999,
                                        clean_success=args.stage2_clean))
    optimize = eqx.filter_jit(lambda m, s, d, k: optimize_recurrent(
        m, s, optimizer, d, k, sequence_length=args.sequence_length,
        minibatch_sequences=args.minibatch_sequences, num_epochs=4, burn_in=args.burn_in))
    evaluators = [eqx.filter_jit(lambda m, n, b: evaluate_recurrent(m, n, b, level_params[0])),
                  eqx.filter_jit(lambda m, n, b: evaluate_recurrent(m, n, b, level_params[3]))]
    fast_evaluator = eqx.filter_jit(lambda m, n, b: evaluate_recurrent_batched(m, n, b, level_params[0]))
    stop_checks = args.validation_stop_checks or (1 if args.stage2_clean else 2)
    banks = []
    bank_last_update = [0] * 5
    for level in range(5):
        pool = get_pool(level)
        key, sk, bk = jax.random.split(key, 3)
        indices = jax.random.randint(sk, (args.num_envs,), 0, len(store.active(level)))
        states = jax.tree_util.tree_map(lambda x: x[indices], pool)
        banks.append((states, jax.vmap(observe)(states), model.initial_state((args.num_envs,)),
                      jnp.ones(args.num_envs, dtype=bool), bk))
    config = {'format': 'lstm-stream-policy-v1', 'resumable': False,
              'model': {'hidden_width': args.hidden_width, 'architecture': args.architecture}, 'seed': args.seed,
              'num_envs': args.num_envs, 'rollout_length': args.rollout_length,
              'sequence_length': args.sequence_length, 'minibatch_sequences': args.minibatch_sequences, 'burn_in': args.burn_in,
              'initial_maps_per_level': args.initial_maps_per_level, 'rolling_maps_per_level': args.rolling_maps_per_level,
              'validation_maps_per_level': args.validation_maps_per_level,
              'validation_seed_start': args.fresh_validation_seed_start if args.fresh_validation else 100000,
              'validation_mode': 'fresh_cpu_batched_f32' if args.fresh_validation else 'fixed_legacy',
              'validation_batch_size': args.validation_batch_size,
              'stream_seed_start': args.train_stream_seed_start, 'level0_reverse_start': 'odd seeds',
              'reward': {'goal_bonus': 100., 'progress_gain': 0. if args.stage2_clean else 2.,
                         'progress_levels': [] if args.stage2_clean else [0, 1, 2],
                         'time_penalty_per_second': 100/60, 'contact_penalty_per_step': contact_penalty if args.stage2_clean else 1., 'episode_contact_penalty': 50.},
              'ppo': {'learning_rate': args.learning_rate, 'epochs': 4, 'gamma': .999, 'action_repeat': 3},
              'curriculum': ({'type': 'mixed_slots', 'ema_decay': .99, 'ema_initialization': 'first_episode',
                              'minimum_episodes': 100, 'unlock_threshold': .85, 'refresh_every_episodes': 512,
                              'old_level_probability': .05, 'simultaneous_order': 'lane_index',
                              'success_metric': 'clean_goal' if args.stage2_clean else 'goal',
                              'sampling': ('softmax_failure_with_floor' if args.stage2_clean else
                                           'old_floor_plus_normalized_deficit_and_newest_weight_1'),
                              'softmax_temperature': .03 if args.stage2_clean else None}
                             if args.mixed_slots else
                             {'type': 'progressive_group', 'ema_decay': .5, 'unlock_threshold': .85,
                              'old_level_probability': .05, 'num_envs': args.num_envs,
                              'group': 'all completions until every environment completes at least once'}
                             if args.progressive_curriculum else {'type': 'training_success'}),
              'max_physics_steps': args.max_physics_steps, 'budget_only': args.budget_only, 'run_label': args.run_label,
              'validation_stop': {'threshold': .95, 'consecutive_checks': stop_checks,
                                  'metric': 'clean_goal_rate' if args.stage2_clean else 'success_rate'},
              'training_stage': 'clean_driving' if args.stage2_clean else 'reach_goal',
              'warm_start': source,
              'smoke': args.smoke_updates is not None}
    kind = 'smoke' if args.smoke_updates is not None else 'train'
    mixed_carry = (*banks[0][:4], jnp.zeros(args.num_envs, jnp.int32), initial_mixed_curriculum(), banks[0][4])
    physics = update = streak = last_eval = 0
    with tracked_run(run_name=f'ppo-lstm-{args.run_label}-{args.hidden_width}-{kind}-seed{args.seed}',
                     tags={'algorithm': 'recurrent-ppo', 'kind': kind, 'task': 'robotaxi', 'variant': args.run_label},
                     log_system_metrics=True, async_metrics=args.async_mlflow) as tr:
        tr.log_config(config)
        tr.log_dict(config, 'config/resolved.json')
        tr.log_dict(manifest, 'maps/train-initial.json')
        if validation is not None:
            tr.log_dict(validation.manifest, 'maps/validation.json')
        print('run_id:', tr.run_id, flush=True)
        with BackgroundMapGenerator(start_seed=args.train_stream_seed_start, delay=args.map_worker_delay) as generator, (\
                FreshValidationGenerator(count=args.validation_maps_per_level, max_episode_steps=args.max_episode_steps,
                                         start_seed=args.fresh_validation_seed_start)
                if args.fresh_validation else nullcontext(None)) as fresh_generator:
            while True:
                for _ in range(32):
                    item = generator.get(timeout=0)
                    if item is None: break
                    level, seed, spec = item
                    spec = reverse_level_zero(spec, level, seed)
                    with jax.default_device(jax.devices('cpu')[0]):
                        state = jax.device_get(RobotaxiEnv.init_params(None, spec, params=params)[1])
                    store.add(level, seed, (state, seed))
                if args.mixed_slots:
                    pools = [get_pool(i) for i in range(5)]
                    sizes = np.asarray([p[1].shape[0] for p in pools], dtype=np.int32)
                    offsets = np.concatenate((np.zeros(1, np.int32), np.cumsum(sizes[:-1], dtype=np.int32)))
                    pool = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *pools)
                    mixed_carry, data = mixed_gather(*mixed_carry[:6], pool, jnp.asarray(offsets),
                                                    jnp.asarray(sizes), mixed_carry[6], model, normalizer)
                    level, bank_age = -1, int(update > 0)
                else:
                    level = controller.choose()
                    states, obs, memory, starts, bank_key = banks[level]
                    bank_age = update - bank_last_update[level]
                    (states, obs, memory, starts, bank_key), data = gatherers[int(level >= 3)](
                        states, obs, memory, starts, get_pool(level), bank_key, model, normalizer)
                    banks[level] = (states, obs, memory, starts, bank_key)
                    bank_last_update[level] = update
                key, opt_key = jax.random.split(key)
                model, opt_state, metrics, _ = optimize(model, opt_state, data, opt_key)
                normalizer, bad = update_stats(normalizer, data['raw_obs'])
                if int(bad) or not bool(metrics['finite']): raise FloatingPointError('nonfinite recurrent update')
                physics += int(jnp.sum(data['steps']))
                update += 1
                if args.mixed_slots:
                    done = np.asarray(data['done'], dtype=bool)
                    levels = np.asarray(data['level'])
                    goals = np.asarray(data['episode_goal'], dtype=bool)
                    clean_goals = np.asarray(data['episode_clean_goal'], dtype=bool)
                    episode = {'episodes': int(done.sum()),
                               'success_rate': float(goals[done].mean()) if done.any() else None,
                               'clean_goal_rate': float(clean_goals[done].mean()) if done.any() else None}
                else:
                    episode = record_training_outcomes(controller, level, data)
                vals = {f'train/{k}': float(v) for k, v in metrics.items()}
                vals.update({'train/global_physics_steps': physics, 'train/update_index': update,
                             'train/selected_level': level, 'train/completed_episodes': episode['episodes'],
                             'train/memory_bank_age_updates': bank_age})
                if args.mixed_slots and episode['clean_goal_rate'] is not None:
                    vals['train/clean_goal_rate'] = episode['clean_goal_rate']
                if args.mixed_slots:
                    curriculum = mixed_carry[5]
                    probs, ema, counts = map(np.asarray, (curriculum.probabilities, curriculum.ema, curriculum.episodes))
                    step_counts = np.asarray(data['steps'])
                    next_levels = np.asarray(data['next_level'])
                    vals['curriculum/highest_unlocked_level'] = int(curriculum.highest_unlocked)
                    vals['curriculum/recalculations'] = int(curriculum.recalculations)
                    vals['curriculum/completed_episodes_total'] = int(curriculum.completed_total)
                    for i in range(5):
                        vals[f'curriculum/level{i}_probability'] = float(probs[i])
                        if counts[i]:
                            vals[f'curriculum/level{i}_train_success_ema'] = float(ema[i])
                        vals[f'curriculum/level{i}_completed_total'] = int(counts[i])
                        vals[f'train/level{i}_completed_episodes'] = int(np.sum(done & (levels == i)))
                        vals[f'train/level{i}_new_assignments'] = int(np.sum(done & (next_levels == i)))
                        vals[f'train/level{i}_physics_steps'] = int(step_counts[levels == i].sum())
                        vals[f'train/level{i}_occupied_slots'] = int(np.sum(np.asarray(mixed_carry[4]) == i))
                else:
                    for i, prob in enumerate(controller.probabilities()):
                        vals[f'curriculum/level{i}_probability'] = float(prob)
                        vals[f'curriculum/level{i}_train_success_ema'] = float(controller.success[i])
                for i in range(5):
                    vals[f'maps/level{i}_buffer_fill'] = store.fill(i)
                    vals[f'maps/level{i}_generated'] = store.generated[i]
                if args.progressive_curriculum:
                    vals['curriculum/highest_unlocked_level'] = controller.highest_unlocked
                    for i in range(5):
                        vals[f'curriculum/level{i}_completed_groups'] = int(controller.completed_groups[i])
                        vals[f'curriculum/level{i}_partial_group_episodes'] = int(controller.group_episodes[i])
                        if controller.completed_groups[i]:
                            vals[f'curriculum/level{i}_last_group_size'] = int(controller.last_group_size[i])
                            vals[f'curriculum/level{i}_last_group_success'] = float(controller.last_group_mean[i])
                tr.log_metrics(vals, step=physics)
                print(f'update={update} steps={physics} level={level} success={episode["success_rate"]}', flush=True)
                if update % args.checkpoint_every_updates == 0:
                    save_checkpoint(latest, (model, normalizer), dict(config, checkpoint_physics_steps=physics))
                if physics - last_eval >= args.validation_every_steps:
                    start = time.perf_counter()
                    summaries, eval_metrics = [], {}
                    if fresh_generator is not None:
                        wait_start = time.perf_counter()
                        validation = fresh_generator.get()
                        wait_seconds = time.perf_counter() - wait_start
                        device_states = jax.tree_util.tree_map(jax.device_put, validation.states)
                        batches = []
                        with jax.default_matmul_precision('float32'):
                            for begin in range(0, len(validation.levels), args.validation_batch_size):
                                batch = jax.tree_util.tree_map(lambda x: x[begin:begin + args.validation_batch_size], device_states)
                                batches.append(jax.device_get(fast_evaluator(model, normalizer, batch)))
                        result = {k: np.concatenate([np.asarray(b[k]) for b in batches]) for k in batches[0]}
                        if not np.all(result['completed']):
                            raise RuntimeError('fresh validation contains unfinished episodes')
                        records = validation_records(validation, result, physics_steps=physics)
                        records_path = Path(args.checkpoint_dir) / f'validation-{physics}.jsonl'
                        records_path.parent.mkdir(parents=True, exist_ok=True)
                        with records_path.open('x', encoding='utf-8') as handle:
                            for record in records:
                                handle.write(json.dumps(record, separators=(',', ':')) + '\n')
                        tr.log_artifact(records_path, 'validation/episodes')
                        tr.log_dict(validation.manifest, f'validation/manifests/validation-{physics}.json')
                        eval_metrics['perf/validation_prefetch_wait_seconds'] = wait_seconds
                        for i in range(5):
                            indices = np.flatnonzero(validation.levels == i)
                            summary = summarize_validation({k: v[indices] for k, v in result.items()})
                            summaries.append(summary)
                            eval_metrics.update({f'eval/level{i}/{k}': v for k, v in summary.items()})
                        del device_states
                    else:
                        for i in range(5):
                            indices = np.flatnonzero(validation.levels == i)
                            batches = []
                            for begin in range(0, len(indices), args.validation_batch_size):
                                sel = indices[begin:begin + args.validation_batch_size]
                                batch = jax.tree_util.tree_map(lambda x: x[sel], validation.states)
                                batches.append(jax.device_get(evaluators[int(i >= 3)](model, normalizer, batch)))
                            result = {k: np.concatenate([np.asarray(b[k]) for b in batches])
                                      for k in ('goal_reached', 'sim_time', 'collisions', 'mean_speed')}
                            summary = summarize_validation(result)
                            summaries.append(summary)
                            eval_metrics.update({f'eval/level{i}/{k}': v for k, v in summary.items()})
                    rates = validation_goal_rates(summaries, args.stage2_clean)
                    streak = next_goal_streak(streak, rates)
                    validation_path = Path(args.checkpoint_dir) / f'validation-{physics}.eqx'
                    save_checkpoint(validation_path, (model, normalizer), dict(config, checkpoint_physics_steps=physics))
                    tr.log_metrics({**eval_metrics, 'eval/goal_streak': streak,
                                    'perf/evaluation_seconds': time.perf_counter() - start}, step=physics)
                    print(f'validation steps={physics} metric={"clean_goal_rate" if args.stage2_clean else "success_rate"} rates={rates} goal_streak={streak}', flush=True)
                    last_eval = physics
                    if streak >= stop_checks and not args.budget_only:
                        save_checkpoint(latest, (model, normalizer), dict(config, checkpoint_physics_steps=physics))
                        break
                if args.max_physics_steps is not None and physics >= args.max_physics_steps:
                    save_checkpoint(latest, (model, normalizer), dict(config, checkpoint_physics_steps=physics))
                    break
                if args.smoke_updates is not None and update >= args.smoke_updates:
                    save_checkpoint(latest, (model, normalizer), dict(config, checkpoint_physics_steps=physics))
                    break
        tr.log_artifact(latest, 'checkpoints/inference')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
