#!/usr/bin/env python3
"""Fixed-budget Level 0–2 PPO trainer (experimental; see docs before use)."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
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
import mlflow
from algorithms.checkpoint import save_checkpoint, load_checkpoint
from algorithms.curriculum import Curriculum, Phase, AdaptiveState, update_adaptive
from algorithms.evaluation import evaluate
from algorithms.behavior import BehaviorConfig, summarize_behavior, summarize_behavior_levels
from algorithms.behavior_rollout import trace_episode
from algorithms.inference import InferencePolicy
from algorithms.map_pool import build_pool, validate_splits
from algorithms.normalization import RunningStats, update_stats, normalize
from algorithms.ppo import ActorCritic
from algorithms.resources import ResourceSampler
from algorithms.provenance import runtime_manifest
from algorithms.rollout import collect_rollout, robotaxi_step
from algorithms.selection import summarize_levels, is_better
from algorithms.training import optimize_rollout
from env.robotaxi import RobotaxiEnv, RobotaxiParams
from tracking.mlflow_tracker import tracked_run, check_server


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase-budgets', type=int, nargs='+', required=True, metavar='STEPS',
                   help='four L0–L2 budgets, or five L0–L4 budgets with --fullmaps')
    p.add_argument('--fullmaps', action='store_true', help='five-level L0–L4 curriculum')
    p.add_argument('--adaptive', action='store_true', help='advance by validation success, stop at all-level success')
    p.add_argument('--num-envs', type=int, default=32)
    p.add_argument('--rollout-length', type=int, default=256)
    p.add_argument('--minibatch-size', type=int, default=1024)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--kind', choices=['train', 'pilot', 'smoke', 'profile'], default='train')
    p.add_argument('--hidden-width', type=int, choices=[128, 192, 256], default=128)
    p.add_argument('--train-maps-per-level', type=int, default=32)
    p.add_argument('--validation-maps-per-level', type=int, default=50)
    p.add_argument('--eval-every-steps', type=int, default=250000)
    p.add_argument('--max-episode-steps', type=int, default=3600)
    p.add_argument('--eval-batch-size', type=int, default=10)
    p.add_argument('--behavior-eval', action='store_true', help='collect per-step behavioral evaluation traces')
    p.add_argument('--checkpoint-dir', required=True)
    p.add_argument('--async-mlflow', action='store_true', help='send MLflow metrics from a bounded background queue')
    p.add_argument('--smoke-stop-after-updates', type=int, default=None, help='smoke only: stop at a checkpointed update count')
    p.add_argument('--benchmark-seconds', type=float, default=None,
                   help='profile only: stop this temporary run after this many seconds following first update')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--parent-run-id', default=None, help='MLflow run that produced the resumed checkpoint')
    p.add_argument('--stop-after-steps', type=int, default=None,
                   help='stop at a fullmaps curriculum boundary, preserving resumable checkpoint')
    p.add_argument('--wall-time-seconds', type=float, default=None,
                   help='equal-time experiment: training loop budget; final evaluation excluded')
    return p.parse_args()


def main():
    args = parse_args()
    if len(args.phase_budgets) != (5 if args.fullmaps else 4):
        raise ValueError('fullmaps requires five phase budgets; L0–L2 requires four')
    if args.smoke_stop_after_updates is not None and (args.kind != 'smoke' or args.smoke_stop_after_updates <= 0):
        raise ValueError('smoke-stop-after-updates requires kind=smoke and a positive update count')
    if args.adaptive and (not args.fullmaps or args.wall_time_seconds is not None or args.benchmark_seconds is not None or args.stop_after_steps is not None):
        raise ValueError('adaptive requires fullmaps and cannot use fixed-time, benchmark, or fixed-step stopping')
    if args.benchmark_seconds is not None and (args.kind != 'profile' or args.resume or not np.isfinite(args.benchmark_seconds) or args.benchmark_seconds <= 0):
        raise ValueError('benchmark-seconds requires kind=profile, no resume, and a positive finite duration')
    if args.fullmaps and args.wall_time_seconds is not None:
        raise ValueError('fullmaps comparison uses fixed physics-step curriculum, not wall time')
    boundaries = np.cumsum(args.phase_budgets).tolist()
    if args.stop_after_steps is not None and (not args.fullmaps or args.stop_after_steps not in boundaries):
        raise ValueError('stop-after-steps must be a fullmaps phase boundary')
    if min(args.phase_budgets + [args.num_envs, args.rollout_length, args.minibatch_size,
            args.train_maps_per_level, args.validation_maps_per_level, args.eval_every_steps,
            args.max_episode_steps, args.eval_batch_size]) <= 0:
        raise ValueError('budgets and sizes must be positive')
    if args.wall_time_seconds is not None and (not np.isfinite(args.wall_time_seconds) or args.wall_time_seconds <= 0 or args.resume):
        raise ValueError('wall-time budget must be finite, positive, and cannot be resumed')
    if args.num_envs * args.rollout_length % args.minibatch_size:
        raise ValueError('rollout size must be divisible by minibatch size')
    import os
    disabled = os.environ.get('MLFLOW_DISABLED', '').lower() in ('1', 'true', 'yes')
    if not disabled and not check_server():
        raise RuntimeError('MLflow is unavailable; no training started')
    seeds = {'train': list(range(args.train_maps_per_level)),
             'validation': list(range(100000, 100000 + args.validation_maps_per_level)),
             'test': list(range(400000, 400000 + 100)) if args.fullmaps else list(range(200000, 200000 + 100))}
    validate_splits(*seeds.values())
    levels = list(range(5 if args.fullmaps else 3))
    if args.adaptive:
        schedule = Curriculum([Phase(chr(65 + i), args.phase_budgets[i], tuple(1. if j <= i else 0. for j in range(5))) for i in range(5)])
    elif args.fullmaps:
        initial_weights = (1., 1., 1., 2., 2.) if args.benchmark_seconds is not None else (1., 1., 0., 0., 0.)
        schedule = Curriculum([Phase('A', args.phase_budgets[0], initial_weights),
                               Phase('B', args.phase_budgets[1], (1., 1., 1., 0., 0.)),
                               Phase('C', args.phase_budgets[2], (1., 1., 1., 1., 0.)),
                               Phase('D', args.phase_budgets[3], (1., 1., 1., 1., 1.)),
                               Phase('E', args.phase_budgets[4], (1., 1., 1., 2., 2.))])
    else:
        schedule = Curriculum([Phase('A', args.phase_budgets[0], (1., 0., 0.)),
                               Phase('B', args.phase_budgets[1], (.5, .5, 0.)),
                               Phase('C', args.phase_budgets[2], (1., 1., 1.)),
                               Phase('D', args.phase_budgets[3], (1., 1., 1.))])
    config = {'checkpoint_state_version': 2, 'seed': args.seed, 'model': {'hidden_width': args.hidden_width, 'hidden_layers': 2},
              'env': {'num_envs': args.num_envs, 'max_episode_steps': args.max_episode_steps,
                      'reward': 'stage1', 'physics_dt': 1/60, 'action_repeat': 3},
              'ppo': {'gamma': .999, 'gae_lambda': .95, 'learning_rate': .0003,
                      'rollout_length': args.rollout_length, 'minibatch_size': args.minibatch_size,
                      'epochs': 4, 'max_grad_norm': .5, 'clip_epsilon': .2,
                      'value_coef': .5, 'entropy_coef': .01, 'bootstrap_timeout': False},
              'curriculum': [{'name': p.name, 'physics_steps': p.physics_steps,
                              'level_weights': list(p.level_weights)} for p in schedule.phases],
              'seeds': seeds, 'eval_every_steps': args.eval_every_steps,
              'eval_batch_size': args.eval_batch_size,
              'best_rule': 'equal-level success, then mean successful time-to-goal'}
    if args.fullmaps:
        config['fullmaps'] = True
    if args.adaptive:
        config['checkpoint_state_version'] = 3
        config['adaptive_curriculum'] = {'advance_success': .8, 'advance_consecutive': 2,
                                         'goal_success': .95, 'goal_consecutive': 2,
                                         'training_weights': 'uniform over levels 0..current',
                                         'physics_step_budget': None,
                                         'note': 'phase physics_steps fields are ignored in adaptive mode'}
    if args.behavior_eval:
        config['behavior_eval'] = True
        config['behavior_eval_config'] = asdict(BehaviorConfig())
    if args.wall_time_seconds is not None:
        config['wall_time_seconds'] = args.wall_time_seconds
        config['time_budget_semantics'] = 'training loop including compilation and logging; evaluation excluded; finish current update'
        config['curriculum_mode'] = 'equal wall-time quarters excluding evaluation'
    params = RobotaxiParams(max_episode_steps=args.max_episode_steps,
                            max_episode_time=args.max_episode_steps / 60.)
    print('Preparing disjoint map pools...', flush=True)
    map_start = time.perf_counter()
    train = build_pool(levels, seeds['train'], params, split='train')
    validation = build_pool(levels, seeds['validation'], params, split='validation')
    map_generation_seconds = time.perf_counter() - map_start
    weights = [train.probabilities(p.level_weights) for p in schedule.phases]
    key = jax.random.PRNGKey(args.seed)
    key, model_key, sample_key = jax.random.split(key, 3)
    model = ActorCritic(model_key, hidden_width=args.hidden_width)
    opt = optax.chain(optax.clip_by_global_norm(.5), optax.adam(.0003))
    optimizer_state = opt.init(eqx.filter(model, eqx.is_inexact_array))
    idx = jax.random.choice(sample_key, len(train.levels), shape=(args.num_envs,), p=weights[0])
    states = (jax.tree_util.tree_map(lambda a: a[idx], train.states), idx)
    pool_with_ids = (train.states, jnp.arange(len(train.levels), dtype=jnp.int32))
    def observe(wrapped): return RobotaxiEnv.get_observation(wrapped[0], params)[0].as_vector()
    def wrapped_step(wrapped, action):
        observation, state, reward, done, truncated = robotaxi_step(wrapped[0], action, params)
        return observation, (state, wrapped[1]), reward, done, truncated
    observations = jax.vmap(observe)(states)
    normalizer = RunningStats.create()
    initial = (model, optimizer_state, normalizer, states, observations, key,
               jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.float32(-1), jnp.float32(-jnp.inf), jnp.int32(0))
    if args.adaptive:
        # Host int64 counters avoid int32 overflow for user-requested unlimited runs.
        initial = (*initial[:6], np.asarray(0, np.int64), np.asarray(0, np.int64),
                   np.asarray(0, np.int64), *initial[9:11], np.asarray(0, np.int64),
                   np.asarray([0, 0, 0, 0], np.int64))
    directory = Path(args.checkpoint_dir)
    latest, best = directory / 'latest.eqx', directory / 'best.eqx'
    if args.parent_run_id and not args.resume:
        raise ValueError('parent-run-id requires --resume')
    parent_checkpoint_sha256 = None
    if args.resume:
        import hashlib
        parent_checkpoint_sha256 = hashlib.sha256(latest.read_bytes()).hexdigest()
        initial, _ = load_checkpoint(latest, initial, expected_config=config)
    model, optimizer_state, normalizer, states, observations, key, physics, policy_steps, update, best_success, best_time, last_eval = initial[:12]
    adaptive_state = AdaptiveState(*(int(x) for x in initial[12])) if args.adaptive else None
    if args.adaptive:
        physics, policy_steps, update, last_eval = map(int, (physics, policy_steps, update, last_eval))
    def snapshot_state(eval_step):
        counters = ((np.asarray(physics, np.int64), np.asarray(policy_steps, np.int64), np.asarray(update, np.int64))
                    if args.adaptive else (physics, policy_steps, update))
        core = (model, optimizer_state, normalizer, states, observations, key, *counters, best_success, best_time,
                np.asarray(eval_step, np.int64) if args.adaptive else jnp.int32(eval_step))
        return (*core, np.asarray([adaptive_state.level, adaptive_state.passing_streak, adaptive_state.goal_streak,
                                   int(adaptive_state.finished)], np.int64)) if args.adaptive else core
    def gather(states, observations, key, model, normalizer, probabilities, budget):
        return collect_rollout(wrapped_step, observe, states,
                               observations, pool_with_ids, key, model, normalizer,
                               args.rollout_length, 3, .999, probabilities,
                               remaining_budget=budget if args.fullmaps else None)
    gather = eqx.filter_jit(gather)
    optimize = eqx.filter_jit(lambda model, state, data, key: optimize_rollout(
        model, state, opt, data, key, num_epochs=4, minibatch_size=args.minibatch_size))
    eval_jit = eqx.filter_jit(lambda policy, states: evaluate(policy, states, params))
    trace_jit = eqx.filter_jit(jax.vmap(lambda policy, state: trace_episode(policy, state, params), in_axes=(None, 0)))
    mlflow.set_system_metrics_sampling_interval(5)
    sampler = ResourceSampler(5.)
    sampler.start_background(interval_seconds=.5)
    scope = 'fullmaps' if args.fullmaps else 'l0l2'
    with tracked_run(run_name=f'ppo-{args.hidden_width}-{scope}-{args.kind}-seed{args.seed}',
        tags={'algorithm': 'ppo', 'kind': args.kind, 'task': 'robotaxi', 'stage': 2, 'model': 'mlp',
              'architecture': f'{args.hidden_width}x{args.hidden_width}', 'training_seed': args.seed,
              'reward_mode': 'stage1', 'training_origin': 'scratch',
              'comparison_group': 'fullmaps-adaptive-1024' if args.adaptive else 'fullmaps-fixed' if args.fullmaps else 'l0l2',
              'hidden_width': args.hidden_width, 'seed': args.seed, 'curriculum': 'success-adaptive' if args.adaptive else 'fullmaps' if args.fullmaps else 'fixed',
              'device': str(jax.devices()[0]), 'metrics_logging': 'async' if args.async_mlflow else 'sync'},
        log_system_metrics=True, async_metrics=args.async_mlflow) as tr:
        tr.log_config(config)
        if args.resume:
            tr.set_tags({'training_origin': 'scratch_resume',
                         'parent_checkpoint_sha256': parent_checkpoint_sha256,
                         **({'parent_run_id': args.parent_run_id} if args.parent_run_id else {})})
            tr.log_dict({'parent_run_id': args.parent_run_id, 'parent_checkpoint': str(latest),
                         'parent_checkpoint_sha256': parent_checkpoint_sha256,
                         'starting_physics_steps': int(physics)}, 'config/resume-provenance.json')
        if args.stop_after_steps is not None:
            tr.log_params({'stop_after_physics_steps': args.stop_after_steps})
        tr.log_dict(config, 'config/resolved.json')
        tr.log_dict(runtime_manifest(ROOT, model), 'config/runtime-provenance.json')
        tr.log_metrics({'perf/map_generation_seconds': map_generation_seconds}, step=int(physics))
        tr.log_dict(train.manifest, 'maps/train.json')
        tr.log_dict(validation.manifest, 'maps/validation.json')
        tr.log_dict({'seeds': seeds['test'], 'note': 'reserved, never used for tuning'}, 'maps/test.json')
        print('run_id:', tr.run_id, flush=True)
        train_started = time.perf_counter()
        start_physics, start_policy_steps, start_updates = int(physics), int(policy_steps), int(update)
        evaluation_seconds = 0.0
        benchmark_started = None
        benchmark_start_steps = 0
        benchmark_start_updates = 0
        while True:
            if args.smoke_stop_after_updates is not None and int(update) >= args.smoke_stop_after_updates:
                print(f'smoke stopped at update {int(update)}', flush=True)
                break
            if benchmark_started is not None and time.perf_counter() - benchmark_started >= args.benchmark_seconds:
                active_elapsed = time.perf_counter() - benchmark_started
                tr.flush_metrics()
                bench_elapsed = time.perf_counter() - benchmark_started
                tr.log_metrics({'perf/benchmark_seconds': bench_elapsed,
                                'perf/benchmark_active_seconds': active_elapsed,
                                'perf/benchmark_flush_seconds': bench_elapsed - active_elapsed,
                                'perf/benchmark_active_steps_per_second': (int(physics) - benchmark_start_steps) / active_elapsed,
                                'perf/benchmark_physics_steps_per_second': (int(physics) - benchmark_start_steps) / bench_elapsed,
                                'perf/benchmark_updates': int(update) - benchmark_start_updates}, step=int(physics))
                break
            elapsed_train = time.perf_counter() - train_started - evaluation_seconds
            if args.stop_after_steps is not None and int(physics) >= args.stop_after_steps:
                print(f'checkpointed stop at physical step {int(physics)}', flush=True)
                break
            if args.adaptive:
                if adaptive_state.finished: break
                phase_index = adaptive_state.level
                phase_config = schedule.phases[phase_index]
            elif args.wall_time_seconds is None:
                phase = schedule.phase_at(int(physics))
                if phase is None: break
                phase_index, phase_config = phase
            else:
                phase_index = min(3, int(4 * elapsed_train / args.wall_time_seconds))
                phase_config = schedule.phases[phase_index]
            start = time.perf_counter()
            phase_end = sum(p.physics_steps for p in schedule.phases[:phase_index + 1])
            budget = (jnp.int32(args.num_envs * args.rollout_length * 3) if args.adaptive else
                      jnp.int32(max(0, phase_end - int(physics))) if args.fullmaps else jnp.int32(0))
            (states, observations, key), data = gather(states, observations, key, model, normalizer, weights[phase_index], budget)
            jax.block_until_ready(data['reward'])
            rollout_s = time.perf_counter() - start
            checks = ('raw_obs', 'terminal_obs', 'action', 'pre_tanh', 'old_log_prob',
                      'values', 'next_values', 'reward')
            finite_rollout = jnp.all(jnp.stack([jnp.all(jnp.isfinite(data[name])) for name in checks]))
            if not bool(finite_rollout):
                raise FloatingPointError('nonfinite observation, action, reward, or value in rollout')
            start = time.perf_counter()
            model2, opt2, metrics, key = optimize(model, optimizer_state, data, key)
            jax.block_until_ready(metrics['total_loss'])
            optimize_s = time.perf_counter() - start
            valid = data.get('valid')
            raw_for_diagnostics = data['raw_obs'] if valid is None else data['raw_obs'].reshape(-1, 43)[np.asarray(valid).reshape(-1)]
            _, obs_diagnostics = normalize(normalizer, raw_for_diagnostics)
            norm2, bad = update_stats(normalizer, data['raw_obs'], mask=valid)
            if int(bad) or not bool(metrics['finite']):
                raise FloatingPointError(f'nonfinite observations={int(bad)}, finite update={bool(metrics["finite"])}')
            model, optimizer_state, normalizer = model2, opt2, norm2
            physical_delta = int(jnp.sum(data['steps']))
            physics += physical_delta
            policy_delta = int(jnp.sum(valid)) if valid is not None else args.num_envs * args.rollout_length
            policy_steps += policy_delta
            update += 1
            step = int(physics)
            values = {f'train/{k}': float(v) for k, v in metrics.items()}
            values.update({f'obs/{k}': float(v) for k, v in obs_diagnostics.items()})
            values['obs/wheel_omega_abs_p95'] *= params.observation.speed_scale / params.vehicle.wheel_radius
            values['obs/wheel_omega_abs_max'] *= params.observation.speed_scale / params.vehicle.wheel_radius
            values['train/log_std_longitudinal'] = float(model.log_std[0])
            values['train/log_std_steering'] = float(model.log_std[1])
            values['train/learning_rate'] = .0003
            values['train/nonfinite_observation_count'] = int(bad)
            values['train/completed_episodes_this_update'] = int(jnp.sum(data['done']))
            values['perf/rollout_plus_optimization_steps_per_second'] = physical_delta / (rollout_s + optimize_s)
            values['perf/policy_steps_per_second_rollout'] = policy_delta / rollout_s
            if int(update) == 1:
                values['perf/compile_and_first_rollout_seconds'] = rollout_s
                values['perf/compile_and_first_optimization_seconds'] = optimize_s
            values.update({'train/global_physics_steps': step, 'train/global_policy_steps': int(policy_steps),
                           'train/update_index': int(update), 'train/curriculum_phase': phase_index,
                           'perf/rollout_seconds': rollout_s, 'perf/optimization_seconds': optimize_s,
                           'perf/physics_steps_per_second': physical_delta / rollout_s})
            completed = np.asarray(data['done'])
            episode_maps = np.asarray(data['episode_map_index'])
            episode_levels = train.levels[episode_maps]
            for level in levels:
                mask = completed & (episode_levels == level)
                count = int(mask.sum())
                if count:
                    goals = np.asarray(data['episode_goal'])[mask]
                    duration = np.asarray(data['episode_time'])[mask]
                    prefix = f'episode/level{level}'
                    values.update({f'{prefix}/episodes': count,
                                   f'{prefix}/success_rate': float(np.mean(goals)),
                                   f'{prefix}/return_mean': float(np.mean(np.asarray(data['episode_return'])[mask])),
                                   f'{prefix}/length_mean': float(np.mean(duration * 60.)),
                                   f'{prefix}/collisions_mean': float(np.mean(np.asarray(data['episode_collisions'])[mask])),
                                   f'{prefix}/timeout_rate': float(1. - np.mean(goals))})
                    if np.any(goals):
                        values[f'{prefix}/time_to_goal_mean'] = float(np.mean(duration[goals]))
            sample = sampler.sample(force=True)
            if sample: values.update(sample)
            log_started = time.perf_counter()
            tr.log_metrics(values, step=step)
            log_seconds = time.perf_counter() - log_started
            metric_name = 'perf/train_metrics_enqueue_seconds' if args.async_mlflow else 'perf/train_metrics_logging_seconds'
            tr.log_metrics({metric_name: log_seconds}, step=step)
            elapsed_train = time.perf_counter() - train_started - evaluation_seconds
            time_finished = args.wall_time_seconds is not None and elapsed_train >= args.wall_time_seconds
            perform_eval = (step - int(last_eval) >= args.eval_every_steps or time_finished or
                            (not args.adaptive and args.wall_time_seconds is None and schedule.phase_at(step) is None))
            tr.log_metrics({'perf/training_elapsed_seconds': elapsed_train}, step=step)
            rows = {level: [] for level in levels}
            behavior_rows = {level: [] for level in levels}
            if perform_eval:
                eval_started = time.perf_counter()
                policy = InferencePolicy(model.actor, normalizer)
                for level in levels:
                    indices = np.flatnonzero(validation.levels == level)
                    for start in range(0, len(indices), args.eval_batch_size):
                        selected = indices[start:start + args.eval_batch_size]
                        batch = jax.tree_util.tree_map(lambda x: x[selected], validation.states)
                        if args.behavior_eval:
                            end, trace = jax.device_get(trace_jit(policy, batch))
                            for i in range(len(selected)):
                                length = int(end.time[i])
                                episode = {name: np.asarray(values[i, :length]) for name, values in trace.items()}
                                behavior = summarize_behavior(episode, BehaviorConfig(dt=params.dt))
                                row = {'success': bool(end.goal_reached[i]), 'duration': float(end.sim_time[i]),
                                       'episode_return': float(end.episode_return[i]), **behavior}
                                behavior_rows[level].append(row)
                                rows[level].append({'goal_reached': row['success'], 'episode_return': row['episode_return'],
                                                    'collisions': float(end.collision_count[i]),
                                                    'time_to_goal': row['duration'] if row['success'] else None})
                        else:
                            result = jax.device_get(eval_jit(policy, batch))
                            rows[level].extend({k: float(v[i]) for k, v in result.items()} for i in range(len(selected)))
                summaries, score = summarize_levels(rows)
                if args.adaptive:
                    adaptive_state = update_adaptive(adaptive_state, [summaries[level]['success_rate'] for level in levels])
                    print(f'adaptive next_level={adaptive_state.level} pass_streak={adaptive_state.passing_streak} goal_streak={adaptive_state.goal_streak} finished={adaptive_state.finished}', flush=True)
                eval_metrics = {'eval/overall/success_rate': score[0]}
                if args.adaptive:
                    eval_metrics.update({'curriculum/next_level': adaptive_state.level,
                                         'curriculum/passing_streak': adaptive_state.passing_streak,
                                         'curriculum/goal_streak': adaptive_state.goal_streak,
                                         'curriculum/finished': int(adaptive_state.finished)})
                for level, summary in summaries.items():
                    eval_metrics.update({f'eval/level{level}/{k}': v for k, v in summary.items() if v is not None})
                if args.behavior_eval:
                    behavior_summary = summarize_behavior_levels(behavior_rows)
                    for level, summary in behavior_summary.items():
                        prefix = f'eval/level{level}' if level != 'overall' else 'eval/overall'
                        eval_metrics.update({f'{prefix}/{k}': v for k, v in summary.items() if v is not None})
                    tr.log_dict({'step': step, 'rows': behavior_rows, 'summary': behavior_summary},
                                f'evaluation/behavior-step-{step}.json')
                tr.log_metrics(eval_metrics, step=step)
                tr.log_dict({'step': step, 'rows': rows}, f'evaluation/step-{step}.json')
                if is_better(score, (float(best_success), float(best_time)) if float(best_success) >= 0 else None):
                    best_success, best_time = jnp.float32(score[0]), jnp.float32(score[1])
                    save_checkpoint(best, snapshot_state(step), config)
                    tr.log_artifact(best, 'checkpoints/best')
                last_eval = step if args.adaptive else jnp.int32(step)
                evaluation_seconds += time.perf_counter() - eval_started
                tr.log_metrics({'perf/evaluation_total_seconds': evaluation_seconds}, step=step)
            checkpoint_started = time.perf_counter()
            save_checkpoint(latest, snapshot_state(last_eval), config)
            tr.log_metrics({'perf/latest_checkpoint_seconds': time.perf_counter() - checkpoint_started}, step=step)
            print(f'update={int(update)} steps={step} phase={phase_config.name}', flush=True)
            if args.benchmark_seconds is not None and benchmark_started is None:
                tr.log_metrics({'perf/benchmark_warmup_steps': step}, step=step)
                benchmark_started = time.perf_counter()
                benchmark_start_steps, benchmark_start_updates = step, int(update)
            if time_finished: break
        tr.log_artifact(latest, 'checkpoints/latest')
        total_elapsed = time.perf_counter() - train_started
        summary = sampler.summary()
        summary.update({'perf/total_loop_seconds': total_elapsed,
                        'perf/loop_end_to_end_physics_steps_per_second': (int(physics) - start_physics) / total_elapsed,
                        'perf/loop_end_to_end_policy_steps_per_second': (int(policy_steps) - start_policy_steps) / total_elapsed,
                        'perf/loop_updates_per_second': (int(update) - start_updates) / total_elapsed})
        tr.log_metrics(summary, step=int(physics))
    sampler.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
