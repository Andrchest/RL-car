#!/usr/bin/env python3
"""Audit a verified checkpoint on fixed held-out maps; never update model or physics."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import equinox as eqx
import jax
import jax.numpy as jnp
import mlflow
import numpy as np
from algorithms.behavior import BehaviorConfig, summarize_behavior, summarize_behavior_levels
from algorithms.behavior_rollout import trace_episode
from algorithms.map_pool import build_pool, validate_splits
from env.maps.generator import generate_map
from env.maps.serialization import to_dict
from env.robotaxi import RobotaxiEnv
from ppo_test_eval import load_policy
from tracking.mlflow_tracker import tracked_run, check_server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--training-run', default='70cad15be3214e7380cb1525855b8ea7')
    p.add_argument('--maps-per-level', type=int, default=50)
    p.add_argument('--seed-start', type=int, default=300000)
    p.add_argument('--batch-size', type=int, default=10)
    p.add_argument('--impulse-threshold', type=float, default=5.)
    p.add_argument('--separation-seconds', type=float, default=.2)
    a = p.parse_args()
    if min(a.maps_per_level, a.batch_size) <= 0: p.error('sizes must be positive')
    if not check_server(): raise RuntimeError('MLflow unavailable')
    sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as temp:
        remote = mlflow.artifacts.download_artifacts(run_id=a.training_run, artifact_path='checkpoints/best/best.eqx', dst_path=temp)
        if hashlib.sha256(Path(remote).read_bytes()).hexdigest() != sha:
            raise ValueError('checkpoint does not match source training run artifact')
    policy, params, config, step = load_policy(a.checkpoint)
    seeds = list(range(a.seed_start, a.seed_start + a.maps_per_level))
    validate_splits(config['seeds']['train'], config['seeds']['validation'], seeds)
    settings = BehaviorConfig(dt=params.dt, impulse_threshold=a.impulse_threshold, separation_seconds=a.separation_seconds)
    pool = build_pool([0, 1, 2], seeds, params, split='behavior_audit_heldout')
    batch_fn = eqx.filter_jit(jax.vmap(lambda state: trace_episode(policy, state, params)))
    rows, traces = [], {}
    with tracked_run(run_name='ppo-128-behavior-audit', tags={'algorithm': 'ppo', 'kind': 'behavior',
                     'task': 'robotaxi', 'architecture': '128x128', 'source_run': a.training_run,
                     'checkpoint_sha256': sha, 'split': 'previously_inspected_test'}, log_system_metrics=True) as tr:
        print('run_id:', tr.run_id, flush=True)
        tr.log_dict({'checkpoint_sha256': sha, 'source_run': a.training_run, 'checkpoint_step': step,
                     'behavior': asdict(settings), 'deterministic': True, 'action_repeat': 3,
                     'jax_default_matmul_precision_env': os.environ.get('JAX_DEFAULT_MATMUL_PRECISION', 'unset'),
                     'device': str(jax.devices()[0]), 'batch_size': a.batch_size,
                     'split_note': 'held-out from training but already inspected; not a fresh final test'}, 'config/audit.json')
        tr.log_dict(pool.manifest, 'maps/audit.json')
        for start in range(0, len(pool.levels), a.batch_size):
            idx = np.arange(start, min(start + a.batch_size, len(pool.levels)))
            batch = jax.tree_util.tree_map(lambda x: x[idx], pool.states)
            end, trace = jax.device_get(batch_fn(batch))
            for j, k in enumerate(idx):
                length = int(end.time[j])
                episode = {name: np.asarray(values[j, :length]) for name, values in trace.items()}
                metrics = summarize_behavior(episode, settings)
                level, seed = int(pool.levels[k]), int(pool.seeds[k])
                row = {'level': level, 'seed': seed, 'success': bool(end.goal_reached[j]),
                       'episode_return': float(end.episode_return[j]), 'duration': float(end.sim_time[j]),
                       'environment_collision_count': int(end.collision_count[j]), **metrics}
                if row['environment_collision_count'] != row['contact_step_count']:
                    raise AssertionError('contact step count differs from environment collision count')
                rows.append(row)
                traces[(level, seed)] = episode
            print(f'evaluated {len(rows)} / {len(pool.levels)}', flush=True)
        metrics = {}
        for level in range(3):
            subset = [r for r in rows if r['level'] == level]
            for name in ('contact_samples', 'contact_step_count', 'contact_time_upper_seconds',
                         'contact_step_fraction', 'impact_event_estimate', 'impact_event_peak_sum',
                         'reverse_time_fraction', 'mean_speed', 'low_speed_time_seconds'):
                metrics[f'behavior/level{level}/{name}_mean'] = float(np.mean([r[name] for r in subset]))
            metrics[f'behavior/level{level}/episodes'] = len(subset)
            metrics[f'behavior/level{level}/success_rate'] = float(np.mean([r['success'] for r in subset]))
        summary = summarize_behavior_levels({level: [r for r in rows if r['level'] == level] for level in range(3)})
        for level, values in summary.items():
            prefix = f'eval/level{level}' if level != 'overall' else 'eval/overall'
            metrics.update({f'{prefix}/{key}': value for key, value in values.items() if value is not None})
        tr.log_metrics(metrics, step=step)
        tr.log_dict({'rows': rows, 'summary': summary}, 'behavior/episodes.json')
        l2 = [r for r in rows if r['level'] == 2]
        categories = {
            'l1-success': next((r for r in rows if r['level'] == 1 and r['success']), None),
            'l2-clean-success': next((r for r in l2 if r['success'] and r['contact_step_count'] == 0), None),
            'l2-contact-success': max((r for r in l2 if r['success']), key=lambda r: r['contact_step_count'], default=None),
            'l2-failure': next((r for r in l2 if not r['success']), None),
            'l2-max-impact': max(l2, key=lambda r: r['impact_event_peak_max'] or 0, default=None),
            'l2-reverse': max(l2, key=lambda r: r['reverse_time_fraction'], default=None),
        }
        for name, row in categories.items():
            if row is None or (name == 'l2-reverse' and row['reverse_time_fraction'] == 0): continue
            episode = traces[(row['level'], row['seed'])]
            frames = [{'step': i, 'throttle': float(t), 'steering': float(s)}
                      for i, (t, s) in enumerate(zip(episode['throttle'], episode['steering']))]
            demo = {'format': 'robotaxi-demo', 'version': 1, 'dt': params.dt,
                    'map': to_dict(generate_map(seed=row['seed'], difficulty=row['level'])),
                    'meta': {'policy': 'ppo', 'reward_mode': 'stage1', 'model_run_id': a.training_run,
                             'checkpoint_sha256': sha, 'checkpoint_step': step, 'deterministic': True,
                             **row}, 'frames': frames}
            tr.log_dict(demo, f'replays/{name}.json')
            tr.log_dict({key: values.tolist() for key, values in episode.items()}, f'traces/{name}.json')
        tr.log_dict({'categories': {k: (None if v is None else {'level': v['level'], 'seed': v['seed']})
                                    for k, v in categories.items()}}, 'behavior/replay-index.json')
        print('summary:', json.dumps(metrics), flush=True)


if __name__ == '__main__': main()
