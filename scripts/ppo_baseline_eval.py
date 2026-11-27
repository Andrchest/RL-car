#!/usr/bin/env python3
"""Evaluate the goal-directed P-controller on the same held-out validation maps.

The observation encodes goal distance and relative bearing; this reproduces the
pcontroller formula in run_simulation.py, but holds actions for three physics
steps to match PPO. It does not consume the reserved test split.
"""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from algorithms.evaluation import evaluate
from algorithms.map_pool import build_pool
from algorithms.selection import summarize_levels
from env.robotaxi import RobotaxiParams
from tracking.mlflow_tracker import tracked_run, check_server


class PController(eqx.Module):
    distance_scale: float = eqx.field(static=True)

    def __call__(self, obs):
        bearing = jnp.arctan2(obs[34], obs[33])
        distance = obs[32] * self.distance_scale
        return jnp.stack([jnp.clip(distance / 6.0 - 0.4 * jnp.abs(bearing), -1, 1),
                          jnp.clip(1.6 * bearing, -1, 1)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--maps-per-level', type=int, default=50)
    p.add_argument('--seed-start', type=int, default=100000)
    p.add_argument('--batch-size', type=int, default=10)
    a = p.parse_args()
    if min(a.maps_per_level, a.batch_size) < 1: p.error('sizes must be positive')
    if not check_server(): raise RuntimeError('MLflow unavailable')
    params = RobotaxiParams()
    seeds = list(range(a.seed_start, a.seed_start + a.maps_per_level))
    pool = build_pool([0, 1, 2], seeds, params, split='validation')
    policy = PController(params.observation.goal_distance_scale)
    run_eval = eqx.filter_jit(lambda s: evaluate(policy, s, params, action_repeat=3))
    rows = {0: [], 1: [], 2: []}
    with tracked_run(run_name='pcontroller-l0l2-validation',
                     tags={'kind': 'baseline', 'algorithm': 'pcontroller', 'split': 'validation',
                           'action_repeat': '3'}, log_system_metrics=True) as tr:
        print('run_id:', tr.run_id, flush=True)
        tr.log_dict({'seed_start': a.seed_start, 'maps_per_level': a.maps_per_level,
                     'action_repeat': 3, 'source': 'scripts/run_simulation.py:pcontroller'},
                    'config/baseline.json')
        tr.log_dict(pool.manifest, 'maps/validation.json')
        start_time = time.perf_counter()
        for level in range(3):
            indices = np.flatnonzero(pool.levels == level)
            for start in range(0, len(indices), a.batch_size):
                selected = indices[start:start + a.batch_size]
                batch = jax.tree_util.tree_map(lambda x: x[selected], pool.states)
                result = jax.device_get(run_eval(batch))
                rows[level].extend({k: float(v[i]) for k, v in result.items()} for i in range(len(selected)))
            print(f'level {level} complete', flush=True)
        summaries, score = summarize_levels(rows)
        metrics = {'eval/overall/success_rate': score[0], 'perf/eval_seconds': time.perf_counter() - start_time}
        for level, summary in summaries.items():
            metrics.update({f'eval/level{level}/{k}': v for k, v in summary.items() if v is not None})
        tr.log_metrics(metrics, step=0)
        tr.log_dict({'rows': rows}, 'evaluation/validation.json')
        print('summary:', summaries, flush=True)


if __name__ == '__main__': main()
