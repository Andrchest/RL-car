#!/usr/bin/env python3
"""Evaluate trusted recurrent checkpoints on a shared, fresh map set (not a final test)."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', action='append', required=True, metavar='NAME=PATH')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--seed-start', type=int, default=600000)
    p.add_argument('--maps-per-level', type=int, default=512)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max-episode-steps', type=int, default=3600)
    args = p.parse_args()
    if args.maps_per_level <= 0 or args.workers <= 0 or args.max_episode_steps <= 0:
        p.error('sizes must be positive')
    if args.seed_start < 500000 or args.seed_start + args.maps_per_level > 1000000:
        p.error('exploratory seeds must stay in [500000, 1000000), outside training and reserved final test')
    candidates = []
    for item in args.checkpoint:
        name, sep, path = item.partition('=')
        if not sep or not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
            p.error('checkpoints must have unique NAME=PATH and safe names')
        candidates.append((name, Path(path).resolve(strict=True)))
    if len({name for name, _ in candidates}) != len(candidates):
        p.error('duplicate candidate names')
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=False)
    import jax
    import equinox as eqx
    import numpy as np
    from algorithms.parallel_map_pool import build_pool_parallel
    from algorithms.recurrent_evaluation import evaluate_recurrent_batched
    from algorithms.recurrent_inference import load_recurrent_policy
    from algorithms.streaming_training import summarize_validation
    from algorithms.fresh_validation import validation_records
    from env.robotaxi import RobotaxiParams
    from ppo_lstm_stream_train import stage2_reward_params_for_level
    params = RobotaxiParams(max_episode_steps=args.max_episode_steps, max_episode_time=args.max_episode_steps / 60.)
    start = time.perf_counter()
    with jax.default_device(jax.devices('cpu')[0]):
        pool = build_pool_parallel(range(5), range(args.seed_start, args.seed_start + args.maps_per_level), params,
                                   split='exploratory-shared-maps', workers=args.workers, reverse_level0=True)
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), pool.states)
    print('MAPS', len(pool.levels), 'seconds', round(time.perf_counter()-start, 2), flush=True)
    states = jax.tree_util.tree_map(lambda x: jax.device_put(x, jax.devices('gpu')[0]), pool.states)
    eval_params = stage2_reward_params_for_level(0, args.max_episode_steps)
    evaluate = eqx.filter_jit(lambda m, n, s: evaluate_recurrent_batched(m, n, s, eval_params))
    (outdir / 'manifest.json').write_text(json.dumps(pool.manifest, indent=2), encoding='utf-8')
    for name, path in candidates:
        started = time.perf_counter()
        model, normalizer, config = load_recurrent_policy(path)
        with jax.default_matmul_precision('float32'):
            result = jax.device_get(evaluate(model, normalizer, states))
        if not np.all(result['completed']):
            raise RuntimeError(f'{name}: unfinished episodes')
        records = validation_records(pool, result, physics_steps=config.get('checkpoint_physics_steps', 0))
        with (outdir / f'{name}.jsonl').open('x', encoding='utf-8') as f:
            for row in records:
                f.write(json.dumps(row, separators=(',', ':')) + '\n')
        summaries = []
        for level in range(5):
            sel = np.flatnonzero(pool.levels == level)
            summaries.append(summarize_validation({key: np.asarray(value)[sel] for key, value in result.items()}))
        summary = {'name': name, 'checkpoint': str(path), 'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                   'checkpoint_physics_steps': config.get('checkpoint_physics_steps'),
                   'seed_start': args.seed_start, 'maps_per_level': args.maps_per_level,
                   'manifest_sha256': pool.manifest['sha256'], 'elapsed_seconds': time.perf_counter()-started,
                   'levels': summaries}
        (outdir / f'{name}.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print('RESULT', name, 'seconds', round(summary['elapsed_seconds'], 2),
              'clean', [round(v['clean_goal_rate'], 5) for v in summaries],
              'goal', [round(v['success_rate'], 5) for v in summaries], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
