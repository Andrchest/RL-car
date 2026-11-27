#!/usr/bin/env python3
"""CPU-only map creation benchmark; no changes to environment or training."""
from __future__ import annotations
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from algorithms.parallel_map_generation import generate_maps
from env.maps.generator import generate_map
from env.maps.serialization import dumps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=20, help='number per level')
    args = parser.parse_args()
    if args.count < 1: parser.error('count must be positive')
    requests = [(level, seed) for level in range(5) for seed in range(args.count)]
    reference = []
    for level in range(5):
        elapsed, sizes = [], []
        for seed in range(args.count):
            start = time.perf_counter()
            spec = generate_map(seed=seed, difficulty=level)
            elapsed.append(time.perf_counter() - start)
            encoded = dumps(spec).encode()
            sizes.append(len(encoded))
            reference.append(encoded)
        print('LEVEL', level, 'count', args.count, 'mean_ms', 1000 * statistics.mean(elapsed),
              'median_ms', 1000 * statistics.median(elapsed), 'max_ms', 1000 * max(elapsed),
              'json_mean_bytes', statistics.mean(sizes), flush=True)
    for workers in (1, 2, 4):
        start = time.perf_counter()
        output = [dumps(spec).encode() for spec in generate_maps(requests, workers=workers, chunk_size=4)]
        duration = time.perf_counter() - start
        assert output == reference, 'parallel output changed map identity or order'
        print('POOL workers', workers, 'maps', len(output), 'seconds', duration,
              'maps_per_second', len(output) / duration, 'identical', True, flush=True)
    # Kept after multiprocessing to avoid initializing JAX in spawned workers.
    import jax
    from algorithms.map_pool import build_pool
    from env.robotaxi import RobotaxiParams
    start = time.perf_counter()
    pool = build_pool(range(5), range(args.count), RobotaxiParams(), split='benchmark')
    for leaf in jax.tree_util.tree_leaves(pool.states): leaf.block_until_ready()
    elapsed = time.perf_counter() - start
    total_bytes = sum(leaf.nbytes for leaf in jax.tree_util.tree_leaves(pool.states))
    print('CURRENT_FULL_POOL maps', len(requests), 'seconds', elapsed,
          'maps_per_second', len(requests) / elapsed, 'state_bytes_per_map', total_bytes / len(requests), flush=True)
    from algorithms.parallel_map_pool import build_pool_parallel
    for workers in (1, 2, 4):
        start = time.perf_counter()
        candidate = build_pool_parallel(range(5), range(args.count), RobotaxiParams(),
                                        split='benchmark', workers=workers, chunk_size=4)
        for leaf in jax.tree_util.tree_leaves(candidate.states): leaf.block_until_ready()
        duration = time.perf_counter() - start
        assert candidate.manifest == pool.manifest
        print('NEW_FULL_POOL workers', workers, 'maps', len(requests), 'seconds', duration,
              'maps_per_second', len(requests) / duration, 'manifest_identical', True, flush=True)


if __name__ == '__main__':
    main()
