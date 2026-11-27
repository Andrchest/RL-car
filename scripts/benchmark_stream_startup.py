#!/usr/bin/env python3
"""Measure actual default-sized startup pools without starting PPO."""
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    import jax
    from algorithms.parallel_map_pool import build_pool_parallel
    from env.robotaxi import RobotaxiParams
    start = time.perf_counter()
    for name, seeds in [('train', range(256)), ('validation', range(100000, 100050))]:
        since = time.perf_counter()
        pool = build_pool_parallel(range(5), seeds, RobotaxiParams(), split=name, workers=4)
        for leaf in jax.tree_util.tree_leaves(pool.states): leaf.block_until_ready()
        print(name, 'maps', len(pool.levels), 'seconds', time.perf_counter() - since, flush=True)
    print('total_seconds', time.perf_counter() - start, flush=True)


if __name__ == '__main__': main()
