#!/usr/bin/env python3
"""Warm, interleaved full-pool comparison using CPU and identical seeds."""
from pathlib import Path
import sys
import time
import statistics
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    import jax
    from algorithms.map_pool import build_pool
    from algorithms.parallel_map_pool import build_pool_parallel
    from env.robotaxi import RobotaxiParams
    params = RobotaxiParams()
    def run(name):
        start = time.perf_counter()
        if name == 'current':
            pool = build_pool(range(5), range(20), params, split='fair')
        else:
            pool = build_pool_parallel(range(5), range(20), params, split='fair', workers=4, chunk_size=4)
        for x in jax.tree_util.tree_leaves(pool.states): x.block_until_ready()
        return time.perf_counter() - start, pool.manifest['sha256']
    for name in ('current', 'new'): run(name)
    measured = {'current': [], 'new': []}
    digests = set()
    for order in (('current', 'new'), ('new', 'current'), ('current', 'new')):
        for name in order:
            seconds, digest = run(name)
            measured[name].append(seconds)
            digests.add(digest)
            print(name, seconds, digest, flush=True)
    assert len(digests) == 1
    print('SUMMARY', {name: {'seconds': values, 'median_seconds': statistics.median(values),
                             'median_maps_per_second': 100 / statistics.median(values)}
                      for name, values in measured.items()}, flush=True)


if __name__ == '__main__': main()
