#!/usr/bin/env python3
"""Real large CPU pools; isolated child per size, resource-guarded."""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def worker(size):
    import psutil
    import jax
    from algorithms.parallel_map_pool import build_pool_parallel
    from env.robotaxi import RobotaxiParams
    proc = psutil.Process()
    stop = threading.Event()
    stats = {'rss_peak': 0, 'tree_rss_peak': 0, 'available_min': psutil.virtual_memory().available}
    def sample():
        while not stop.is_set():
            try:
                root = proc.memory_info().rss
                children = sum(p.memory_info().rss for p in proc.children(recursive=True) if p.is_running())
                stats['rss_peak'] = max(stats['rss_peak'], root)
                stats['tree_rss_peak'] = max(stats['tree_rss_peak'], root + children)
                stats['available_min'] = min(stats['available_min'], psutil.virtual_memory().available)
            except psutil.Error:
                pass
            stop.wait(.5)
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    start = time.perf_counter()
    def progress(done, total):
        if done % 1000 != 0 and done != total:
            return
        available = psutil.virtual_memory().available
        rss = proc.memory_info().rss
        print('PROGRESS', size, done, '/', total, 'seconds', round(time.perf_counter()-start, 1),
              'parent_rss_gib', round(rss / 2**30, 3), 'available_gib', round(available / 2**30, 3), flush=True)
        if available < 3 * 2**30 or rss > 6 * 2**30:
            raise RuntimeError('memory safety stop: available <3 GiB or parent RSS >6 GiB')
    try:
        pool = build_pool_parallel(range(5), range(size // 5), RobotaxiParams(), split='capacity-benchmark',
                                   workers=4, chunk_size=8, progress=progress)
        for leaf in jax.tree_util.tree_leaves(pool.states): leaf.block_until_ready()
        duration = time.perf_counter() - start
        bytes_states = sum(leaf.nbytes for leaf in jax.tree_util.tree_leaves(pool.states))
        assert len(pool.levels) == size and len(pool.manifest['maps']) == size
        print('RESULT maps', size, 'seconds', round(duration, 3), 'maps_per_second', round(size / duration, 2),
              'state_bytes', bytes_states, 'parent_peak_gib', round(stats['rss_peak'] / 2**30, 3),
              'process_tree_peak_gib', round(stats['tree_rss_peak'] / 2**30, 3),
              'available_min_gib', round(stats['available_min'] / 2**30, 3), flush=True)
    finally:
        stop.set()
        sampler.join()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker-size', type=int, default=None)
    args = parser.parse_args()
    if args.worker_size is not None:
        if args.worker_size <= 0 or args.worker_size % 5: parser.error('size must be positive and divisible by 5')
        worker(args.worker_size)
    else:
        for size in (10_000, 100_000, 1_000_000):
            print('START maps', size, flush=True)
            result = subprocess.run([sys.executable, __file__, '--worker-size', str(size)], cwd=ROOT)
            if result.returncode:
                print('STOP size', size, 'exit', result.returncode, flush=True)
                raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
