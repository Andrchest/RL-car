"""CPU-only, bounded prefetch of disjoint fresh validation map sets."""
from __future__ import annotations

import multiprocessing as mp
import os
import queue

from .cpu_spawn import cpu_child_environment
from .streaming_maps import TRAIN_STREAM_SEED_MIN

# Reserved outside initial training, fixed validation (100000+) and the
# established held-out test range (400000+); do not treat these as final tests.
FRESH_VALIDATION_SEED_MIN = 500_000
FRESH_VALIDATION_SEED_MAX = TRAIN_STREAM_SEED_MIN  # exclusive


def validation_seeds(index, count, *, start_seed=FRESH_VALIDATION_SEED_MIN):
    if index < 0 or count <= 0 or start_seed < FRESH_VALIDATION_SEED_MIN:
        raise ValueError('invalid index, count or fresh validation start seed')
    start = start_seed + index * count
    if start + count > FRESH_VALIDATION_SEED_MAX:
        raise ValueError('fresh validation seed range exhausted')
    return range(start, start + count)


def _validation_producer(output, stop, count, max_episode_steps, start_seed):
    try:
        if hasattr(os, 'nice'):
            os.nice(10)
        import jax
        import numpy as np
        from .parallel_map_pool import build_pool_parallel
        from env.robotaxi import RobotaxiParams
        params = RobotaxiParams(max_episode_steps=max_episode_steps,
                                max_episode_time=max_episode_steps / 60.)
        index = 0
        while not stop.is_set():
            seeds = validation_seeds(index, count, start_seed=start_seed)
            with jax.default_device(jax.devices('cpu')[0]):
                pool = build_pool_parallel(range(5), seeds, params, split=f'fresh-validation-{index}',
                                           workers=1, reverse_level0=True)
                states = jax.tree_util.tree_map(lambda x: np.asarray(jax.device_get(x)), pool.states)
            payload = ('pool', index, states, pool.levels, pool.seeds, pool.manifest)
            while not stop.is_set():
                try:
                    output.put(payload, timeout=.25)
                    break
                except queue.Full:
                    pass
            index += 1
    except BaseException as exc:
        while not stop.is_set():
            try:
                output.put(('error', repr(exc)), timeout=.25)
                break
            except queue.Full:
                pass


def validation_records(pool, results, *, physics_steps):
    """Build one auditable record per manifest map, preserving pool order."""
    import numpy as np
    keys = ('goal_reached', 'sim_time', 'collisions', 'mean_speed', 'episode_return', 'completed')
    arrays = {key: np.asarray(results[key]) for key in keys}
    count = len(pool.levels)
    if count == 0 or len(pool.seeds) != count or len(pool.manifest['maps']) != count:
        raise ValueError('invalid validation pool')
    if any(value.shape != (count,) for value in arrays.values()):
        raise ValueError('validation results do not match pool size')
    if not all(np.all(np.isfinite(arrays[key])) for key in ('sim_time', 'collisions', 'mean_speed', 'episode_return')):
        raise ValueError('validation results contain nonfinite values')
    records = []
    for i, info in enumerate(pool.manifest['maps']):
        level, seed = int(pool.levels[i]), int(pool.seeds[i])
        if level != int(info['level']) or seed != int(info['seed']):
            raise ValueError('validation pool manifest order mismatch')
        goal = bool(arrays['goal_reached'][i])
        collisions = int(arrays['collisions'][i])
        records.append({'physics_steps': int(physics_steps), 'level': level, 'seed': seed,
                        'map_sha256': info['sha256'], 'goal_reached': goal,
                        'clean_goal': goal and collisions == 0, 'contact_steps': collisions,
                        'sim_time_seconds': float(arrays['sim_time'][i]),
                        'mean_speed_mps': float(arrays['mean_speed'][i]),
                        'episode_return': float(arrays['episode_return'][i]),
                        'completed': bool(arrays['completed'][i])})
    return records


class FreshValidationGenerator:
    """One CPU producer, one queued set, with blocking consumption and fail-fast errors."""
    def __init__(self, *, count, max_episode_steps, start_seed=FRESH_VALIDATION_SEED_MIN):
        validation_seeds(0, count, start_seed=start_seed)
        if max_episode_steps <= 0:
            raise ValueError('max_episode_steps must be positive')
        ctx = mp.get_context('spawn')
        self.output = ctx.Queue(maxsize=1)
        self.stop = ctx.Event()
        self.process = ctx.Process(target=_validation_producer,
                                   args=(self.output, self.stop, count, max_episode_steps, start_seed), daemon=True)
        self._started = False
        self._next_index = 0

    def __enter__(self):
        if self._started:
            raise RuntimeError('validation generator already started')
        with cpu_child_environment():
            self.process.start()
        self._started = True
        return self

    def get(self):
        if not self._started:
            raise RuntimeError('validation generator not started')
        from .map_pool import MapPool
        while True:
            try:
                item = self.output.get(timeout=.25)
            except queue.Empty:
                if not self.process.is_alive():
                    raise RuntimeError(f'validation generator stopped unexpectedly (exit {self.process.exitcode})')
                continue
            if item[0] == 'error':
                raise RuntimeError(f'validation generator failed: {item[1]}')
            _, index, states, levels, seeds, manifest = item
            if index != self._next_index:
                raise RuntimeError(f'unexpected validation set index {index}')
            self._next_index += 1
            return MapPool(states, levels, seeds, manifest)

    def close(self):
        if not self._started:
            return
        self.stop.set()
        self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=5)
        self.output.close()
        self._started = False

    def __exit__(self, *_):
        self.close()
