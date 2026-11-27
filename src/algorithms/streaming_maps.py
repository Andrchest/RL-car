"""Bounded CPU map production and rollout-boundary pool replacement."""
from __future__ import annotations
import multiprocessing as mp
import os
import queue
import numpy as np
from .cpu_spawn import cpu_child_environment

# Training uses seeds >= 1,000,000. Validation and final test must use seeds
# below this boundary. The worker's counter is global, so seeds never repeat.
TRAIN_STREAM_SEED_MIN = 1_000_000


class RollingMapStore:
    """Keep the original pool until a separate replacement pool is full."""
    def __init__(self, initial, *, capacity=1024, seed=0):
        if len(initial) != 5 or capacity <= 0 or any(not x or len(x) > capacity for x in initial):
            raise ValueError('five nonempty initial pools no larger than capacity required')
        self._active = [list(x) for x in initial]
        self._fresh = [[] for _ in range(5)]
        self._ready = [False] * 5
        self._versions = [0] * 5
        self.rng = np.random.default_rng(seed)
        self.capacity = capacity
        self.generated = [0] * 5

    def add(self, level, seed, state):
        if not 0 <= level < 5 or int(seed) < TRAIN_STREAM_SEED_MIN:
            raise ValueError('invalid training map level or seed')
        if not self._ready[level]:
            self._fresh[level].append(state)
            if len(self._fresh[level]) == self.capacity:
                self._active[level] = self._fresh[level]
                self._ready[level] = True
                self._versions[level] += 1
        else:
            self._active[level][int(self.rng.integers(self.capacity))] = state
            self._versions[level] += 1
        self.generated[level] += 1

    def active(self, level):
        return tuple(self._active[level])

    def version(self, level):
        return self._versions[level]

    def fill(self, level):
        return self.capacity if self._ready[level] else len(self._fresh[level])


def _producer(output, stop, start_seed, delay):
    if hasattr(os, 'nice'):
        os.nice(10)
    from env.maps.generator import generate_map
    sequence = 0
    try:
        while not stop.is_set():
            level, seed = sequence % 5, start_seed + sequence
            if seed > 2_147_483_647:
                raise RuntimeError('training seed exceeds signed 32-bit map identity range')
            try:
                spec = generate_map(seed=seed, difficulty=level)
                item = ('map', level, seed, spec)
            except Exception as exc:
                item = ('error', level, seed, repr(exc))
            while not stop.is_set():
                try:
                    output.put(item, timeout=.25)
                    break
                except queue.Full:
                    pass
            if item[0] == 'error':
                return
            sequence += 1
            if stop.wait(delay):
                return
    except BaseException:
        raise


class BackgroundMapGenerator:
    """One spawned producer; the bounded queue provides backpressure."""
    def __init__(self, *, start_seed=TRAIN_STREAM_SEED_MIN, queue_size=32, delay=.01):
        if start_seed < TRAIN_STREAM_SEED_MIN or queue_size < 1 or delay < 0:
            raise ValueError('invalid background generation settings')
        ctx = mp.get_context('spawn')
        self.output = ctx.Queue(maxsize=queue_size)
        self.stop = ctx.Event()
        self.process = ctx.Process(target=_producer, args=(self.output, self.stop, start_seed, delay), daemon=True)
        self._started = False

    def start(self):
        if self._started: raise RuntimeError('generator already started')
        with cpu_child_environment():
            self.process.start()
        self._started = True
        return self

    def get(self, timeout=0):
        try:
            kind, level, seed, payload = self.output.get(timeout=timeout)
        except queue.Empty:
            if self._started and not self.process.is_alive():
                raise RuntimeError(f'map generator stopped unexpectedly (exit {self.process.exitcode})')
            return None
        if kind == 'error':
            raise RuntimeError(f'map generation failed for level={level} seed={seed}: {payload}')
        return level, seed, payload

    def close(self):
        if not self._started: return
        self.stop.set()
        self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=5)
        self.output.close()
        self._started = False

    def __enter__(self): return self.start()
    def __exit__(self, *_): self.close()
