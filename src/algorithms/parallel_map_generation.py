"""Bounded parallel map creation, independent of JAX/GPU initialization.

Generation uses the existing deterministic generator and returns maps in input
order. The caller controls seed ranges and must keep train/evaluation disjoint.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from .cpu_spawn import cpu_child_environment


def _generate_chunk(requests):
    from env.maps.generator import generate_map
    return [generate_map(seed=int(seed), difficulty=int(level)) for level, seed in requests]


def generate_maps(requests, *, workers=1, chunk_size=8, max_inflight=None):
    """Yield generated maps in input order, with bounded in-flight chunks.

    Only lightweight map specs cross process boundaries; the worker function
    does not touch JAX. Spawn avoids unsafe fork of a JAX process (the caller's
    imported main module must likewise avoid initializing CUDA in children).
    """
    if workers < 1 or chunk_size < 1:
        raise ValueError('workers and chunk_size must be positive')
    if max_inflight is None:
        max_inflight = workers * 2
    if max_inflight < 1:
        raise ValueError('max_inflight must be positive')
    source = iter(requests)
    def chunks():
        while True:
            batch = []
            for _ in range(chunk_size):
                try:
                    batch.append(next(source))
                except StopIteration:
                    break
            if not batch:
                return
            yield batch
    batches = chunks()
    if workers == 1:
        for batch in batches:
            yield from _generate_chunk(batch)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        pending, ready = {}, {}
        submitted = consumed = 0
        exhausted = False
        while not exhausted or pending or ready:
            # Bound submitted-but-not-yielded chunks, including completed ones.
            while not exhausted and submitted - consumed < max_inflight:
                try:
                    batch = next(batches)
                except StopIteration:
                    exhausted = True
                    break
                # Spawn imports the caller's main module; constrain JAX before
                # each submit, which can start new workers lazily.
                with cpu_child_environment():
                    future = pool.submit(_generate_chunk, batch)
                pending[future] = submitted
                submitted += 1
            if consumed in ready:
                yield from ready.pop(consumed)
                consumed += 1
                continue
            if pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    ready[pending.pop(future)] = future.result()
