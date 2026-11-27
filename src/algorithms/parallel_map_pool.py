"""Memory-bounded construction of pre-generated map pools.

Opt-in alternative; does not alter the existing trainer or active experiments.
"""
from __future__ import annotations

import hashlib
import json
from itertools import product
import jax
import numpy as np

from .map_pool import MapPool
from .parallel_map_generation import generate_maps
from env.maps.serialization import dumps
from env.robotaxi import RobotaxiEnv


def build_pool_parallel(levels, seeds, params, *, split, workers=1, chunk_size=8, progress=None,
                        reverse_level0=False):
    """Build a compatible MapPool without retaining one state pytree per map.

    Specs are generated in bounded spawned worker batches. State leaves are
    stored directly into preallocated host arrays, then copied to the default
    JAX device once. Manifest metadata remains O(number of maps).
    """
    levels, seeds = tuple(levels), tuple(seeds)
    if not levels or len(set(levels)) != len(levels) or any(x not in (0, 1, 2, 3, 4) for x in levels):
        raise ValueError('levels must be unique values in 0..4')
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('seeds must be nonempty and unique')
    count = len(levels) * len(seeds)
    arrays, tree, records = None, None, []
    requests = lambda: ((int(level), int(seed)) for level, seed in product(levels, seeds))
    for index, ((level, seed), spec) in enumerate(zip(requests(), generate_maps(requests(), workers=workers, chunk_size=chunk_size), strict=True)):
        if reverse_level0:
            from .reverse_maps import reverse_level_zero
            spec = reverse_level_zero(spec, level, seed)
        # Building each state on GPU causes thousands of unnecessary device
        # allocations; only the final stacked arrays should reach the GPU.
        with jax.default_device(jax.devices('cpu')[0]):
            state = RobotaxiEnv.init_params(None, spec, params=params)[1]
        leaves, current_tree = jax.tree_util.tree_flatten(jax.device_get(state))
        if arrays is None:
            tree = current_tree
            arrays = [np.empty((count, *np.shape(value)), dtype=np.asarray(value).dtype) for value in leaves]
        if tree != current_tree:
            raise ValueError('inconsistent initial state structure')
        for target, value in zip(arrays, leaves, strict=True):
            target[index] = value
        records.append({'level': level, 'seed': seed, 'sha256': hashlib.sha256(dumps(spec).encode()).hexdigest()})
        if progress is not None:
            progress(index + 1, count)
    manifest = {'format_version': 1, 'split': split, 'maps': records}
    manifest['sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    states = jax.tree_util.tree_unflatten(tree, [jax.device_put(array) for array in arrays])
    return MapPool(states, np.array([r['level'] for r in records], dtype=np.int32),
                   np.array([r['seed'] for r in records], dtype=np.int64), manifest)
