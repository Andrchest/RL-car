"""Reproducible disjoint map pools prepared outside JIT."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import numpy as np
import jax
import jax.numpy as jnp
from env.maps.generator import generate_map
from env.maps.serialization import dumps
from env.robotaxi import RobotaxiEnv


@dataclass(frozen=True)
class MapPool:
    states: object
    levels: np.ndarray
    seeds: np.ndarray
    manifest: dict

    def probabilities(self, level_weights):
        """Distribute each level's weight uniformly among that level's maps."""
        weight = np.asarray(level_weights, dtype=np.float64)
        if weight.ndim != 1 or len(weight) not in (3, 5) or not np.all(np.isfinite(weight)) or np.any(weight < 0):
            raise ValueError('level weights must contain three or five finite nonnegative values')
        if np.any(self.levels < 0) or np.any(self.levels >= len(weight)):
            raise ValueError('level weights do not cover the map pool')
        counts = np.bincount(self.levels, minlength=len(weight))
        if np.any((counts == 0) & (weight > 0)) or weight.sum() <= 0:
            raise ValueError('positive level weights require maps in that level')
        per_map = weight[self.levels] / counts[self.levels]
        return jnp.asarray(per_map / per_map.sum(), dtype=jnp.float32)


def build_pool(levels, seeds, params, *, split):
    levels, seeds = tuple(levels), tuple(seeds)
    if not levels or len(set(levels)) != len(levels) or any(x not in (0, 1, 2, 3, 4) for x in levels):
        raise ValueError('levels must be unique values in 0..4')
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('seeds must be nonempty and unique')
    states, records = [], []
    for level in levels:
        for seed in seeds:
            spec = generate_map(seed=int(seed), difficulty=int(level))
            states.append(RobotaxiEnv.init_params(None, spec, params=params)[1])
            records.append({'level': int(level), 'seed': int(seed),
                            'sha256': hashlib.sha256(dumps(spec).encode()).hexdigest()})
    manifest = {'format_version': 1, 'split': split, 'maps': records}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest['sha256'] = digest
    return MapPool(jax.tree_util.tree_map(lambda *values: jnp.stack(values), *states),
                   np.array([r['level'] for r in records], dtype=np.int32),
                   np.array([r['seed'] for r in records], dtype=np.int64), manifest)


def validate_splits(train, validation, test):
    sets = [set(int(x) for x in part) for part in (train, validation, test)]
    if any(not s for s in sets) or any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('train, validation and test seeds must be nonempty and disjoint')
