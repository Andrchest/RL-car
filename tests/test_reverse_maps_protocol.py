import math
import numpy as np
from algorithms.reverse_maps import reverse_level_zero
from env.maps.generator import generate_map


def forward_projection(spec):
    dx = spec.goal.x - spec.start.x
    dy = spec.goal.y - spec.start.y
    return dx * math.cos(spec.start.heading) + dy * math.sin(spec.start.heading)


def test_reverse_variants_are_deterministic_and_only_odd_l0():
    for seed in range(4):
        original = generate_map(seed=seed, difficulty=0)
        spec = reverse_level_zero(original, 0, seed)
        assert spec == reverse_level_zero(original, 0, seed)
        assert (forward_projection(spec) < 0) == bool(seed % 2)
        assert spec.goal == original.goal and spec.arena == original.arena
        assert reverse_level_zero(original, 1, seed) == original
