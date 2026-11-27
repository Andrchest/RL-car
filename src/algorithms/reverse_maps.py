"""Optional deterministic reverse-facing variants of level-zero maps."""
from dataclasses import replace
import math


def reverse_level_zero(spec, level, seed):
    """Rotate the initial vehicle by 180° for odd L0 seeds, preserving geometry."""
    if level != 0 or int(seed) % 2 == 0:
        return spec
    heading = (spec.start.heading + 2 * math.pi) % (2 * math.pi) - math.pi
    start = replace(spec.start, heading=heading)
    return replace(spec, start=start, meta={**spec.meta, 'reverse_start': True})
