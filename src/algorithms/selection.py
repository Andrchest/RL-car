"""Checkpoint selection from held-out, equally weighted level evaluations."""
from __future__ import annotations
import math
import numpy as np


def summarize_levels(results):
    """Return equal-level success and per-level summaries for L0/L1/L2.

    Mean successful time is the secondary criterion; failure has no fabricated
    travel time. Each level must have the same positive number of episodes.
    """
    levels = sorted(results)
    if levels not in ([0, 1, 2], [0, 1, 2, 3, 4]):
        raise ValueError('evaluation must contain L0–L2 or L0–L4')
    lengths = [len(results[i]) for i in levels]
    if not lengths[0] or len(set(lengths)) != 1:
        raise ValueError('evaluation requires equal nonempty episode counts per level')
    summary = {}
    times = []
    for level in levels:
        rows = results[level]
        success = [bool(row['goal_reached']) for row in rows]
        successful_times = [float(row['time_to_goal']) for row, ok in zip(rows, success) if ok]
        if any(not math.isfinite(x) for x in successful_times):
            raise ValueError('successful episodes require finite time-to-goal')
        times.extend(successful_times)
        summary[level] = {'episodes': len(rows), 'success_rate': float(np.mean(success)),
                          'return_mean': float(np.mean([r['episode_return'] for r in rows])),
                          'collisions_mean': float(np.mean([r['collisions'] for r in rows])),
                          'timeout_rate': 1. - float(np.mean(success)),
                          'time_to_goal_mean': float(np.mean(successful_times)) if successful_times else None}
    overall = float(np.mean([summary[i]['success_rate'] for i in levels]))
    return summary, (overall, -float(np.mean(times)) if times else -math.inf)


def is_better(candidate, incumbent):
    """Higher equally weighted success, then lower mean successful travel time."""
    return incumbent is None or candidate > incumbent
