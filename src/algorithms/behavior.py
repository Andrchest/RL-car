"""Offline episode metrics from external-step diagnostics, without changing physics.

Contact time is an upper bound: the environment reports only whether any of
four internal substeps had contact, not the duration or object identity. An
impact estimate groups above-threshold step-maximum impulses until a configured
number of consecutive contact-free external steps. It is not a count of unique
objects or exact accidents; a new impact during continuous contact may be missed.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class BehaviorConfig:
    dt: float = 1 / 60
    impulse_threshold: float = 5.0  # N s; explicit diagnostic threshold, not a safety limit
    separation_seconds: float = .2
    stuck_speed: float = .2
    reverse_speed: float = -.1
    saturation_threshold: float = .95


def summarize_behavior(trace, config=BehaviorConfig()):
    keys = ('contact_count', 'contact_impulse', 'v_long', 'v_lat', 'speed',
            'x', 'y', 'throttle', 'steering', 'goal_distance')
    a = {k: np.asarray(trace[k], dtype=float).reshape(-1) for k in keys}
    n = len(a['contact_count'])
    if n == 0 or any(len(v) != n or not np.isfinite(v).all() for v in a.values()):
        raise ValueError('trace must have equal nonempty finite arrays')
    if config.dt <= 0 or config.impulse_threshold < 0 or config.separation_seconds < 0:
        raise ValueError('invalid behavior thresholds')
    if np.any(a['contact_count'] < 0) or np.any(a['contact_impulse'] < 0):
        raise ValueError('negative contact count or impulse')
    contact = a['contact_count'] > 0
    separation = max(1, math.ceil(config.separation_seconds / config.dt))
    peaks = []
    active = False
    gap = separation
    peak = 0.0
    for present, impulse in zip(contact, a['contact_impulse']):
        if present:
            gap = 0
            if impulse >= config.impulse_threshold and impulse > 0:
                active = True
                peak = max(peak, float(impulse))
        else:
            gap += 1
            if gap >= separation and active:
                peaks.append(peak)
                active = False
                peak = 0.0
    if active: peaks.append(peak)
    reverse = a['v_long'] < config.reverse_speed
    segment = np.hypot(np.diff(a['x']), np.diff(a['y']))
    return {
        'external_steps': n, 'contact_samples': int(np.sum(a['contact_count'])),
        'contact_step_count': int(contact.sum()),
        'contact_time_upper_seconds': float(contact.sum() * config.dt),
        'contact_step_fraction': float(contact.mean()),
        'impact_event_estimate': len(peaks), 'impact_event_peak_sum': float(sum(peaks)),
        'impact_event_peak_max': float(max(peaks)) if peaks else None,
        'impact_event_peak_p95': float(np.percentile(peaks, 95)) if peaks else None,
        'reverse_time_fraction': float(reverse.mean()),
        'reverse_distance_approx': float(np.sum(segment * reverse[1:])),
        'mean_speed': float(np.mean(a['speed'])), 'max_speed': float(np.max(a['speed'])),
        'mean_abs_lateral_velocity': float(np.mean(np.abs(a['v_lat']))),
        'max_abs_lateral_velocity': float(np.max(np.abs(a['v_lat']))),
        'action_saturation_fraction': float(np.mean(np.any(np.column_stack((np.abs(a['throttle']), np.abs(a['steering']))) >= config.saturation_threshold, axis=1))),
        'steering_abs_mean': float(np.mean(np.abs(a['steering']))),
        'throttle_abs_mean': float(np.mean(np.abs(a['throttle']))),
        'low_speed_time_seconds': float(np.sum(a['speed'] < config.stuck_speed) * config.dt),
        'distance_traveled_approx': float(np.sum(segment)),
        'moving_away_time_seconds': float(np.sum(np.diff(a['goal_distance']) > 1e-4) * config.dt),
    }


def summarize_behavior_levels(levels):
    """Aggregate equally sized per-level episodes; missing goal times remain None."""
    if not levels or any(not rows for rows in levels.values()) or len({len(rows) for rows in levels.values()}) != 1:
        raise ValueError('levels require equally sized nonempty episode sets')
    def aggregate(rows):
        times = [float(r['duration']) for r in rows if r['success']]
        peaks = [float(r['impact_event_peak_max']) for r in rows if r['impact_event_peak_max'] is not None]
        duration = sum(float(r['duration']) for r in rows)
        return {'episodes': len(rows), 'success_rate': float(np.mean([r['success'] for r in rows])),
                'timeout_rate': float(np.mean([not r['success'] for r in rows])),
                'return_mean': float(np.mean([r['episode_return'] for r in rows])),
                'time_to_goal_mean': float(np.mean(times)) if times else None,
                'time_to_goal_median': float(np.median(times)) if times else None,
                'contact_samples_mean': float(np.mean([r['contact_samples'] for r in rows])),
                'contact_time_upper_seconds_mean': float(np.mean([r['contact_time_upper_seconds'] for r in rows])),
                'contact_step_fraction': float(np.mean([r['contact_step_fraction'] for r in rows])),
                'impact_event_estimate_mean': float(np.mean([r['impact_event_estimate'] for r in rows])),
                'impact_event_estimate_per_minute': (60 * sum(r['impact_event_estimate'] for r in rows) / duration) if duration > 0 else None,
                'impact_event_peak_sum_mean': float(np.mean([r['impact_event_peak_sum'] for r in rows])),
                'impact_event_peak_max': max(peaks) if peaks else None,
                'reverse_time_fraction': float(np.mean([r['reverse_time_fraction'] for r in rows])),
                'reverse_distance_approx_mean': float(np.mean([r['reverse_distance_approx'] for r in rows])),
                'speed_mean': float(np.mean([r['mean_speed'] for r in rows])),
                'speed_max': float(max(r['max_speed'] for r in rows)),
                'lateral_velocity_abs_mean': float(np.mean([r['mean_abs_lateral_velocity'] for r in rows])),
                'lateral_velocity_abs_max': float(max(r['max_abs_lateral_velocity'] for r in rows)),
                'action_saturation_fraction': float(np.mean([r['action_saturation_fraction'] for r in rows])),
                'steering_abs_mean': float(np.mean([r['steering_abs_mean'] for r in rows])),
                'throttle_abs_mean': float(np.mean([r['throttle_abs_mean'] for r in rows])),
                'low_speed_time_seconds_mean': float(np.mean([r['low_speed_time_seconds'] for r in rows])),
                'distance_traveled_approx_mean': float(np.mean([r['distance_traveled_approx'] for r in rows])),
                'moving_away_time_seconds_mean': float(np.mean([r['moving_away_time_seconds'] for r in rows]))}
    result = {level: aggregate(rows) for level, rows in levels.items()}
    result['overall'] = aggregate([row for rows in levels.values() for row in rows])
    return result
