"""Pure accounting for streaming PPO; validation and curriculum are separate."""
from __future__ import annotations
import numpy as np


def record_training_outcomes(controller, level, data):
    done = np.asarray(data['done'], dtype=bool)
    goals = np.asarray(data['episode_goal'], dtype=bool)
    seeds = np.asarray(data['episode_map_index'])
    if done.shape != goals.shape or done.shape != seeds.shape:
        raise ValueError('episode accounting arrays have different shapes')
    outcomes = goals[done]
    completed_seeds = seeds[done]
    if hasattr(controller, 'record_rollout'):
        controller.record_rollout(level, done, goals)
    else:
        controller.record(level, outcomes)
    return {'episodes': int(outcomes.size),
            'success_rate': float(outcomes.mean()) if outcomes.size else None,
            'unique_maps': int(np.unique(completed_seeds).size),
            'completed_seeds': completed_seeds.tolist()}


def summarize_validation(results):
    """Aggregate episode metrics; contact counts are contact-positive steps."""
    goals = np.asarray(results['goal_reached'], dtype=bool)
    durations = np.asarray(results['sim_time'], dtype=float)
    contacts = np.asarray(results['collisions'], dtype=float)
    speeds = np.asarray(results['mean_speed'], dtype=float)
    if goals.ndim != 1 or goals.size == 0 or durations.shape != goals.shape or contacts.shape != goals.shape or speeds.shape != goals.shape:
        raise ValueError('validation arrays must be nonempty and have equal one-dimensional shapes')
    if not np.all(np.isfinite(durations)) or not np.all(np.isfinite(contacts)) or not np.all(np.isfinite(speeds)):
        raise ValueError('validation metrics must be finite')
    metrics = {'success_rate': float(goals.mean()),
               'clean_goal_rate': float((goals & (contacts == 0)).mean()),
               'episode_duration_seconds_mean': float(durations.mean()),
               'speed_mps_mean': float(speeds.mean()),
               'contact_steps_mean': float(contacts.mean()),
               'contact_episode_fraction': float((contacts > 0).mean())}
    if goals.any():
        metrics['time_to_goal_seconds_mean'] = float(durations[goals].mean())
    return metrics


def load_stream_policy(path):
    """Load a streaming inference checkpoint, never as resumable training state."""
    import jax
    from .checkpoint import load_checkpoint, read_checkpoint_config
    from .inference import InferencePolicy
    from .normalization import RunningStats
    from .ppo import ActorCritic
    config = read_checkpoint_config(path)
    if config.get('format') != 'stream-policy-v1' or config.get('resumable') is not False:
        raise ValueError('unsupported streaming inference checkpoint')
    model = ActorCritic(jax.random.PRNGKey(config['seed']), hidden_width=config['model']['hidden_width'])
    (model, normalizer), _ = load_checkpoint(path, (model, RunningStats.create()), expected_config=config)
    return InferencePolicy(model.actor, normalizer), config


def next_goal_streak(streak, rates, threshold=.95):
    rates = np.asarray(rates, dtype=np.float64)
    if streak < 0 or rates.shape != (5,) or not np.all(np.isfinite(rates)) or np.any((rates < 0) | (rates > 1)):
        raise ValueError('five finite validation success rates in [0,1] required')
    return streak + 1 if np.all(rates >= threshold) else 0
