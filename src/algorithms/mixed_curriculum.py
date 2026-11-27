"""JAX-compatible per-episode curriculum for independently resetting slots."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class MixedCurriculumState(NamedTuple):
    ema: jax.Array
    episodes: jax.Array
    highest_unlocked: jax.Array
    probabilities: jax.Array
    completed_total: jax.Array
    recalculations: jax.Array


def initial_mixed_curriculum():
    return MixedCurriculumState(jnp.zeros(5, jnp.float32), jnp.zeros(5, jnp.int32),
                                jnp.int32(0), jnp.array([1., 0., 0., 0., 0.]),
                                jnp.int32(0), jnp.int32(0))


def softmax_level_probabilities(ema, newest, temperature=.03):
    """Five-percent floors with softmax of failure EMA over unlocked levels."""
    opened = jnp.arange(5) <= newest
    logits = jnp.where(opened, (1. - ema) / temperature, -jnp.inf)
    return jnp.where(opened, .05 + (1. - .05 * (newest + 1)) * jax.nn.softmax(logits), 0.)


def update_mixed_curriculum(state, done, levels, goals, softmax_sampling=False):
    """Consume one time step in stable lane order; refresh at each 512th completion.

    All simultaneous results are consumed before sampling any reset slots.
    ``levels`` identifies the episode just ended, not its replacement.
    """
    def one(state, event):
        finished, level, goal = event
        def consume(s):
            prev_count = s.episodes[level]
            value = jnp.asarray(goal, jnp.float32)
            score = jnp.where(prev_count == 0, value, .99 * s.ema[level] + .01 * value)
            s = s._replace(ema=s.ema.at[level].set(score),
                           episodes=s.episodes.at[level].add(1),
                           completed_total=s.completed_total + 1)
            def refresh(s):
                newest = s.highest_unlocked
                unlock = (newest < 4) & (s.episodes[newest] >= 100) & (s.ema[newest] >= .85)
                newest = newest + unlock.astype(jnp.int32)
                index = jnp.arange(5)
                old = index < newest
                weight = jnp.where(old, jnp.maximum(0., (.85 - s.ema) / .85), 0.)
                weight = jnp.where(index == newest, 1., weight)
                floor = old.astype(jnp.float32) * .05
                probabilities = (softmax_level_probabilities(s.ema, newest) if softmax_sampling else
                                 floor + (1. - .05 * newest) * weight / jnp.sum(weight))
                return s._replace(highest_unlocked=newest, probabilities=probabilities,
                                  recalculations=s.recalculations + 1)
            return jax.lax.cond(s.completed_total % 512 == 0, refresh, lambda x: x, s)
        return jax.lax.cond(finished, consume, lambda s: s, state), None
    return jax.lax.scan(one, state, (done, levels, goals))[0]
