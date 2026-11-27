"""Reward functions and episode bookkeeping.

Two reward modes are selectable through configuration (``RewardParams.mode``),
never by editing code:

**Stage 1 — "learning to drive"** (dense shaping)::

    reward = 100 * goal_reached + 2.0 * (previous_distance - current_distance) - 2.0 * dt

**Stage 2 — "Crazy Taxi"** (time only)::

    reward = 100 * goal_reached - 2.0 * dt

Both modes deliberately contain **no collision penalty**: a collision is a
physical event that costs time, and time is what the reward measures.  There is
also no reward for speed, steering, distance travelled or drifting.

Bookkeeping rules enforced here:

* the completion bonus is paid exactly once (``already_done`` latches it),
* nothing is paid after the episode has ended,
* progress uses the actual distances at the start and end of the external step;
  goal detection separately checks all physical substeps,
* a timeout is a truncation (no bonus), reported separately by the environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import jax.numpy as jnp

STAGE_1_DRIVE = 0
STAGE_2_CRAZY_TAXI = 1
REWARD_MODES: Dict[str, int] = {"stage1": STAGE_1_DRIVE, "stage2": STAGE_2_CRAZY_TAXI}
REWARD_MODE_NAMES: Dict[int, str] = {v: k for k, v in REWARD_MODES.items()}


@dataclass(frozen=True)
class RewardParams:
    """Reward configuration (all coefficients are tunable)."""

    mode: int = STAGE_1_DRIVE
    goal_bonus: float = 100.0
    progress_gain: float = 2.0
    time_penalty: float = 2.0
    contact_penalty: float = 0.0
    episode_contact_penalty: float = 0.0

    @property
    def name(self) -> str:
        return REWARD_MODE_NAMES.get(self.mode, f"unknown({self.mode})")

    def with_mode(self, mode: str | int) -> "RewardParams":
        """Return a copy with another mode, given a name or an integer."""
        if isinstance(mode, str):
            if mode not in REWARD_MODES:
                raise ValueError(f"unknown reward mode {mode!r}; "
                                 f"expected one of {sorted(REWARD_MODES)}")
            value = REWARD_MODES[mode]
        else:
            value = int(mode)
        if value not in REWARD_MODE_NAMES:
            raise ValueError(f"unknown reward mode {mode!r}")
        return RewardParams(mode=value, goal_bonus=self.goal_bonus,
                            progress_gain=self.progress_gain,
                            time_penalty=self.time_penalty,
                            contact_penalty=self.contact_penalty,
                            episode_contact_penalty=self.episode_contact_penalty)


def compute(previous_distance: jnp.ndarray, current_distance: jnp.ndarray,
            goal_reached: jnp.ndarray, already_done: jnp.ndarray,
            params: RewardParams, dt: float = 1.0 / 60.0,
            contact: jnp.ndarray = False, episode_contact: jnp.ndarray = False,
            episode_ended: jnp.ndarray = False
            ) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Reward of one step plus its decomposition."""
    finished = jnp.asarray(already_done, dtype=jnp.bool_)
    reached = jnp.asarray(goal_reached, dtype=jnp.bool_) & ~finished

    bonus = params.goal_bonus * reached.astype(jnp.float32)
    time_term = jnp.asarray(-params.time_penalty * dt, dtype=jnp.float32)

    if params.mode == STAGE_1_DRIVE:
        progress = params.progress_gain * (previous_distance - current_distance)
    elif params.mode == STAGE_2_CRAZY_TAXI:
        progress = jnp.asarray(0.0, dtype=jnp.float32)
    else:
        raise ValueError(f"unknown reward mode {params.mode}")

    contact_term = -params.contact_penalty * jnp.asarray(contact, dtype=jnp.float32)
    episode_contact_term = -params.episode_contact_penalty * (
        jnp.asarray(episode_contact, dtype=jnp.bool_) &
        jnp.asarray(episode_ended, dtype=jnp.bool_)).astype(jnp.float32)
    reward = bonus + progress + time_term + contact_term + episode_contact_term
    reward = jnp.where(finished, 0.0, reward)
    terms = {
        "goal_bonus": jnp.where(finished, 0.0, bonus),
        "progress": jnp.where(finished, 0.0, progress),
        "time": jnp.where(finished, 0.0, time_term),
        "contact": jnp.where(finished, 0.0, contact_term),
        "episode_contact": jnp.where(finished, 0.0, episode_contact_term),
    }
    return reward.astype(jnp.float32), terms
