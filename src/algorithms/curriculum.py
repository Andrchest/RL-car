"""Fixed-budget, deterministic curriculum for comparable PPO experiments."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Phase:
    name: str
    physics_steps: int
    level_weights: tuple[float, ...]


@dataclass(frozen=True)
class AdaptiveState:
    level: int = 0
    passing_streak: int = 0
    goal_streak: int = 0
    finished: bool = False


def update_adaptive(state: AdaptiveState, success_rates) -> AdaptiveState:
    """Advance on two >=80% checks; finish on two all-level >=95% checks."""
    scores = tuple(float(x) for x in success_rates)
    if len(scores) != 5 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in scores):
        raise ValueError('five finite success rates in [0, 1] required')
    if not 0 <= state.level <= 4:
        raise ValueError('invalid adaptive level')
    if state.finished:
        return state
    goal = state.goal_streak + 1 if all(x >= .95 for x in scores) else 0
    streak = state.passing_streak + 1 if scores[state.level] >= .8 else 0
    level = state.level
    if level < 4 and streak >= 2:
        level += 1
        streak = 0
    return AdaptiveState(level, streak, goal, level == 4 and goal >= 2)


class TrainingSuccessController:
    """Pick levels from recent completed training outcomes, never validation.

    Exponential decay weights each finished episode equally. Unseen levels start
    at 50% success and every level retains a fixed minimum sampling probability.
    """
    def __init__(self, seed=0, minimum_probability=.05, decay=.99):
        if not 0 < minimum_probability < .2 or not 0 < decay < 1:
            raise ValueError('invalid probability floor or decay')
        self.minimum_probability = float(minimum_probability)
        self.decay = float(decay)
        self.success = np.full(5, .5, dtype=np.float64)
        self.episodes = np.zeros(5, dtype=np.int64)
        self.rng = np.random.default_rng(seed)

    def record(self, level, outcomes):
        if not isinstance(level, (int, np.integer)) or not 0 <= level < 5:
            raise ValueError('level must be 0..4')
        values = np.asarray(outcomes)
        if values.ndim != 1 or not np.all((values == 0) | (values == 1)):
            raise ValueError('outcomes must be one-dimensional booleans')
        for value in values:
            self.success[level] = self.decay * self.success[level] + (1 - self.decay) * float(value)
        self.episodes[level] += len(values)

    def probabilities(self):
        difficulty = 1.05 - self.success
        return self.minimum_probability + (1 - 5 * self.minimum_probability) * difficulty / difficulty.sum()

    def choose(self):
        return int(self.rng.choice(5, p=self.probabilities()))


class ProgressiveGroupController:
    """Unlock levels using mean outcomes of complete, asynchronously collected groups."""
    def __init__(self, num_envs, seed=0, minimum_probability=.05, threshold=.85, decay=.5):
        if num_envs <= 0 or not 0 < minimum_probability < .2 or not 0 <= threshold <= 1 or not 0 < decay < 1:
            raise ValueError('invalid progressive curriculum settings')
        self.num_envs = int(num_envs)
        self.minimum_probability = float(minimum_probability)
        self.threshold = float(threshold)
        self.decay = float(decay)
        self.success = np.full(5, .5, dtype=np.float64)
        self.episodes = np.zeros(5, dtype=np.int64)
        self.highest_unlocked = 0
        self.seen = np.zeros((5, self.num_envs), dtype=bool)
        self.group_episodes = np.zeros(5, dtype=np.int64)
        self.group_successes = np.zeros(5, dtype=np.int64)
        self.completed_groups = np.zeros(5, dtype=np.int64)
        self.last_group_size = np.zeros(5, dtype=np.int64)
        self.last_group_mean = np.full(5, np.nan)
        self.rng = np.random.default_rng(seed)

    def record_rollout(self, level, done, goals):
        if not isinstance(level, (int, np.integer)) or not 0 <= level <= self.highest_unlocked:
            raise ValueError('level is not unlocked')
        done, goals = np.asarray(done), np.asarray(goals)
        if done.ndim != 2 or done.shape != goals.shape or done.shape[1] != self.num_envs:
            raise ValueError('expected time-major arrays with one column per environment')
        if not np.all((done == 0) | (done == 1)) or not np.all((goals == 0) | (goals == 1)):
            raise ValueError('done and goals must be booleans')
        for finished, success in zip(done.astype(bool), goals.astype(bool)):
            count = int(finished.sum())
            if not count:
                continue
            self.seen[level] |= finished
            self.group_episodes[level] += count
            self.group_successes[level] += int(success[finished].sum())
            self.episodes[level] += count
            if self.seen[level].all():
                mean = self.group_successes[level] / self.group_episodes[level]
                self.success[level] = self.decay * self.success[level] + (1 - self.decay) * mean
                self.last_group_size[level] = self.group_episodes[level]
                self.last_group_mean[level] = mean
                self.completed_groups[level] += 1
                self.seen[level].fill(False)
                self.group_episodes[level] = self.group_successes[level] = 0
                if level == self.highest_unlocked and level < 4 and self.success[level] >= self.threshold:
                    self.highest_unlocked += 1

    def probabilities(self):
        result = np.zeros(5, dtype=np.float64)
        result[:self.highest_unlocked] = self.minimum_probability
        result[self.highest_unlocked] = 1 - self.highest_unlocked * self.minimum_probability
        return result

    def choose(self):
        return int(self.rng.choice(5, p=self.probabilities()))


class Curriculum:
    def __init__(self, phases):
        self.phases = tuple(phases)
        if not self.phases:
            raise ValueError('at least one phase is required')
        width = len(self.phases[0].level_weights)
        if width not in (3, 5):
            raise ValueError('curriculum requires three or five level weights')
        for phase in self.phases:
            if phase.physics_steps <= 0 or len(phase.level_weights) != width:
                raise ValueError('phase requires a positive budget and matching level weights')
            if any(not math.isfinite(x) or x < 0 for x in phase.level_weights) or sum(phase.level_weights) <= 0:
                raise ValueError('phase weights must be finite, nonnegative and nonzero')
        self.total_steps = sum(p.physics_steps for p in self.phases)

    def phase_at(self, global_physics_steps):
        if global_physics_steps < 0:
            raise ValueError('global steps must be nonnegative')
        consumed = 0
        for index, phase in enumerate(self.phases):
            consumed += phase.physics_steps
            if global_physics_steps < consumed:
                return index, phase
        return None
