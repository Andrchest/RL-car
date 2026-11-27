from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
from algorithms.normalization import RunningStats
from algorithms.recurrent_ppo import RecurrentActorCritic
from algorithms.recurrent_evaluation import evaluate_recurrent, evaluate_recurrent_batched
from env.robotaxi import RobotaxiParams
from helpers import make_env, make_map


def test_recurrent_evaluation_jit_handles_timeout_and_speed():
    params = replace(RobotaxiParams(), max_episode_steps=1)
    _, state = make_env(make_map(), params)
    states = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), state)
    model = RecurrentActorCritic(jax.random.PRNGKey(0), hidden_size=8)
    result = jax.jit(lambda batch: evaluate_recurrent(model, RunningStats.create(), batch, params))(states)
    assert np.all(result['completed'])
    assert not np.any(result['goal_reached'])
    assert np.all(np.isfinite(result['mean_speed']))


def test_batched_recurrent_validation_matches_timeout_semantics():
    params = replace(RobotaxiParams(), max_episode_steps=2, max_episode_time=2 / 60)
    _, state = make_env(make_map(), params)
    states = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), state)
    model = RecurrentActorCritic(jax.random.PRNGKey(0), hidden_size=8)
    stats = RunningStats.create()
    original = evaluate_recurrent(model, stats, states, params, action_repeat=3)
    batched = jax.jit(lambda batch: evaluate_recurrent_batched(model, stats, batch, params, 3))(states)
    for key in ('completed', 'goal_reached', 'collisions'):
        np.testing.assert_array_equal(original[key], batched[key])
    for key in ('sim_time', 'episode_return', 'mean_speed'):
        np.testing.assert_allclose(original[key], batched[key], atol=1e-5, rtol=1e-5)
    assert np.all(batched['completed'])
    np.testing.assert_allclose(batched['sim_time'], 2 / 60, atol=1e-6)


def test_batched_evaluation_freezes_finished_lanes_and_counts_contacts(monkeypatch):
    from typing import NamedTuple
    import algorithms.recurrent_evaluation as module

    class Vehicle(NamedTuple):
        speed: object

    class State(NamedTuple):
        vehicle: Vehicle
        steps: object
        target: object
        goal_reached: object
        sim_time: object
        collision_count: object
        episode_return: object

    class Observation:
        def as_vector(self):
            return jnp.zeros(43, dtype=jnp.float32)

    class FakeEnv:
        @staticmethod
        def get_observation(state, params):
            return Observation(), None

    class FakeModel:
        def initial_state(self, batch_shape=()):
            return jnp.zeros((*batch_shape, 1), dtype=jnp.float32)

        def __call__(self, obs, memory):
            return jnp.zeros(2), jnp.float32(0), memory + 1

    def step(state, action, params):
        steps = state.steps + 1
        goal = steps >= state.target
        next_state = state._replace(steps=steps, goal_reached=goal,
                                    sim_time=steps.astype(jnp.float32),
                                    collision_count=state.collision_count + (state.target == 3),
                                    episode_return=steps.astype(jnp.float32))
        return jnp.zeros(43), next_state, jnp.float32(0), goal, False

    monkeypatch.setattr(module, 'RobotaxiEnv', FakeEnv)
    monkeypatch.setattr(module, 'robotaxi_step', step)
    state = State(Vehicle(jnp.array([1., 2.])), jnp.array([0, 0]), jnp.array([1, 3]),
                  jnp.array([False, False]), jnp.zeros(2), jnp.zeros(2, dtype=jnp.int32), jnp.zeros(2))
    params = replace(RobotaxiParams(), max_episode_steps=4)
    result = jax.jit(lambda s: module.evaluate_recurrent_batched(FakeModel(), RunningStats.create(), s, params, 1))(state)
    np.testing.assert_array_equal(result['goal_reached'], [True, True])
    np.testing.assert_array_equal(result['completed'], [True, True])
    np.testing.assert_array_equal(result['sim_time'], [1., 3.])
    np.testing.assert_array_equal(result['collisions'], [0, 3])
    np.testing.assert_array_equal(result['mean_speed'], [1., 2.])
    np.testing.assert_array_equal(result['episode_return'], [1., 3.])
