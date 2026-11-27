import numpy as np
import pytest
from algorithms.curriculum import TrainingSuccessController
from algorithms.streaming_training import record_training_outcomes, next_goal_streak, load_stream_policy, summarize_validation


def test_completed_episode_retains_seed_after_pool_replacement():
    from dataclasses import replace
    import jax
    import jax.numpy as jnp
    from algorithms.normalization import RunningStats
    from algorithms.ppo import ActorCritic
    from algorithms.rollout import collect_rollout, robotaxi_step
    from env.robotaxi import RobotaxiEnv, RobotaxiParams
    from helpers import make_map, make_env
    params = replace(RobotaxiParams(), max_episode_steps=2)
    _, initial = make_env(make_map(), params)
    states = (jax.tree_util.tree_map(lambda x: jnp.stack([x]), initial), jnp.array([111], dtype=jnp.int32))
    replacement = (states[0], jnp.array([222], dtype=jnp.int32))
    def observe(s): return RobotaxiEnv.get_observation(s[0], params)[0].as_vector()
    def step(s, a):
        obs, new, reward, done, truncated = robotaxi_step(s[0], a, params)
        return obs, (new, s[1]), reward, done, truncated
    obs = jax.vmap(observe)(states)
    model = ActorCritic(jax.random.PRNGKey(0), hidden_width=16)
    gather = jax.jit(lambda s, o, k: collect_rollout(step, observe, s, o, replacement, k, model,
                                                     RunningStats.create(), 1, 1, .999))
    (states, obs, key), first = gather(states, obs, jax.random.PRNGKey(2))
    assert not bool(first['done'][0, 0])
    (states, obs, key), second = gather(states, obs, key)
    assert bool(second['done'][0, 0])
    assert int(second['episode_map_index'][0, 0]) == 111
    assert int(states[1][0]) == 222


def test_only_completed_training_episodes_count_and_seed_identity_persists():
    c = TrainingSuccessController(seed=1)
    data = {'done': np.array([[False, True], [True, False]]),
            'episode_goal': np.array([[True, False], [True, True]]),
            'episode_map_index': np.array([[1_000_000, 1_000_001], [1_000_002, 1_000_003]])}
    result = record_training_outcomes(c, 3, data)
    assert result['episodes'] == 2 and result['success_rate'] == .5
    assert result['unique_maps'] == 2
    assert c.episodes.tolist() == [0, 0, 0, 2, 0]
    assert result['completed_seeds'] == [1_000_001, 1_000_002]


def test_stream_checkpoint_can_load_for_inference_but_not_resume(tmp_path):
    import jax
    import jax.numpy as jnp
    from algorithms.checkpoint import save_checkpoint
    from algorithms.normalization import RunningStats
    from algorithms.ppo import ActorCritic
    model = ActorCritic(jax.random.PRNGKey(3), hidden_width=128)
    config = {'format': 'stream-policy-v1', 'resumable': False, 'seed': 3,
              'model': {'hidden_width': 128, 'hidden_layers': 2}}
    path = tmp_path / 'policy.eqx'
    save_checkpoint(path, (model, RunningStats.create()), config)
    policy, loaded = load_stream_policy(path)
    assert loaded['resumable'] is False
    assert policy(jnp.zeros(43)).shape == (2,)
    np.testing.assert_allclose(policy(jnp.zeros(43)), jnp.tanh(model.actor(jnp.zeros(43))), atol=1e-6)


def test_validation_metrics_count_contacts_and_success_times():
    summary = summarize_validation({'goal_reached': [True, False, True],
                                    'sim_time': [4., 60., 8.], 'collisions': [0, 10, 2], 'mean_speed': [2., 0., 4.]})
    assert summary['success_rate'] == pytest.approx(2 / 3)
    assert summary['clean_goal_rate'] == pytest.approx(1 / 3)
    assert summary['time_to_goal_seconds_mean'] == 6
    assert summary['episode_duration_seconds_mean'] == 24
    assert summary['speed_mps_mean'] == 2
    assert summary['contact_steps_mean'] == 4
    assert summary['contact_episode_fraction'] == pytest.approx(2 / 3)
    failed = summarize_validation({'goal_reached': [False], 'sim_time': [60.], 'collisions': [0], 'mean_speed': [0.]})
    assert 'time_to_goal_seconds_mean' not in failed
    assert failed['clean_goal_rate'] == 0.  # Contact-free timeout is not a clean goal.
    with pytest.raises(ValueError):
        summarize_validation({'goal_reached': [], 'sim_time': [], 'collisions': [], 'mean_speed': []})


def test_validation_only_changes_stop_streak():
    c = TrainingSuccessController(seed=42)
    p = c.probabilities().copy()
    assert next_goal_streak(0, [1, .98, 1, .96, .96]) == 1
    assert next_goal_streak(1, [1, .98, 1, .96, .94]) == 0
    assert next_goal_streak(1, [1, 1, 1, 1, 1]) == 2
    np.testing.assert_array_equal(c.probabilities(), p)
    with pytest.raises(ValueError): next_goal_streak(0, [1, 1])
