import jax
import jax.numpy as jnp
import numpy as np
from algorithms.normalization import RunningStats
from algorithms.ppo import squashed_log_prob
from algorithms.recurrent_ppo import RecurrentActorCritic, run_sequence
from algorithms.recurrent_rollout import collect_recurrent_rollout


def test_recurrent_rollout_resets_only_finished_lane_and_replays_log_probs():
    model = RecurrentActorCritic(jax.random.PRNGKey(0), hidden_size=8)
    def observe(state):
        return jnp.full((43,), state, dtype=jnp.float32)
    def step(state, action):
        new = state + 1
        return observe(new), new, jnp.float32(0), new >= 3, jnp.bool_(False)
    states = jnp.array([2., 0.])
    obs = jax.vmap(observe)(states)
    memory = model.initial_state((2,))
    pool = jnp.array([0.])
    (states, obs, memory, starts, key), data = collect_recurrent_rollout(
        step, observe, states, obs, memory, jnp.array([False, False]), pool,
        jax.random.PRNGKey(1), model, RunningStats.create(), 2, 1, .99)
    assert bool(data['done'][0, 0]) and not bool(data['done'][0, 1])
    assert bool(data['episode_starts'][1, 0]) and not bool(data['episode_starts'][1, 1])
    np.testing.assert_allclose(data['memory_h'][1, 0], 0.)
    assert np.any(np.abs(np.asarray(data['memory_h'][1, 1])) > 1e-7)
    _, (means, _) = run_sequence(model, data['obs'],
        (data['memory_h'][0], data['memory_c'][0]), data['episode_starts'])
    logp = jax.vmap(jax.vmap(squashed_log_prob, in_axes=(0, 0, None)), in_axes=(0, 0, None))(
        data['pre_tanh'], means, model.log_std)
    np.testing.assert_allclose(logp, data['old_log_prob'], atol=1e-5)
