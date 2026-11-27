import jax
import jax.numpy as jnp
import numpy as np
import optax
from algorithms.normalization import RunningStats
from algorithms.recurrent_ppo import RecurrentActorCritic
from algorithms.recurrent_rollout import collect_recurrent_rollout
from algorithms.recurrent_training import make_sequence_batch, recurrent_loss, optimize_recurrent


def test_sequence_batch_reconstructs_old_policy_and_optimizes():
    model = RecurrentActorCritic(jax.random.PRNGKey(0), hidden_size=8)
    def observe(s): return jnp.full((43,), s, dtype=jnp.float32)
    def step(s, a):
        n = s + 1
        return observe(n), n, jnp.float32(1), n >= 3, jnp.bool_(False)
    states = jnp.array([0., 1.])
    (_, _, _, _, _), data = collect_recurrent_rollout(
        step, observe, states, jax.vmap(observe)(states), model.initial_state((2,)),
        jnp.zeros(2, dtype=bool), jnp.array([0.]), jax.random.PRNGKey(1),
        model, RunningStats.create(), 4, 1, .99)
    batch = make_sequence_batch(data, 2)
    assert batch['obs'].shape == (4, 2, 43)
    _, metrics = recurrent_loss(model, batch)
    np.testing.assert_allclose(metrics['approx_kl'], 0, atol=1e-6)
    burn = make_sequence_batch(data, 2, burn_in=2)
    assert burn['burn_valid'].tolist() == [[False, False], [False, False], [True, True], [True, True]]
    _, burn_metrics = recurrent_loss(model, burn)
    np.testing.assert_allclose(burn_metrics['approx_kl'], 0, atol=1e-6)
    optimizer = optax.adam(1e-3)
    state = optimizer.init(model)
    model, state, metrics, _ = optimize_recurrent(model, state, optimizer, data,
                                                   jax.random.PRNGKey(2), sequence_length=2,
                                                   minibatch_sequences=2, num_epochs=2)
    assert bool(metrics['finite'])
