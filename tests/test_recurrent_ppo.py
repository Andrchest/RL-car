import jax
import jax.numpy as jnp
import numpy as np
from algorithms.recurrent_ppo import RecurrentActorCritic, run_sequence


def test_sequence_reset_is_per_lane_and_fragment_carry_is_preserved():
    model = RecurrentActorCritic(jax.random.PRNGKey(0), hidden_size=16)
    observations = jax.random.normal(jax.random.PRNGKey(1), (4, 2, 43))
    starts = jnp.array([[False, False], [False, False], [True, False], [False, False]])
    initial = model.initial_state((2,))
    final, (means, values) = run_sequence(model, observations, initial, starts)
    split, (left, _) = run_sequence(model, observations[:2], initial, starts[:2])
    split, (right, _) = run_sequence(model, observations[2:], split, starts[2:])
    np.testing.assert_allclose(jnp.concatenate((left, right)), means, atol=1e-6)
    single, _, _ = model(observations[2, 0], model.initial_state())
    np.testing.assert_allclose(single, means[2, 0], atol=1e-6)
    assert means.shape == (4, 2, 2) and values.shape == (4, 2)
    np.testing.assert_allclose(split[0], final[0], atol=1e-6)
