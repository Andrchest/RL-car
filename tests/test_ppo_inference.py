import numpy as np
import pytest
import jax
import jax.numpy as jnp
import equinox as eqx
from algorithms.ppo import ActorCritic
from algorithms.normalization import RunningStats, update_stats
from algorithms.inference import InferencePolicy, forward


def test_normalized_policy_roundtrip(tmp_path):
    model = ActorCritic(jax.random.PRNGKey(8), hidden_width=128)
    stats, _ = update_stats(RunningStats.create(), jnp.arange(129, dtype=jnp.float32).reshape(3, 43))
    policy = InferencePolicy(model.actor, stats)
    data = np.ones((2, 43), np.float32)
    prediction = forward(policy, data)
    assert prediction.shape == (2, 2) and np.all(np.abs(prediction) <= 1)
    path = tmp_path / 'policy.eqx'
    eqx.tree_serialise_leaves(path, policy)
    restored = eqx.tree_deserialise_leaves(path, InferencePolicy(model.actor, RunningStats.create()))
    np.testing.assert_allclose(forward(restored, data), prediction)
    with pytest.raises(ValueError, match='nonfinite'):
        forward(restored, np.full((1, 43), np.nan))
    with pytest.raises(ValueError, match='shape'):
        forward(restored, np.zeros((43,)))
