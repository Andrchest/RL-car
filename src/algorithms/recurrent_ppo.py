"""Shared-memory recurrent actor-critic, independent of the MLP policy."""
from __future__ import annotations
import equinox as eqx
import jax
import jax.numpy as jnp


class RecurrentActorCritic(eqx.Module):
    encoder: eqx.nn.Linear
    memory: eqx.nn.LSTMCell
    actor: eqx.nn.Linear
    critic: eqx.nn.Linear
    log_std: jax.Array
    hidden_size: int = eqx.field(static=True)

    def __init__(self, key, hidden_size=256, obs_size=43, action_size=2):
        enc, mem, actor, critic = jax.random.split(key, 4)
        self.encoder = eqx.nn.Linear(obs_size, hidden_size, key=enc)
        self.memory = eqx.nn.LSTMCell(hidden_size, hidden_size, key=mem)
        self.actor = eqx.nn.Linear(hidden_size, action_size, key=actor)
        self.critic = eqx.nn.Linear(hidden_size, 1, key=critic)
        self.log_std = jnp.zeros((action_size,), dtype=jnp.float32)
        self.hidden_size = hidden_size

    def initial_state(self, batch_shape=()):
        zeros = jnp.zeros((*batch_shape, self.hidden_size), dtype=jnp.float32)
        return zeros, zeros

    def __call__(self, obs, state):
        h, c = self.memory(jax.nn.tanh(self.encoder(obs)), state)
        return self.actor(h), self.critic(h)[0], (h, c)


def run_sequence(model, observations, initial_state, episode_starts):
    """Time-major unroll; episode_starts resets memory *before* each input.

    Each leaf has time x batch leading axes, initial_state has batch x hidden.
    """
    def step(state, item):
        obs, starts = item
        state = jax.tree_util.tree_map(lambda x: jnp.where(starts[:, None], 0., x), state)
        means, values, next_state = jax.vmap(model)(obs, state)
        return next_state, (means, values)
    return jax.lax.scan(step, initial_state, (observations, episode_starts))
