"""Experimental recurrent actor-critic architectures, separate from baseline."""
import equinox as eqx
import jax
import jax.numpy as jnp


class SharedLSTMMLPHeads(eqx.Module):
    encoder1: eqx.nn.Linear
    encoder2: eqx.nn.Linear
    memory: eqx.nn.LSTMCell
    actor1: eqx.nn.Linear
    actor2: eqx.nn.Linear
    critic1: eqx.nn.Linear
    critic2: eqx.nn.Linear
    log_std: jax.Array
    hidden_size: int = eqx.field(static=True)

    def __init__(self, key, hidden_size=256, obs_size=43, action_size=2):
        keys = jax.random.split(key, 7)
        self.encoder1 = eqx.nn.Linear(obs_size, hidden_size, key=keys[0])
        self.encoder2 = eqx.nn.Linear(hidden_size, hidden_size, key=keys[1])
        self.memory = eqx.nn.LSTMCell(hidden_size, hidden_size, key=keys[2])
        self.actor1 = eqx.nn.Linear(hidden_size, hidden_size, key=keys[3])
        self.actor2 = eqx.nn.Linear(hidden_size, action_size, key=keys[4])
        self.critic1 = eqx.nn.Linear(hidden_size, hidden_size, key=keys[5])
        self.critic2 = eqx.nn.Linear(hidden_size, 1, key=keys[6])
        self.log_std = jnp.zeros((action_size,), dtype=jnp.float32)
        self.hidden_size = hidden_size

    def initial_state(self, batch_shape=()):
        zeros = jnp.zeros((*batch_shape, self.hidden_size), dtype=jnp.float32)
        return zeros, zeros

    def __call__(self, obs, state):
        encoded = jax.nn.tanh(self.encoder2(jax.nn.tanh(self.encoder1(obs))))
        h, c = self.memory(encoded, state)
        return self.actor2(jax.nn.tanh(self.actor1(h))), self.critic2(jax.nn.tanh(self.critic1(h)))[0], (h, c)


class SeparateLSTMActorCritic(eqx.Module):
    actor_encoder: eqx.nn.Linear
    critic_encoder: eqx.nn.Linear
    actor_memory: eqx.nn.LSTMCell
    critic_memory: eqx.nn.LSTMCell
    actor: eqx.nn.Linear
    critic: eqx.nn.Linear
    log_std: jax.Array
    hidden_size: int = eqx.field(static=True)

    def __init__(self, key, hidden_size=256, obs_size=43, action_size=2):
        keys = jax.random.split(key, 6)
        self.actor_encoder = eqx.nn.Linear(obs_size, hidden_size, key=keys[0])
        self.critic_encoder = eqx.nn.Linear(obs_size, hidden_size, key=keys[1])
        self.actor_memory = eqx.nn.LSTMCell(hidden_size, hidden_size, key=keys[2])
        self.critic_memory = eqx.nn.LSTMCell(hidden_size, hidden_size, key=keys[3])
        self.actor = eqx.nn.Linear(hidden_size, action_size, key=keys[4])
        self.critic = eqx.nn.Linear(hidden_size, 1, key=keys[5])
        self.log_std = jnp.zeros((action_size,), dtype=jnp.float32)
        self.hidden_size = hidden_size

    def initial_state(self, batch_shape=()):
        zeros = jnp.zeros((*batch_shape, 2 * self.hidden_size), dtype=jnp.float32)
        return zeros, zeros

    def __call__(self, obs, state):
        ah, ch = jnp.split(state[0], 2)
        ac, cc = jnp.split(state[1], 2)
        ah, ac = self.actor_memory(jax.nn.tanh(self.actor_encoder(obs)), (ah, ac))
        ch, cc = self.critic_memory(jax.nn.tanh(self.critic_encoder(obs)), (ch, cc))
        return self.actor(ah), self.critic(ch)[0], (jnp.concatenate((ah, ch)), jnp.concatenate((ac, cc)))


class SeparateLSTMDeepEncoder(SeparateLSTMActorCritic):
    """Separate actor/critic with a second encoder layer, linear outputs."""
    actor_encoder2: eqx.nn.Linear
    critic_encoder2: eqx.nn.Linear

    def __init__(self, key, hidden_size=256, obs_size=43, action_size=2):
        super().__init__(key, hidden_size, obs_size, action_size)
        akey, ckey = jax.random.split(jax.random.fold_in(key, 101))
        self.actor_encoder2 = eqx.nn.Linear(hidden_size, hidden_size, key=akey)
        self.critic_encoder2 = eqx.nn.Linear(hidden_size, hidden_size, key=ckey)

    def __call__(self, obs, state):
        ah, ch = jnp.split(state[0], 2)
        ac, cc = jnp.split(state[1], 2)
        a = jax.nn.tanh(self.actor_encoder2(jax.nn.tanh(self.actor_encoder(obs))))
        c = jax.nn.tanh(self.critic_encoder2(jax.nn.tanh(self.critic_encoder(obs))))
        ah, ac = self.actor_memory(a, (ah, ac))
        ch, cc = self.critic_memory(c, (ch, cc))
        return self.actor(ah), self.critic(ch)[0], (jnp.concatenate((ah, ch)), jnp.concatenate((ac, cc)))


class SeparateLSTMDeepEncoderHeads(SeparateLSTMDeepEncoder):
    """Independent actor/critic: two-layer encoder, LSTM, then MLP head."""
    actor_hidden: eqx.nn.Linear
    critic_hidden: eqx.nn.Linear

    def __init__(self, key, hidden_size=256, obs_size=43, action_size=2):
        super().__init__(key, hidden_size, obs_size, action_size)
        akey, ckey = jax.random.split(jax.random.fold_in(key, 102))
        self.actor_hidden = eqx.nn.Linear(hidden_size, hidden_size, key=akey)
        self.critic_hidden = eqx.nn.Linear(hidden_size, hidden_size, key=ckey)

    def __call__(self, obs, state):
        ah, ch = jnp.split(state[0], 2)
        ac, cc = jnp.split(state[1], 2)
        a = jax.nn.tanh(self.actor_encoder2(jax.nn.tanh(self.actor_encoder(obs))))
        c = jax.nn.tanh(self.critic_encoder2(jax.nn.tanh(self.critic_encoder(obs))))
        ah, ac = self.actor_memory(a, (ah, ac))
        ch, cc = self.critic_memory(c, (ch, cc))
        mean = self.actor(jax.nn.tanh(self.actor_hidden(ah)))
        value = self.critic(jax.nn.tanh(self.critic_hidden(ch)))[0]
        return mean, value, (jnp.concatenate((ah, ch)), jnp.concatenate((ac, cc)))


class SeparateLSTMDeepHeads(SeparateLSTMActorCritic):
    """Separate actor/critic with one additional hidden layer after each LSTM."""
    actor_hidden: eqx.nn.Linear
    critic_hidden: eqx.nn.Linear

    def __init__(self, key, hidden_size=256, obs_size=43, action_size=2):
        super().__init__(key, hidden_size, obs_size, action_size)
        akey, ckey = jax.random.split(jax.random.fold_in(key, 102))
        self.actor_hidden = eqx.nn.Linear(hidden_size, hidden_size, key=akey)
        self.critic_hidden = eqx.nn.Linear(hidden_size, hidden_size, key=ckey)

    def __call__(self, obs, state):
        ah, ch = jnp.split(state[0], 2)
        ac, cc = jnp.split(state[1], 2)
        ah, ac = self.actor_memory(jax.nn.tanh(self.actor_encoder(obs)), (ah, ac))
        ch, cc = self.critic_memory(jax.nn.tanh(self.critic_encoder(obs)), (ch, cc))
        mean = self.actor(jax.nn.tanh(self.actor_hidden(ah)))
        value = self.critic(jax.nn.tanh(self.critic_hidden(ch)))[0]
        return mean, value, (jnp.concatenate((ah, ch)), jnp.concatenate((ac, cc)))
