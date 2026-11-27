"""Explicit-state inference for trusted recurrent streaming checkpoints."""
import jax
import jax.numpy as jnp
from .checkpoint import load_checkpoint, read_checkpoint_config
from .normalization import RunningStats, normalize
from .recurrent_ppo import RecurrentActorCritic
from .recurrent_variants import (SharedLSTMMLPHeads, SeparateLSTMActorCritic,
                                 SeparateLSTMDeepEncoder, SeparateLSTMDeepHeads, SeparateLSTMDeepEncoderHeads)


def load_recurrent_policy(path):
    config = read_checkpoint_config(path)
    if config.get('format') != 'lstm-stream-policy-v1' or config.get('resumable') is not False:
        raise ValueError('unsupported recurrent inference checkpoint')
    architecture = config['model'].get('architecture', 'baseline')
    models = {'baseline': RecurrentActorCritic, 'mlp-heads': SharedLSTMMLPHeads,
              'separate': SeparateLSTMActorCritic, 'separate-deep-encoder': SeparateLSTMDeepEncoder,
              'separate-deep-heads': SeparateLSTMDeepHeads,
              'separate-deep-encoder-heads': SeparateLSTMDeepEncoderHeads}
    if architecture not in models:
        raise ValueError('unsupported recurrent architecture')
    template = models[architecture](jax.random.PRNGKey(config['seed']), hidden_size=config['model']['hidden_width'])
    (model, normalizer), _ = load_checkpoint(path, (template, RunningStats.create()), expected_config=config)
    return model, normalizer, config


def recurrent_action(model, normalizer, observation, memory):
    normalized, _ = normalize(normalizer, observation)
    mean, _, memory = model(normalized, memory)
    return jnp.tanh(mean), memory
