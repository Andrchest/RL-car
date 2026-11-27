#!/usr/bin/env python3
"""Verify a normalized PPO model in MLflow Registry without moving an alias."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import jax
import numpy as np
from algorithms.inference import InferencePolicy, forward
from algorithms.normalization import RunningStats
from algorithms.ppo import ActorCritic
from tracking.mlflow_tracker import tracked_run


def main():
    probe = np.linspace(-1, 1, 43, dtype=np.float32)[None, :]
    policy = InferencePolicy(ActorCritic(jax.random.PRNGKey(5)).actor, RunningStats.create())
    expected = forward(policy, probe)
    with tracked_run(run_name='ppo-registry-inference-smoke', experiment='robotaxi-smoke',
                     tags={'kind': 'smoke', 'algorithm': 'ppo', 'stage': '2'}) as tr:
        result = tr.log_model_equinox(policy, forward=forward, example_input=probe,
                                     name='ppo-smoke', register='robotaxi-smoke-policy', alias=None)
        if result is None:
            raise RuntimeError('registry verification requires MLflow tracking')
        version = result['registered']['version']
        uri = f'models:/robotaxi-smoke-policy/{version}'
        code = ('import json,mlflow.pyfunc,numpy as np; import tracking.mlflow_tracker; '
                f'm=mlflow.pyfunc.load_model({uri!r}); '
                'x=np.linspace(-1,1,43,dtype=np.float32)[None,:]; '
                'print(json.dumps(np.asarray(m.predict(x)).tolist()))')
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), JAX_PLATFORMS='cpu')
        out = subprocess.run([sys.executable, '-c', code], env=env, text=True,
                             capture_output=True, check=True)
        actual = np.asarray(json.loads(out.stdout.strip().splitlines()[-1]))
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        print('run_id:', tr.run_id, 'model:', uri, 'prediction matches')


if __name__ == '__main__': main()
