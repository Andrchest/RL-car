#!/usr/bin/env python3
"""Register a validated PPO checkpoint as a candidate without moving aliases.

Only loads trusted MLflow pyfunc models. The checkpoint and source/test run IDs
are recorded for provenance; this command never promotes an alias.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from algorithms.inference import forward
from ppo_test_eval import load_policy
from tracking.mlflow_tracker import tracked_run, check_server, client


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--training-run', required=True)
    p.add_argument('--evaluation-run', required=True)
    p.add_argument('--model-name', default='robotaxi-policy')
    p.add_argument('--existing-version', help='verify an existing version instead of creating another')
    args = p.parse_args()
    if not check_server(): raise RuntimeError('MLflow unavailable')
    path = args.checkpoint.resolve()
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    api = client()
    train = api.get_run(args.training_run)
    evaluation = api.get_run(args.evaluation_run)
    if train.info.status != 'FINISHED' or evaluation.info.status != 'FINISHED':
        raise ValueError('source and evaluation runs must be finished')
    if evaluation.data.tags.get('source_checkpoint_sha256') != sha:
        raise ValueError('evaluation run does not match checkpoint SHA-256')
    policy, _, _, step = load_policy(path)
    probe = np.random.default_rng(123).uniform(-1, 1, size=(4, 43)).astype(np.float32)
    expected = forward(policy, probe)
    def current_alias():
        from mlflow.exceptions import MlflowException
        try:
            return api.get_registered_model(args.model_name).aliases.get('current')
        except MlflowException as exc:
            if exc.error_code != 'RESOURCE_DOES_NOT_EXIST': raise
            return None
    alias_before = current_alias()
    with tracked_run(run_name='ppo-candidate-registration', tags={'kind': 'candidate-registration',
                     'training_run_id': args.training_run, 'evaluation_run_id': args.evaluation_run,
                     'checkpoint_sha256': sha}) as tr:
        tr.log_dict({'checkpoint_sha256': sha, 'checkpoint_step': step,
                     'training_run': args.training_run, 'evaluation_run': args.evaluation_run}, 'provenance.json')
        if args.existing_version:
            version_info = api.get_model_version(args.model_name, args.existing_version)
            source_run = api.get_run(version_info.run_id)
            if source_run.data.tags.get('checkpoint_sha256') != sha:
                raise ValueError('existing version does not match checkpoint SHA-256')
            version = args.existing_version
        else:
            result = tr.log_model_equinox(policy, forward=forward, example_input=probe,
                                         name='ppo-candidate', register=args.model_name, alias=None)
            if result is None: raise RuntimeError('tracking is disabled')
            version = result['registered']['version']
        uri = f'models:/{args.model_name}/{version}'
        code = ('import json,mlflow.pyfunc,numpy as np; import tracking.mlflow_tracker; '
                f'm=mlflow.pyfunc.load_model({uri!r}); '
                'x=np.random.default_rng(123).uniform(-1,1,size=(4,43)).astype(np.float32); '
                'print(json.dumps(np.asarray(m.predict(x)).tolist()))')
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), JAX_PLATFORMS='cpu')
        output = subprocess.run([sys.executable, '-c', code], env=env, text=True,
                                capture_output=True, check=True)
        actual = np.asarray(json.loads(output.stdout.strip().splitlines()[-1]))
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        alias_after = current_alias()
        if alias_before != alias_after: raise RuntimeError('current alias changed during registration')
        print('run_id:', tr.run_id, 'model:', uri, 'prediction matches; current:', alias_after, flush=True)


if __name__ == '__main__': main()
