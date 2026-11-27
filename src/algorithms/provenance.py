"""Small, secret-free provenance manifest for PPO experiments."""
from __future__ import annotations
import hashlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import jax
import numpy as np


def source_manifest(root):
    root = Path(root)
    files = []
    for name in ('src/algorithms', 'src/env', 'src/tracking'):
        directory = root / name
        if directory.is_dir(): files.extend(directory.rglob('*.py'))
    files.extend((root / 'scripts').glob('ppo_*.py'))
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(files) if path.is_file()}


def runtime_manifest(root, model):
    packages = {}
    for name in ('jax', 'jaxlib', 'equinox', 'optax', 'mlflow', 'numpy', 'psutil', 'nvidia-ml-py'):
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    git = {}
    for key, args in [('sha', ['rev-parse', 'HEAD']), ('status_porcelain', ['status', '--porcelain'])]:
        try:
            result = subprocess.run(['git', *args], cwd=root, check=True, capture_output=True, text=True, timeout=5).stdout.strip()
            git[key] = (bool(result) if key == 'status_porcelain' else result)
        except (OSError, subprocess.SubprocessError): git[key] = None
    return {'packages': packages, 'git': git, 'devices': [str(d) for d in jax.devices()],
            'jax_default_matmul_precision': str(jax.config.jax_default_matmul_precision),
            'jax_preallocate': os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE', 'default'),
            'trainable_parameter_count': sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(model)
                                             if hasattr(x, 'dtype') and np.issubdtype(x.dtype, np.inexact)),
            'source_sha256': source_manifest(root)}
