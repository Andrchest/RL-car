"""Resumable training checkpoints with explicit metadata and no pickle.

The caller supplies the complete dynamic training state pytree and an
identically structured template on load. The config must include all shape,
optimizer and curriculum parameters needed to reconstruct that template.
"""
from __future__ import annotations
import io
import json
import os
from pathlib import Path
import struct
import tempfile

import equinox as eqx

_MAGIC = b'IAEMLPPO1'
_MAX_HEADER = 1024 * 1024


def save_checkpoint(path, state, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if len(header) > _MAX_HEADER:
        raise ValueError('checkpoint configuration is too large')
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.ppo-', delete=False) as f:
        tmp = f.name
        try:
            f.write(_MAGIC)
            f.write(struct.pack('>I', len(header)))
            f.write(header)
            eqx.tree_serialise_leaves(f, state)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            os.unlink(tmp)
            raise
    os.replace(tmp, path)


def read_checkpoint_config(path):
    """Read untrusted checkpoint metadata without deserializing its arrays."""
    with open(path, 'rb') as f:
        if f.read(len(_MAGIC)) != _MAGIC:
            raise ValueError('not an IAEML PPO checkpoint')
        size_bytes = f.read(4)
        if len(size_bytes) != 4:
            raise ValueError('truncated checkpoint header')
        size = struct.unpack('>I', size_bytes)[0]
        if size > _MAX_HEADER:
            raise ValueError('checkpoint header is too large')
        header = f.read(size)
        if len(header) != size:
            raise ValueError('truncated checkpoint header')
        return json.loads(header)


def load_checkpoint(path, template, *, expected_config=None):
    with open(path, 'rb') as f:
        if f.read(len(_MAGIC)) != _MAGIC:
            raise ValueError('not an IAEML PPO checkpoint')
        size_bytes = f.read(4)
        if len(size_bytes) != 4:
            raise ValueError('truncated checkpoint header')
        size = struct.unpack('>I', size_bytes)[0]
        if size > _MAX_HEADER:
            raise ValueError('checkpoint header is too large')
        header = f.read(size)
        if len(header) != size:
            raise ValueError('truncated checkpoint header')
        config = json.loads(header)
        if expected_config is not None and config != expected_config:
            raise ValueError('checkpoint configuration does not match requested training configuration')
        try:
            state = eqx.tree_deserialise_leaves(f, template)
        except Exception as exc:
            raise ValueError('checkpoint state is corrupt or incompatible with its template') from exc
        if f.read(1):
            raise ValueError('unexpected data after checkpoint state')
    return state, config
