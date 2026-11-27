"""JSON (de)serialization of maps.

* ``NaN`` / ``Infinity`` literals are rejected (``json`` accepts them by
  default, which would silently produce a corrupt map).
* Unknown fields, wrong types and a wrong ``version`` are rejected by
  :func:`env.maps.schema.map_from_dict`.
* Saving is deterministic: keys keep a fixed order, floats are written as-is
  (no locale-dependent formatting), so ``dumps(loads(x)) == x`` byte for byte.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Union

from . import schema
from .schema import MapSchemaError, MapSpec

PathLike = Union[str, os.PathLike]


def _reject_constant(value: str) -> Any:
    raise MapSchemaError(f"non-finite JSON literal {value!r} is not allowed")


def dumps(spec: MapSpec, indent: int = 2) -> str:
    """Serialize a map to JSON text."""
    return json.dumps(schema.map_to_dict(spec), indent=indent,
                      allow_nan=False, sort_keys=False,
                      separators=(",", ": ") if indent else (",", ":"))


def loads(text: str) -> MapSpec:
    """Parse JSON text into a validated :class:`MapSpec`."""
    try:
        payload = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise MapSchemaError(f"invalid JSON: {exc}") from exc
    return schema.map_from_dict(payload)


def from_dict(payload: Dict[str, Any]) -> MapSpec:
    return schema.map_from_dict(payload)


def to_dict(spec: MapSpec) -> Dict[str, Any]:
    return schema.map_to_dict(spec)


def save_map(spec: MapSpec, path: PathLike, indent: int = 2) -> Path:
    """Write a map to ``path`` (parent directories are created)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dumps(spec, indent=indent) + "\n", encoding="utf-8")
    return p


def load_map(path: PathLike) -> MapSpec:
    """Read and validate a map from ``path``."""
    return loads(Path(path).read_text(encoding="utf-8"))
