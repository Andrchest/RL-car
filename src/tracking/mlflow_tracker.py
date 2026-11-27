"""Thin MLflow layer for the robotaxi project (Stage 2 training / evaluation).

The tracking server runs on this machine (see ``docs/MLFLOW.md``).  This module
is deliberately small: it only adds the conventions the project needs

* one experiment (``robotaxi``) plus reference experiments,
* flattened config -> run params,
* episode/eval summaries -> run metrics,
* map JSON -> run artifact,
* JAX/Equinox modules -> logged + registered MLflow models.

Typical use inside a training loop::

    from tracking.mlflow_tracker import tracked_run

    with tracked_run(run_name="ppo-level1", tags={"stage": "2"}) as tr:
        tr.log_config({"lr": 3e-4, "env": {"level": 1, "seed": 0}})
        for update in range(n_updates):
            ...
            tr.log_metrics({"train/return": ret}, step=update)
        tr.log_eval(episodes, step=n_updates, prefix="eval")
        tr.log_model_equinox(policy, forward=predict, example_input=obs,
                             name="policy", register="robotaxi-policy")

Everything obeys ``MLFLOW_TRACKING_URI`` (default ``http://127.0.0.1:5000``);
set ``MLFLOW_DISABLED=1`` to turn every call into a no-op (CI, quick tests).
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, MutableMapping, Optional, Sequence

__all__ = [
    "DEFAULT_EXPERIMENT",
    "Tracker",
    "TrackerUnavailable",
    "check_server",
    "client",
    "configure",
    "ensure_experiment",
    "git_context",
    "tracked_run",
    "tracking_uri",
]

DEFAULT_EXPERIMENT = "robotaxi"
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
_PARAM_VALUE_LIMIT = 500
_PARAM_KEY_RE = re.compile(r"[^A-Za-z0-9_.\- /]")


class TrackerUnavailable(RuntimeError):
    """Raised when the MLflow tracking server cannot be reached."""


# --------------------------------------------------------------------------- #
# Environment / connection
# --------------------------------------------------------------------------- #
def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI).rstrip("/")


def _disabled() -> bool:
    return os.environ.get("MLFLOW_DISABLED", "").lower() in {"1", "true", "yes"}


def configure() -> str:
    """Point the global ``mlflow`` module at the project server; returns the URI.

    Called automatically on import, so plain ``mlflow.pyfunc.load_model(...)``
    in any script works after ``import tracking.mlflow_tracker``.
    """
    uri = tracking_uri()
    if not _disabled():
        try:
            import mlflow

            mlflow.set_tracking_uri(uri)
        except Exception:  # pragma: no cover - mlflow not installed
            pass
    return uri


def client():
    """Return an ``MlflowClient`` bound to :func:`tracking_uri`."""
    from mlflow.tracking import MlflowClient

    configure()
    return MlflowClient(tracking_uri=tracking_uri())


def check_server(timeout: float = 3.0) -> bool:
    """True when the tracking server answers ``/health``."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(f"{tracking_uri()}/health", timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def assert_server() -> None:
    if _disabled():
        return
    if not check_server():
        raise TrackerUnavailable(
            f"MLflow tracking server is not reachable at {tracking_uri()}. "
            "Start it with `systemctl --user start mlflow` (see docs/MLFLOW.md) "
            "or set MLFLOW_TRACKING_URI / MLFLOW_DISABLED=1."
        )


def ensure_experiment(name: str = DEFAULT_EXPERIMENT,
                      tags: Optional[Mapping[str, str]] = None,
                      description: Optional[str] = None) -> str:
    """Create the experiment if missing; returns its id."""
    cl = client()
    existing = cl.get_experiment_by_name(name)
    if existing is not None:
        return existing.experiment_id
    exp_id = cl.create_experiment(name, tags=dict(tags or {}))
    if description:
        cl.set_experiment_tag(exp_id, "mlflow.note.content", description)
    return exp_id


def git_context(cwd: Optional[str] = None) -> dict[str, str]:
    """Best-effort git sha/branch/dirty flags for run tags."""
    repo = cwd or str(Path(__file__).resolve().parents[2])

    def _git(*args: str) -> str:
        try:
            out = subprocess.run(("git", *args), cwd=repo, capture_output=True,
                                 text=True, timeout=5)
            return out.stdout.strip() if out.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""

    sha = _git("rev-parse", "HEAD")
    return {
        "git.sha": sha[:12],
        "git.branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git.dirty": str(bool(_git("status", "--porcelain"))).lower(),
    }


# --------------------------------------------------------------------------- #
# Value normalisation
# --------------------------------------------------------------------------- #
def _sanitize_param(value: Any) -> str:
    if isinstance(value, bool):
        text = str(value)
    elif isinstance(value, (int, float, str)):
        text = str(value)
    elif value is None:
        text = "null"
    elif is_dataclass(value):
        text = json.dumps(asdict(value), default=str)
    elif isinstance(value, (list, tuple, dict)):
        text = json.dumps(value, default=str)
    else:
        text = repr(value)
    return text if len(text) <= _PARAM_VALUE_LIMIT else text[: _PARAM_VALUE_LIMIT - 3] + "..."


def flatten_config(config: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Nested config (dicts, dataclasses, sequences) -> ``a.b.c`` param strings."""
    flat: dict[str, str] = {}

    def walk(value: Any, path: str) -> None:
        if is_dataclass(value) and not isinstance(value, type):
            value = asdict(value)
        if isinstance(value, Mapping):
            for key, item in value.items():
                walk(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, (list, tuple)) and value and all(
            isinstance(v, (int, float, str, bool)) for v in value
        ):
            for index, item in enumerate(value):
                walk(item, f"{path}.{index}")
        else:
            flat[path or "value"] = _sanitize_param(value)

    walk(config, prefix)
    cleaned: dict[str, str] = {}
    for key, text in flat.items():
        safe = _PARAM_KEY_RE.sub("_", key)
        if safe and safe not in cleaned:
            cleaned[safe] = text
    return cleaned


def _numeric_metrics(values: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in values.items():
        if isinstance(value, bool):
            metrics[key] = float(value)
        elif isinstance(value, (int, float)):
            if value == value and abs(value) != float("inf"):  # NaN/inf guard
                metrics[key] = float(value)
    return metrics


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


# --------------------------------------------------------------------------- #
# Tracker
# --------------------------------------------------------------------------- #
class Tracker:
    """Convenience wrapper around an active MLflow run (no-op when disabled)."""

    def __init__(self, run=None, enabled: bool = True):
        self._run = run
        self.enabled = enabled
        self._client = None
        self._async_metrics = None

    # -- identity ---------------------------------------------------------- #
    @property
    def run_id(self) -> Optional[str]:
        return self._run.info.run_id if self._run is not None else None

    def mlflow_client(self):
        if self._client is None:
            self._client = client()
        return self._client

    # -- params / tags ----------------------------------------------------- #
    def log_config(self, config: Mapping[str, Any], prefix: str = "cfg") -> None:
        """Log a (nested) config mapping as flattened run params."""
        if not self.enabled:
            return
        import mlflow

        mlflow.log_params(flatten_config(config, prefix=prefix))

    def log_params(self, params: Mapping[str, Any], prefix: str = "") -> None:
        if not self.enabled:
            return
        import mlflow

        mlflow.log_params(flatten_config(params, prefix=prefix))

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        if not self.enabled:
            return
        import mlflow

        mlflow.set_tags({k: _sanitize_param(v) for k, v in tags.items()})

    # -- metrics ----------------------------------------------------------- #
    def log_metrics(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        if not self.enabled:
            return
        import mlflow

        clean = _numeric_metrics(metrics)
        if clean:
            if self._async_metrics is not None:
                self._async_metrics.log(clean, step=0 if step is None else step)
            else:
                mlflow.log_metrics(clean, step=step)

    def flush_metrics(self) -> None:
        """Wait for queued metrics and surface asynchronous write failures."""
        if self._async_metrics is not None:
            self._async_metrics.flush()

    def log_episode(self, summary: Mapping[str, Any], step: Optional[int] = None,
                    prefix: str = "episode") -> None:
        """Log one ``rollout()``-style summary as prefixed metrics."""
        if not self.enabled:
            return
        metrics = {f"{prefix}/{k}": v for k, v in summary.items()
                   if k not in {"frames", "map", "final_position"}}
        self.log_metrics(metrics, step=step)

    def log_eval(self, summaries: Iterable[Mapping[str, Any]],
                 step: Optional[int] = None, prefix: str = "eval") -> dict[str, float]:
        """Aggregate a batch of episode summaries (success rate, means, medians)."""
        rows = [row for row in summaries if row]
        if not rows:
            return {}
        import statistics

        def col(name: str) -> list[float]:
            out = []
            for row in rows:
                value = row.get(name)
                if isinstance(value, bool):
                    out.append(float(value))
                elif isinstance(value, (int, float)):
                    out.append(float(value))
            return out

        goals = col("goal_reached")
        returns = col("episode_return")
        metrics = {
            f"{prefix}/episodes": float(len(rows)),
            f"{prefix}/success_rate": _mean(goals),
            f"{prefix}/return_mean": _mean(returns),
            f"{prefix}/return_median": float(statistics.median(returns)) if returns else float("nan"),
            f"{prefix}/return_std": float(statistics.pstdev(returns)) if returns else float("nan"),
            f"{prefix}/collisions_mean": _mean(col("collisions")),
            f"{prefix}/collisions_max": max(col("collisions"), default=float("nan")),
            f"{prefix}/steps_mean": _mean(col("steps")),
            f"{prefix}/ms_per_step_median": (statistics.median(col("ms_per_step"))
                                             if col("ms_per_step") else float("nan")),
            f"{prefix}/final_goal_distance_mean": _mean(col("final_goal_distance")),
            f"{prefix}/max_penetration_max": max(col("max_penetration"), default=float("nan")),
        }
        self.log_metrics(metrics, step=step)
        return metrics

    # -- artifacts --------------------------------------------------------- #
    def log_dict(self, data: Mapping[str, Any], artifact_file: str) -> None:
        if not self.enabled:
            return
        import mlflow

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / Path(artifact_file).name
            path.write_text(json.dumps(data, indent=2, default=str))
            mlflow.log_artifact(str(path), artifact_path=str(Path(artifact_file).parent)
                                if Path(artifact_file).parent != Path(".") else None)

    def log_artifact(self, local_path: str | os.PathLike[str],
                     artifact_path: Optional[str] = None) -> None:
        if not self.enabled:
            return
        import mlflow

        mlflow.log_artifact(str(local_path), artifact_path=artifact_path)

    def log_artifacts(self, local_dir: str | os.PathLike[str],
                      artifact_path: Optional[str] = None) -> None:
        if not self.enabled:
            return
        import mlflow

        mlflow.log_artifacts(str(local_dir), artifact_path=artifact_path)

    def log_text(self, text: str, artifact_file: str) -> None:
        if not self.enabled:
            return
        import mlflow

        mlflow.log_text(text, artifact_file)

    def log_map(self, spec: Any, artifact_file: str = "map/spec.json") -> None:
        """Log a ``MapSpec`` (or any dict) as a run artifact."""
        if not self.enabled:
            return
        if is_dataclass(spec) and not isinstance(spec, type):
            payload = asdict(spec)
        elif isinstance(spec, Mapping):
            payload = dict(spec)
        else:
            from env.maps.serialization import dumps as _dumps  # local import: heavy

            self.log_text(_dumps(spec), artifact_file)
            return
        self.log_dict(payload, artifact_file)

    # -- models ------------------------------------------------------------ #
    def log_model_equinox(self, module: Any, forward: Callable[..., Any],
                          example_input: Any = None, name: str = "policy",
                          register: Optional[str] = None, alias: Optional[str] = None,
                          metadata: Optional[Mapping[str, Any]] = None,
                          input_example: Any = None):
        """Log an Equinox module as a pyfunc model (optionally registered).

        ``forward(module, inputs)`` must turn the deserialised module plus a
        batch/row of inputs into predictions.  Requires ``equinox`` and
        ``cloudpickle`` (both already in ``requirements.txt`` / mlflow deps).
        """
        if not self.enabled:
            return None
        import mlflow
        import mlflow.pyfunc

        model_info = _EquinoxPyfunc.log(module=module, forward=forward, name=name,
                                       metadata=dict(metadata or {}),
                                       input_example=input_example if input_example is not None else example_input)
        result = {"model_uri": model_info.model_uri, "registered": None}
        if register:
            version = mlflow.register_model(f"runs:/{self.run_id}/{name}", register)
            if alias is not None:
                self.mlflow_client().set_registered_model_alias(register, alias,
                                                                version.version)
            result["registered"] = {"name": register, "version": version.version,
                                    "alias": alias}
        return result

    def log_model_fallback(self, module: Any, name: str = "policy"):
        """Log raw ``eqx.tree_serialise_leaves`` artifacts (no pyfunc flavour)."""
        if not self.enabled:
            return None
        import equinox as eqx

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{name}.eqx"
            eqx.tree_serialise_leaves(str(path), module)
            self.log_artifact(path, artifact_path="model")
        return f"runs:/{self.run_id}/model/{name}.eqx"


# --------------------------------------------------------------------------- #
# pyfunc wrapper for Equinox modules
# --------------------------------------------------------------------------- #
try:  # mlflow is a declared dependency, but keep `tracking` importable without it
    from mlflow.pyfunc import PythonModel as _PythonModelBase
except Exception:  # pragma: no cover
    class _PythonModelBase:  # type: ignore[no-redef]
        pass


class _EquinoxPyfunc:
    """Serialize an Equinox module as leaves + template and expose ``predict``."""

    @staticmethod
    def log(module: Any, forward: Callable[..., Any], name: str,
            metadata: Mapping[str, Any], input_example: Any = None):
        import cloudpickle
        import equinox as eqx
        import mlflow
        import mlflow.pyfunc

        with tempfile.TemporaryDirectory() as tmp:
            leaves_path = Path(tmp) / "leaves.eqx"
            eqx.tree_serialise_leaves(str(leaves_path), module)
            template_path = Path(tmp) / "template.pkl"
            template_path.write_bytes(cloudpickle.dumps(module))

            wrapper = _EquinoxPyfuncModel(forward, dict(metadata))
            artifacts = {
                "leaves": str(leaves_path),
                "template": str(template_path),
            }
            return mlflow.pyfunc.log_model(
                name=name,
                python_model=wrapper,
                artifacts=artifacts,
                input_example=input_example,
                pip_requirements=["equinox", "jax", "numpy", "cloudpickle"],
            )


class _EquinoxPyfuncModel(_PythonModelBase):
    """Cloudpickle-able pyfunc wrapper: restores leaves into the pickled template.

    Note: the class is pickled *by reference*, so loading the model back needs
    this project's ``src/`` on ``sys.path`` (``import tracking.mlflow_tracker``).
    """

    LEAVES = "leaves"
    TEMPLATE = "template"

    def __init__(self, forward: Callable[..., Any], metadata: dict[str, Any]):
        self.forward = forward
        self.metadata = metadata
        self._module = None

    # MLflow stores wrapper source; keep imports local to avoid pickling modules.
    def load_context(self, context) -> None:
        import cloudpickle
        import equinox as eqx

        template = cloudpickle.loads(
            Path(context.artifacts[self.TEMPLATE]).read_bytes()
        )
        self._module = eqx.tree_deserialise_leaves(
            context.artifacts[self.LEAVES], template
        )

    # no type hints: MLflow would then validate inputs against them (numpy -> list[Any] fails)
    def predict(self, context, model_input, params=None):
        import numpy as np

        module = self._module
        if module is None:
            self.load_context(context)
        array = model_input.to_numpy() if hasattr(model_input, "to_numpy") else np.asarray(model_input)
        if array.ndim == 1:
            array = array[None, :]
        out = np.asarray(self.forward(module, array), dtype=np.float64)
        return out.reshape(len(array), -1)


def load_equinox_model(model_uri: str, like: Any) -> Any:
    """Download a logged pyfunc model and restore its Equinox leaves into ``like``.

    ``like`` is an un-initialised module of the same structure (an ``eqx.Module``
    instance with placeholder arrays of the right shapes).  This path does not
    depend on MLflow ``predict`` and is handy for evaluation scripts.
    """
    import equinox as eqx
    import mlflow

    configure()
    local = Path(mlflow.artifacts.download_artifacts(model_uri,
                                                   dst_path=tempfile.mkdtemp()))
    candidates = sorted(local.rglob("leaves*")) or sorted(local.rglob("*.eqx"))
    if not candidates:
        raise FileNotFoundError(f"no Equinox leaves artifact inside {local}")
    return eqx.tree_deserialise_leaves(str(candidates[0]), like)


# --------------------------------------------------------------------------- #
# Run context
# --------------------------------------------------------------------------- #
@contextmanager
def tracked_run(run_name: Optional[str] = None,
                experiment: str = DEFAULT_EXPERIMENT,
                tags: Optional[Mapping[str, Any]] = None,
                nested: bool = False,
                enabled: Optional[bool] = None,
                run_id: Optional[str] = None,
                log_system_metrics: Optional[bool] = None,
                async_metrics: bool = False) -> Iterable[Tracker]:
    """``with tracked_run(...) as tr:`` — starts a run and yields a Tracker.

    Set ``MLFLOW_DISABLED=1`` (or ``enabled=False``) to make it a no-op, which
    keeps unit tests and CI free of network calls.
    """
    active = (not _disabled()) if enabled is None else enabled
    if not active:
        yield Tracker(run=None, enabled=False)
        return

    import mlflow

    assert_server()
    ensure_experiment(experiment)
    base_tags = git_context()
    base_tags.update({
        "host": socket.gethostname(),
        "tracking_uri": tracking_uri(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    base_tags.update({k: _sanitize_param(v) for k, v in (tags or {}).items()})

    previous = mlflow.active_run()
    with mlflow.start_run(run_name=run_name, experiment_id=ensure_experiment(experiment),
                          tags=base_tags, nested=nested, run_id=run_id,
                          log_system_metrics=log_system_metrics) as run:
        tracker = Tracker(run)
        if async_metrics:
            from .async_metrics import AsyncMetrics
            tracker._async_metrics = AsyncMetrics(tracker.mlflow_client(), tracker.run_id)
        try:
            yield tracker
        finally:
            if tracker._async_metrics is not None:
                tracker._async_metrics.close()
    del previous


# importing the module is enough for a bare `mlflow.pyfunc.load_model(...)` to work
configure()
