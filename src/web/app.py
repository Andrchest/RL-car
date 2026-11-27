"""FastAPI backend for the browser simulator.

The server owns the simulation (JAX); the browser is a thin client that sends two
floats per frame and draws the returned telemetry on a ``<canvas>``.  No physics
is implemented in JavaScript.

Run it with::

    uvicorn web.app:app --app-dir src --reload

or via the bundled script::

    python scripts/run_simulation.py --serve
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from env.maps.generator import MapGenerationError, generate_map
from env.maps.presets import ARENA_SHAPES, preset_summary
from env.maps.schema import MapSchemaError, MapSpec
from env.maps.serialization import from_dict, load_map
from env.maps.validation import validate_map
from env.rewards import REWARD_MODES
from env.robotaxi import DONE_RUNNING, RobotaxiParams
from env.sensors.observations import NUM_LIDAR_RAYS, OBSERVATION_SIZE
from env.vehicle.params import VehicleParams

from .sessions import DONE_REASON_NAMES, SessionRegistry, SimSession, map_payload

STATIC_DIR = Path(__file__).parent / "static"
EXAMPLES_DIR = Path(__file__).parents[2] / "examples" / "maps"

app = FastAPI(title="Robotaxi simulator",
              description="JAX vehicle dynamics with a browser front end",
              version="1.0.0")

registry = SessionRegistry()

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #
class GenerateRequest(BaseModel):
    level: int = Field(0, ge=0, le=4)
    seed: int = Field(0, ge=0)
    overrides: Dict[str, Any] = Field(default_factory=dict)
    with_validation: bool = True


class MapRequest(BaseModel):
    map: Dict[str, Any]


class SessionRequest(BaseModel):
    map: Optional[Dict[str, Any]] = None
    level: int = Field(0, ge=0, le=4)
    seed: int = Field(0, ge=0)
    reward_mode: str = "stage1"
    initial_speed: float = Field(0.0, ge=0.0, le=15.0)


class StepRequest(BaseModel):
    throttle: float = Field(0.0, ge=-1.0, le=1.0)
    steering: float = Field(0.0, ge=-1.0, le=1.0)


class RewardModeRequest(BaseModel):
    mode: str


class InitialSpeedRequest(BaseModel):
    speed: float = Field(0.0, ge=0.0, le=15.0)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _parse_map(payload: Dict[str, Any]) -> MapSpec:
    try:
        return from_dict(payload)
    except MapSchemaError as exc:  # invalid JSON maps are a client error
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _spec_from_generate(level: int, seed: int, overrides: Dict[str, Any]) -> MapSpec:
    try:
        return generate_map(seed=seed, difficulty=level, **overrides)
    except (MapGenerationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _get_session(session_id: str) -> SimSession:
    try:
        return registry.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404,
                            detail=f"unknown session {session_id!r}") from exc


def _session_bundle(session: SimSession) -> Dict[str, Any]:
    return {
        "session_id": session.session_id,
        "map": session.map_payload(),
        "validation": validate_map(session.spec).to_dict(),
        "state": session.snapshot(),
        "reward_mode": session.reward_mode,
    }


# --------------------------------------------------------------------------- #
# Static frontend
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=500, detail="frontend assets are missing")
    return FileResponse(index_file)


@app.get("/health", include_in_schema=False)
def health() -> Dict[str, Any]:
    return {"status": "ok", "sessions": len(registry.ids())}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@app.get("/api/config")
def config() -> Dict[str, Any]:
    """Everything the UI needs to build its controls."""
    vehicle = VehicleParams()
    params = RobotaxiParams()
    return {
        "schema_version": 1,
        "presets": preset_summary(),
        "arena_shapes": list(ARENA_SHAPES),
        "reward_modes": sorted(REWARD_MODES),
        "done_reasons": DONE_REASON_NAMES,
        "observation": {
            "size": OBSERVATION_SIZE,
            "num_rays": NUM_LIDAR_RAYS,
            "max_range": params.observation.lidar_max_range,
            "layout": [
                {"name": "lidar", "start": 0, "stop": NUM_LIDAR_RAYS},
                {"name": "goal_distance", "start": NUM_LIDAR_RAYS, "stop": NUM_LIDAR_RAYS + 1},
                {"name": "goal_direction", "start": NUM_LIDAR_RAYS + 1,
                 "stop": NUM_LIDAR_RAYS + 3},
                {"name": "body_velocity", "start": NUM_LIDAR_RAYS + 3,
                 "stop": NUM_LIDAR_RAYS + 5},
                {"name": "yaw_rate", "start": NUM_LIDAR_RAYS + 5, "stop": NUM_LIDAR_RAYS + 6},
                {"name": "steering_angle", "start": NUM_LIDAR_RAYS + 6,
                 "stop": NUM_LIDAR_RAYS + 7},
                {"name": "wheel_omega", "start": NUM_LIDAR_RAYS + 7,
                 "stop": OBSERVATION_SIZE},
            ],
        },
        "vehicle": {
            "mass": vehicle.mass, "wheelbase": vehicle.wheelbase,
            "track_width": vehicle.track_width,
            "max_speed": vehicle.max_speed,
            "max_reverse_speed": vehicle.max_reverse_speed,
            "max_steering_angle": vehicle.max_steering_angle,
            # the collision body is the box below (see docs/PHYSICS.md); the
            # renderer draws exactly these dimensions
            "body_length": vehicle.body_length, "body_width": vehicle.body_width,
            "half_length": vehicle.half_length, "half_width": vehicle.half_width,
            "bounding_radius": vehicle.bounding_radius,
            "wheel_radius": vehicle.wheel_radius,
        },
        "timing": {
            "dt": params.dt, "substeps": params.substeps,
            "max_episode_time": params.max_episode_time,
            "max_episode_steps": params.max_episode_steps,
        },
    }


# --------------------------------------------------------------------------- #
# Maps
# --------------------------------------------------------------------------- #
@app.post("/api/maps/generate")
def generate(request: GenerateRequest) -> Dict[str, Any]:
    spec = _spec_from_generate(request.level, request.seed, request.overrides)
    body: Dict[str, Any] = {"map": map_payload(spec)}
    if request.with_validation:
        body["validation"] = validate_map(spec).to_dict()
    return body


@app.post("/api/maps/validate")
def validate(request: MapRequest) -> Dict[str, Any]:
    return validate_map(_parse_map(request.map)).to_dict()


@app.get("/api/maps/examples")
def examples() -> Dict[str, Any]:
    names: List[str] = sorted(p.stem for p in EXAMPLES_DIR.glob("*.json"))
    return {"examples": names, "directory": "examples/maps"}


@app.get("/api/maps/examples/{name}")
def example(name: str) -> Dict[str, Any]:
    if not name.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="invalid example name")
    path = EXAMPLES_DIR / f"{name}.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"no example named {name!r}")
    try:
        spec = load_map(path)
    except MapSchemaError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"map": map_payload(spec), "validation": validate_map(spec).to_dict(),
            "name": name}


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
@app.post("/api/sessions")
def create_session(request: SessionRequest) -> Dict[str, Any]:
    if request.reward_mode not in REWARD_MODES:
        raise HTTPException(status_code=400,
                            detail=f"unknown reward mode {request.reward_mode!r}")
    spec = (_parse_map(request.map) if request.map is not None
            else _spec_from_generate(request.level, request.seed, {}))
    session = registry.create(spec, reward_mode=request.reward_mode,
                              initial_speed=request.initial_speed)
    return _session_bundle(session)


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> Dict[str, Any]:
    return _get_session(session_id).snapshot()


@app.post("/api/sessions/{session_id}/step")
def step(session_id: str, request: StepRequest) -> Dict[str, Any]:
    return _get_session(session_id).step(request.throttle, request.steering)


@app.post("/api/sessions/{session_id}/reset")
def reset(session_id: str) -> Dict[str, Any]:
    return _get_session(session_id).reset()


@app.post("/api/sessions/{session_id}/map")
def set_map(session_id: str, request: MapRequest) -> Dict[str, Any]:
    session = _get_session(session_id)
    session.set_map(_parse_map(request.map))
    return _session_bundle(session)


@app.post("/api/sessions/{session_id}/generate")
def regenerate(session_id: str, request: GenerateRequest) -> Dict[str, Any]:
    session = _get_session(session_id)
    session.set_map(_spec_from_generate(request.level, request.seed,
                                        request.overrides))
    return _session_bundle(session)


@app.post("/api/sessions/{session_id}/reward-mode")
def set_reward_mode(session_id: str, request: RewardModeRequest) -> Dict[str, Any]:
    if request.mode not in REWARD_MODES:
        raise HTTPException(status_code=400,
                            detail=f"unknown reward mode {request.mode!r}")
    session = _get_session(session_id)
    session.set_reward_mode(request.mode)
    return {"reward_mode": session.reward_mode, "state": session.snapshot()}


@app.post("/api/sessions/{session_id}/initial-speed")
def set_initial_speed(session_id: str, request: InitialSpeedRequest) -> Dict[str, Any]:
    session = _get_session(session_id)
    session.set_initial_speed(request.speed)
    return {"state": session.snapshot()}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> Dict[str, Any]:
    if not registry.drop(session_id):
        raise HTTPException(status_code=404,
                            detail=f"unknown session {session_id!r}")
    return {"deleted": session_id}


# --------------------------------------------------------------------------- #
# WebSocket: one message = one simulation frame
# --------------------------------------------------------------------------- #
@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    try:
        session = registry.get(session_id)
    except KeyError:
        await websocket.send_json({"type": "error",
                                   "message": f"unknown session {session_id!r}"})
        await websocket.close()
        return

    await websocket.send_json({"type": "state", "state": session.snapshot()})
    stream_task = None
    control = {"throttle": 0.0, "steering": 0.0, "speed": 1.0}

    async def stream_manual():
        previous = time.monotonic()
        accumulated = 0.0
        while True:
            await asyncio.sleep(1 / 30)
            now = time.monotonic()
            accumulated += min(now - previous, 0.25) * control["speed"] * 60
            previous = now
            count = min(16, int(accumulated))
            if count < 1:
                continue
            accumulated -= count
            payload = await run_in_threadpool(session.step, control["throttle"], control["steering"], count)
            await websocket.send_json({"type": "state", "state": payload})
            if payload["done"]:
                return

    async def stop_stream():
        nonlocal stream_task
        if stream_task is not None:
            stream_task.cancel()
            with suppress(asyncio.CancelledError):
                await stream_task
            stream_task = None

    try:
        while True:
            message = await websocket.receive_json()
            kind = message.get("type", "step")
            try:
                if kind == "manual_control":
                    throttle = float(message.get("throttle", 0.0))
                    steering = float(message.get("steering", 0.0))
                    speed = float(message.get("speed", 1.0))
                    if not (-1 <= throttle <= 1 and -1 <= steering <= 1 and 0.25 <= speed <= 2):
                        raise ValueError("invalid manual control")
                    control.update(throttle=throttle, steering=steering, speed=speed)
                    if message.get("running"):
                        if stream_task is None or stream_task.done():
                            stream_task = asyncio.create_task(stream_manual())
                    else:
                        await stop_stream()
                        await websocket.send_json({"type": "manual_stopped"})
                elif kind == "step":
                    payload = await run_in_threadpool(
                        session.step, float(message.get("throttle", 0.0)),
                        float(message.get("steering", 0.0)),
                        int(message.get("count", 1)))
                    await websocket.send_json({"type": "state", "state": payload})
                elif kind == "reset":
                    await websocket.send_json(
                        {"type": "state",
                         "state": await run_in_threadpool(session.reset)})
                elif kind == "generate":
                    spec = _spec_from_generate(int(message.get("level", 0)),
                                               int(message.get("seed", 0)),
                                               dict(message.get("overrides") or {}))
                    session.set_map(spec)
                    await websocket.send_json({
                        "type": "map", "map": session.map_payload(),
                        "validation": validate_map(spec).to_dict(),
                        "state": session.snapshot()})
                elif kind == "map":
                    spec = _parse_map(dict(message["map"]))
                    session.set_map(spec)
                    await websocket.send_json({
                        "type": "map", "map": session.map_payload(),
                        "validation": validate_map(spec).to_dict(),
                        "state": session.snapshot()})
                elif kind == "reward_mode":
                    session.set_reward_mode(str(message["mode"]))
                    await websocket.send_json({"type": "state",
                                               "state": session.snapshot()})
                elif kind == "ping":
                    await websocket.send_json({"type": "pong"})
                else:
                    await websocket.send_json({"type": "error",
                                               "message": f"unknown message {kind!r}"})
            except HTTPException as exc:
                await websocket.send_json({"type": "error",
                                           "message": str(exc.detail)})
            except (MapSchemaError, MapGenerationError, ValueError, KeyError) as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})
    except WebSocketDisconnect:
        return
    finally:
        await stop_stream()


@app.exception_handler(MapSchemaError)
async def map_schema_error_handler(_request, exc: MapSchemaError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})
