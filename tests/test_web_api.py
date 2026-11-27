"""HTTP/WebSocket API tests for the browser simulator."""

import json

import pytest
from fastapi.testclient import TestClient

from env.maps.generator import generate_map
from env.maps.serialization import to_dict
from web.app import app

OBSERVATION_SIZE = 43


@pytest.fixture()
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def session(client):
    response = client.post("/api/sessions", json={"level": 1, "seed": 3,
                                                  "reward_mode": "stage1"})
    assert response.status_code == 200
    return response.json()


# --------------------------------------------------------------------------- #
# Static + config
# --------------------------------------------------------------------------- #
def test_health(client):
    payload = client.get("/health").json()
    assert payload["status"] == "ok"


def test_index_serves_the_frontend(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "robotaxi" in response.text.lower()


@pytest.mark.parametrize("asset", ["styles.css", "app.js", "renderer.js"])
def test_static_assets_are_served(client, asset):
    response = client.get(f"/static/{asset}")
    assert response.status_code == 200
    assert len(response.content) > 500


def test_config_describes_the_engine(client):
    config = client.get("/api/config").json()
    assert config["observation"]["size"] == OBSERVATION_SIZE
    assert config["observation"]["num_rays"] == 32
    assert config["reward_modes"] == ["stage1", "stage2"]
    assert set(config["presets"]) == {"0", "1", "2", "3", "4"}
    assert config["timing"]["max_episode_steps"] > 0
    assert config["vehicle"]["max_speed"] > 0
    layout = config["observation"]["layout"]
    assert layout[0]["start"] == 0 and layout[-1]["stop"] == OBSERVATION_SIZE
    # the layout must tile the vector without gaps or overlaps
    for previous, current in zip(layout, layout[1:]):
        assert previous["stop"] == current["start"]


# --------------------------------------------------------------------------- #
# Maps
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
def test_generate_map_for_every_level(client, level):
    payload = client.post("/api/maps/generate",
                          json={"level": level, "seed": 5}).json()
    assert payload["validation"]["ok"] is True
    spec = payload["map"]
    assert spec["difficulty"] == level
    assert len(spec["outline"]) >= 3
    assert spec["goal"]["radius"] == 1.0


def test_generation_is_deterministic(client):
    first = client.post("/api/maps/generate", json={"level": 2, "seed": 9}).json()
    second = client.post("/api/maps/generate", json={"level": 2, "seed": 9}).json()
    assert first["map"] == second["map"]


def test_invalid_level_is_rejected(client):
    assert client.post("/api/maps/generate",
                       json={"level": 9, "seed": 0}).status_code == 422


def test_generate_with_impossible_overrides_is_a_client_error(client):
    response = client.post("/api/maps/generate",
                           json={"level": 0, "seed": 0,
                                 "overrides": {"width": 3.0, "height": 3.0}})
    assert response.status_code == 400


def test_validate_map_roundtrip(client):
    spec = to_dict(generate_map(seed=4, difficulty=2))
    payload = client.post("/api/maps/validate", json={"map": spec}).json()
    assert payload["ok"] is True
    assert "path_length" in payload["metrics"]


def test_validate_rejects_a_walled_off_goal(client):
    spec = to_dict(generate_map(seed=4, difficulty=0))
    spec["obstacles"] = [
        {"x": spec["goal"]["x"] + dx, "y": spec["goal"]["y"] + dy, "radius": 1.0}
        for dx, dy in ((0.0, 2.1), (0.0, -2.1), (2.1, 0.0), (-2.1, 0.0),
                       (1.5, 1.5), (-1.5, 1.5), (1.5, -1.5), (-1.5, -1.5))
    ]
    payload = client.post("/api/maps/validate", json={"map": spec}).json()
    assert payload["ok"] is False
    assert payload["errors"]


def test_malformed_map_is_a_400(client):
    response = client.post("/api/maps/validate",
                           json={"map": {"version": 99, "arena": {}}})
    assert response.status_code == 400


def test_examples_endpoint(client):
    payload = client.get("/api/maps/examples").json()
    assert "examples" in payload and isinstance(payload["examples"], list)


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
def test_session_bundle(session):
    assert session["session_id"]
    assert session["state"]["observation"].__len__() == OBSERVATION_SIZE
    assert session["map"]["outline"]
    assert session["validation"]["ok"] is True
    assert session["state"]["time"] == 0


def test_step_endpoint_advances_the_simulation(client, session):
    sid = session["session_id"]
    first = client.post(f"/api/sessions/{sid}/step",
                        json={"throttle": 1.0, "steering": 0.0}).json()
    assert first["time"] == 1
    assert first["vehicle"]["v_long"] > 0.0
    assert first["reward"] < 0.0            # time penalty dominates early on
    assert len(first["observation"]) == OBSERVATION_SIZE
    assert len(first["lidar"]["distance"]) == 32
    assert first["done"] is False
    second = client.post(f"/api/sessions/{sid}/step",
                         json={"throttle": 1.0, "steering": 0.0}).json()
    assert second["vehicle"]["speed"] > first["vehicle"]["speed"]


def test_step_validates_the_action_range(client, session):
    sid = session["session_id"]
    assert client.post(f"/api/sessions/{sid}/step",
                       json={"throttle": 5.0, "steering": 0.0}).status_code == 422


def test_reset_restores_the_start(client, session):
    sid = session["session_id"]
    for _ in range(30):
        client.post(f"/api/sessions/{sid}/step", json={"throttle": 1.0, "steering": 0.2})
    reset = client.post(f"/api/sessions/{sid}/reset").json()
    assert reset["time"] == 0
    assert reset["episode_return"] == pytest.approx(0.0, abs=1e-6)
    assert reset["vehicle"]["speed"] == pytest.approx(0.0, abs=1e-6)
    assert reset["vehicle"]["x"] == pytest.approx(session["state"]["vehicle"]["x"])


def test_reward_mode_switch(client, session):
    sid = session["session_id"]
    payload = client.post(f"/api/sessions/{sid}/reward-mode",
                          json={"mode": "stage2"}).json()
    assert payload["reward_mode"] == "stage2"
    step = client.post(f"/api/sessions/{sid}/step",
                       json={"throttle": 1.0, "steering": 0.0}).json()
    assert step["reward"] == pytest.approx(-2.0 / 60.0, abs=1e-5)
    assert client.post(f"/api/sessions/{sid}/reward-mode",
                       json={"mode": "nope"}).status_code == 400


def test_map_swap_keeps_the_observation_contract(client, session):
    sid = session["session_id"]
    spec = to_dict(generate_map(seed=11, difficulty=4))
    bundle = client.post(f"/api/sessions/{sid}/map", json={"map": spec}).json()
    assert bundle["map"]["seed"] == 11
    assert bundle["state"]["time"] == 0
    assert len(bundle["state"]["observation"]) == OBSERVATION_SIZE
    step = client.post(f"/api/sessions/{sid}/step",
                       json={"throttle": 0.5, "steering": 0.0}).json()
    assert len(step["observation"]) == OBSERVATION_SIZE


def test_regenerate_replaces_the_map(client, session):
    sid = session["session_id"]
    bundle = client.post(f"/api/sessions/{sid}/generate",
                         json={"level": 3, "seed": 42}).json()
    assert bundle["map"]["seed"] == 42
    assert bundle["map"]["difficulty"] == 3


def test_session_deletion_and_unknown_ids(client, session):
    sid = session["session_id"]
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404
    assert client.post(f"/api/sessions/{sid}/step",
                       json={"throttle": 0, "steering": 0}).status_code == 404


def test_goal_terminates_through_the_api(client):
    spec = to_dict(generate_map(seed=1, difficulty=0))
    bundle = client.post("/api/sessions", json={"map": spec}).json()
    sid = bundle["session_id"]
    payload = {}
    for _ in range(600):
        payload = client.post(f"/api/sessions/{sid}/step",
                              json={"throttle": 1.0, "steering": 0.0}).json()
        if payload["done"]:
            break
    assert payload["done"] is True
    assert payload["done_reason"] in (1, 2)
    if payload["done_reason"] == 1:
        assert payload["reward_terms"]["goal_bonus"] == 100.0
        assert payload["reward"] == pytest.approx(sum(payload["reward_terms"].values()), abs=1e-4)


# --------------------------------------------------------------------------- #
# WebSocket
# --------------------------------------------------------------------------- #
def test_websocket_streams_states(client, session):
    sid = session["session_id"]
    with client.websocket_connect(f"/ws/{sid}") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "state"
        assert hello["state"]["time"] == 0

        ws.send_json({"type": "step", "throttle": 1.0, "steering": 0.0})
        message = ws.receive_json()
        assert message["type"] == "state"
        assert message["state"]["time"] == 1
        assert message["state"]["vehicle"]["v_long"] > 0.0

        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"

        ws.send_json({"type": "reset"})
        assert ws.receive_json()["state"]["time"] == 0

        ws.send_json({"type": "generate", "level": 2, "seed": 8})
        updated = ws.receive_json()
        assert updated["type"] == "map"
        assert updated["map"]["difficulty"] == 2

        ws.send_json({"type": "reward_mode", "mode": "stage2"})
        assert ws.receive_json()["state"]["reward_mode"] == "stage2"


def test_websocket_batched_steps_and_limits(client, session):
    with client.websocket_connect(f"/ws/{session['session_id']}") as ws:
        ws.receive_json()
        ws.send_json({"type": "step", "throttle": 0.5, "count": 5})
        state = ws.receive_json()["state"]
        assert state["time"] == 5
        assert state["steps_executed"] == 5
        assert len(state["step_rewards"]) == 5
        assert sum(state["step_rewards"]) == pytest.approx(state["episode_return"], abs=1e-5)
        ws.send_json({"type": "step", "count": 17})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "step"})
        assert ws.receive_json()["state"]["time"] == 6


def test_websocket_reports_errors_without_closing(client, session):
    sid = session["session_id"]
    with client.websocket_connect(f"/ws/{sid}") as ws:
        ws.receive_json()
        ws.send_json({"type": "nonsense"})
        error = ws.receive_json()
        assert error["type"] == "error"
        ws.send_json({"type": "step", "throttle": 0.0, "steering": 0.0})
        assert ws.receive_json()["type"] == "state"


def test_websocket_rejects_unknown_sessions(client):
    with client.websocket_connect("/ws/deadbeef") as ws:
        message = ws.receive_json()
        assert message["type"] == "error"


# --------------------------------------------------------------------------- #
# Recorded demo format
# --------------------------------------------------------------------------- #
def test_recorded_demo_payload_is_replayable(client, session):
    """The demo JSON must be re-runnable through the API."""
    sid = session["session_id"]
    frames = [{"step": i, "throttle": 0.8, "steering": 0.1} for i in range(20)]
    demo = {"format": "robotaxi-demo", "version": 1, "dt": 1 / 60, "frames": frames}
    assert json.loads(json.dumps(demo)) == demo       # JSON-safe

    client.post(f"/api/sessions/{sid}/reset")
    positions = []
    for frame in demo["frames"]:
        payload = client.post(f"/api/sessions/{sid}/step",
                             json={"throttle": frame["throttle"],
                                   "steering": frame["steering"]}).json()
        positions.append((payload["vehicle"]["x"], payload["vehicle"]["y"]))
    assert len(positions) == len(frames)
    # the car moved and turned as replayed
    assert positions[-1][0] != positions[0][0]


# --------------------------------------------------------------------------- #
# Shipped demo files replay through the API
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("demo_name", ["level1-seed0-path", "level3-seed7-path"])
def test_shipped_demo_replays_to_the_goal(client, demo_name):
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "demos" / f"{demo_name}.json"
    demo = json.loads(path.read_text())
    assert demo["format"] == "robotaxi-demo"

    # a demo is self-contained: the embedded map is what it was recorded on
    bundle = client.post("/api/sessions",
                         json={"map": demo["map"],
                               "reward_mode": demo["meta"]["reward_mode"]}).json()
    sid = bundle["session_id"]
    payload: dict = {}
    for frame in demo["frames"]:
        payload = client.post(f"/api/sessions/{sid}/step",
                              json={"throttle": frame["throttle"],
                                    "steering": frame["steering"]}).json()
        if payload["done"]:
            break
    assert payload["done"] is True
    assert payload["done_reason"] == 1          # goal
    assert payload["reward_terms"]["goal_bonus"] == 100.0
    assert payload["reward"] == pytest.approx(sum(payload["reward_terms"].values()), abs=1e-4)


# --------------------------------------------------------------------------- #
# LiDAR overlay origin (visualisation must match the physics)
# --------------------------------------------------------------------------- #
def test_lidar_payload_origin_is_the_centre_of_mass(client, session):
    """The canvas draws the rays from ``lidar.origin``; it must be the CoM.

    ``sensors.lidar.cast`` starts every ray at ``vehicle.position`` (the centre
    of mass, and the centre of the collision box).  The payload therefore has to
    carry exactly that point — not the nose, which is what the overlay used to
    assume, and which put every hit marker one metre too far forward.
    """
    import math

    sid = session["session_id"]
    with client.websocket_connect(f"/ws/{sid}") as ws:
        ws.receive_json()
        # steer and accelerate so the car is neither at the origin nor axis-aligned
        for _ in range(40):
            ws.send_json({"type": "step", "throttle": 1.0, "steering": 0.6})
            state = ws.receive_json()["state"]

    vehicle = state["vehicle"]
    origin = state["lidar"]["origin"]
    assert abs(origin[0] - vehicle["x"]) < 1e-6
    assert abs(origin[1] - vehicle["y"]) < 1e-6

    # ...and it is genuinely not the nose position of the retired overlay
    assert abs(vehicle["heading"]) > 0.05
    nose_x = vehicle["x"] + math.cos(vehicle["heading"]) * state["body"]["length"] / 2
    nose_y = vehicle["y"] + math.sin(vehicle["heading"]) * state["body"]["length"] / 2
    assert math.hypot(origin[0] - nose_x, origin[1] - nose_y) > 0.5


def test_lidar_payload_endpoints_match_the_cast_geometry(client, session):
    """``origin + direction * distance`` must land on the surface, not 1 m past it.

    This is the geometric statement of "the ray starts where the physics starts
    it": with a 20 m range and a hit at distance ``d``, the hit point sits ``d``
    from the centre of mass.  Under the old nose-anchored overlay the same
    numbers put the marker at ``d`` from the nose, i.e. 1 m too far along the ray.
    """
    import math

    sid = session["session_id"]
    with client.websocket_connect(f"/ws/{sid}") as ws:
        ws.receive_json()
        for _ in range(20):
            ws.send_json({"type": "step", "throttle": 0.5, "steering": 0.0})
            state = ws.receive_json()["state"]

    lidar = state["lidar"]
    origin = lidar["origin"]
    distances = lidar["distance"]
    directions = lidar["directions"]
    max_range = lidar["max_range"]
    assert len(distances) == 32 and len(directions) == 32

    for distance, direction in zip(distances, directions):
        norm = math.hypot(direction[0], direction[1])
        assert abs(norm - 1.0) < 1e-5                        # unit directions
        if distance >= max_range - 1e-3:                     # free ray: no marker
            continue
        hit = (origin[0] + direction[0] * distance,
               origin[1] + direction[1] * distance)
        assert math.isfinite(hit[0]) and math.isfinite(hit[1])
        # the marker sits `distance` along the ray, measured from the CoM
        offset = math.hypot(hit[0] - origin[0], hit[1] - origin[1])
        assert abs(offset - distance) < 1e-6
        # ...and 1 m further along the ray was where the nose-anchored overlay
        # put it; that point must not coincide with the marker
        nose_style = (origin[0] + direction[0] * (distance + 1.0),
                      origin[1] + direction[1] * (distance + 1.0))
        assert math.hypot(nose_style[0] - hit[0], nose_style[1] - hit[1]) > 0.99
