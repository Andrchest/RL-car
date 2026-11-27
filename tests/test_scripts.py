"""End-to-end checks for the command line scripts (run as real subprocesses)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"


def run(script: str, *args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args],
        cwd=REPO, capture_output=True, text=True, timeout=timeout,
    )


@pytest.mark.slow
def test_generate_map_script(tmp_path):
    out = tmp_path / "map.json"
    result = run("generate_map.py", "--level", "2", "--seed", "5", "--out", str(out))
    assert result.returncode == 0, result.stderr
    assert out.is_file()
    payload = json.loads(out.read_text())
    assert payload["version"] == 1
    assert payload["difficulty"] == 2
    assert payload["obstacles"]
    assert "valid=True" in result.stdout


@pytest.mark.slow
def test_generate_map_script_rejects_bad_level():
    result = run("generate_map.py", "--level", "9")
    assert result.returncode != 0


@pytest.mark.slow
def test_validate_maps_script_on_examples():
    result = run("validate_maps.py", "examples/maps")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "maps valid" in result.stdout


@pytest.mark.slow
def test_validate_maps_script_flags_a_broken_map(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"version": 1, "arena": {"type": "rectangle"}}))
    result = run("validate_maps.py", str(bad))
    assert result.returncode == 1
    assert "FAIL" in result.stdout or "no" in result.stdout.lower()


@pytest.mark.slow
def test_run_simulation_script(tmp_path):
    summary = tmp_path / "summary.json"
    result = run("run_simulation.py", "--level", "0", "--seed", "0",
                 "--policy", "path", "--json", str(summary))
    assert result.returncode == 0, result.stderr
    assert "goal reached" in result.stdout
    data = json.loads(summary.read_text())
    assert data["steps"] > 0
    assert data["ms_per_step"] > 0
    assert data["max_penetration"] < 1e-3


@pytest.mark.slow
def test_run_simulation_script_with_map_file():
    result = run("run_simulation.py", "--map", "examples/maps/detour.json",
                 "--policy", "path")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "goal reached         True" in result.stdout


@pytest.mark.slow
def test_record_demo_script(tmp_path):
    out = tmp_path / "demo.json"
    result = run("record_demo.py", "--level", "1", "--seed", "0",
                 "--policy", "path", "--out", str(out), "--quiet")
    assert result.returncode == 0, result.stderr
    demo = json.loads(out.read_text())
    assert demo["format"] == "robotaxi-demo"
    assert demo["version"] == 1
    assert demo["dt"] == pytest.approx(1 / 60)
    assert demo["map"]["version"] == 1          # self-contained
    assert 0 < len(demo["frames"]) <= 3600
    for frame in demo["frames"][:5]:
        assert -1.0 <= frame["throttle"] <= 1.0
        assert -1.0 <= frame["steering"] <= 1.0
        assert frame["step"] == demo["frames"].index(frame)


@pytest.mark.slow
def test_benchmark_script(tmp_path):
    out = tmp_path / "bench.json"
    result = run("benchmark.py", "--seeds", "2", "--levels", "0", "1",
                 "--json", str(out), timeout=600)
    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text())
    assert len(payload["rows"]) == 2
    for row in payload["rows"]:
        assert row["maps_generated"] == 2
        assert 0.0 <= row["goal_rate"] <= 1.0
        assert row["max_penetration"] < 1e-3
    assert payload["rows"][0]["goal_rate"] == 1.0


@pytest.mark.slow
def test_example_maps_are_in_the_repository():
    names = {p.stem for p in (REPO / "examples" / "maps").glob("*.json")}
    assert {"straight", "steering", "avoidance", "detour"} <= names
