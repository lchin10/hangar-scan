"""The judges' path: send an STL to the running web app, get the stitched .ply back."""
import base64
import json
import re
from html import unescape

import numpy as np
import pytest
import trimesh
from gradio_client import Client, handle_file

import app
from app import demo
from cloud_io import read_ply
from run import run


@pytest.fixture(scope="module")
def client():
    _, url, _ = demo.launch(prevent_thread_lock=True, quiet=True)
    yield Client(url, verbose=False)
    demo.close()


def box(path, size, centre):
    mesh = trimesh.creation.box(size)
    mesh.apply_translation(centre)
    mesh.export(path)
    return handle_file(str(path))


def replay_data(frame):
    """Points (metres), their times (seconds) and the robots packed into the replay page the visitor sees."""
    data = json.loads(re.search(r'id="data">(.*?)</script>', unescape(frame), re.S)[1])
    points = np.frombuffer(base64.b64decode(data["points"]), "<i2").reshape(-1, 3) * data["step"]
    return points, np.frombuffer(base64.b64decode(data["when"]), "<f4"), data["robots"]


def test_upload_returns_cloud_of_the_object_only(client, tmp_path):
    centre = np.array([12.0, -9.0, 0.5])
    text, ply, log, units, replay = client.predict(box(tmp_path / "part.stl", (1, 1, 1), centre), api_name="/mission")
    cloud = read_ply(ply)
    points = np.column_stack([cloud["x"], cloud["y"], cloud["z"]])
    assert "Surface covered" in text
    assert len(points) > 1000
    assert np.linalg.norm(points - centre, axis=1).max() < 1.5   # no hangar points, no stray outliers
    run_log = json.load(open(log, encoding="utf-8"))
    assert run_log["object_found"] is True and run_log["collisions"] == []
    recorded = {u["name"]: u["recorded_s"] for u in run_log["units"]}
    assert min(recorded.values()) == 4 and max(recorded.values()) < 20   # scanners that see nothing (more) stop
    assert all(0 < r["battery_used"] < 0.01 and r["recharge_min"] > 0 for r in run_log["robots"])
    assert len(units["data"]) == 10   # 6 wall scanners, 2 crane scanners, 2 robots
    shown, when, robots = replay_data(replay)
    assert 1000 < len(shown) <= 200_000
    assert np.linalg.norm(shown - centre, axis=1).max() < 1.5
    assert when.min() >= 0 and when.max() > 10 and (np.diff(when) >= 0).all()   # robots still scan after the first look; the viewer relies on scan order
    assert [r["name"] for r in robots] == ["husky_1", "husky_2"] and all(r["track"] and len(r["plan"]) > 1 for r in robots)


def test_part_too_small_to_see_gives_empty_cloud(client, tmp_path):
    text, ply, _, _, replay = client.predict(box(tmp_path / "tiny.stl", (0.05,) * 3, (0, 0, 0.025)), api_name="/mission")
    assert "No object found" in text
    assert len(read_ply(ply)) == 0
    assert len(replay_data(replay)[0]) == 0


@pytest.mark.parametrize("size, centre", [((500, 500, 500), (0, 0, 250)), ((1, 1, 1), (300, 0, 0.5))])
def test_object_outside_hangar_is_rejected(client, tmp_path, size, centre):   # first case: 0.5 m part in mm
    with pytest.raises(Exception, match="not inside the hangar"):
        client.predict(box(tmp_path / "part.stl", size, centre), api_name="/mission")


def test_junk_and_missing_upload_are_rejected(client, tmp_path):
    junk = tmp_path / "junk.stl"
    junk.write_bytes(b"not a mesh")
    with pytest.raises(Exception, match="no triangles"):
        client.predict(handle_file(str(junk)), api_name="/mission")
    with pytest.raises(Exception, match="Choose an STL file"):
        client.predict(None, api_name="/mission")


def test_other_file_types_are_rejected(client, tmp_path):
    other = tmp_path / "notes.txt"
    other.write_text("hello")
    with pytest.raises(Exception, match="(?i)invalid file type|stl"):
        client.predict(handle_file(str(other)), api_name="/mission")


def test_example_button_shows_the_saved_run(client, tmp_path, monkeypatch):
    part = trimesh.creation.box((1, 1, 1))
    part.apply_translation((12, -9, 0.5))
    part.export(tmp_path / "part.stl")
    summary = run(tmp_path / "part.stl", tmp_path / "example")
    monkeypatch.setattr(app, "EXAMPLE", tmp_path / "example")
    text, ply, log, units, replay = client.predict(api_name="/example")
    assert "Saved run" in text and f"{summary['score']['coverage'][0.1] * 100:.1f}%" in text
    assert len(read_ply(ply)) == summary["output_points"] > 0
    assert json.load(open(log, encoding="utf-8"))["output_points"] == summary["output_points"]
    assert len(units["data"]) == 10 and len(replay_data(replay)[0]) > 0
