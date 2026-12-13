"""The judges' path: send an STL to the running web app, get the stitched .ply back."""
import base64
import json
import os
import re
import threading
import time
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


def scan(client, file):
    """Start a run, then wait for its results, as the page does."""
    return client.predict(client.predict(file, api_name="/start"), api_name="/results")


def replay_data(frame):
    """Points (metres), their times (seconds) and the robots packed into the replay page the visitor sees."""
    data = json.loads(re.search(r'id="data">(.*?)</script>', unescape(frame), re.S)[1])
    points = np.frombuffer(base64.b64decode(data["points"]), "<i2").reshape(-1, 3) * data["step"]
    return points, np.frombuffer(base64.b64decode(data["when"]), "<f4"), data["robots"], data["growth"]


def test_upload_returns_cloud_of_the_object_only(client, tmp_path):
    centre = np.array([12.0, -9.0, 0.5])
    text, ply, log, units, replay = scan(client, box(tmp_path / "part.stl", (1, 1, 1), centre))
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
    shown, when, robots, growth = replay_data(replay)
    assert 1000 < len(shown) <= 200_000
    assert np.linalg.norm(shown - centre, axis=1).max() < 1.5
    assert when.min() >= 0 and when.max() > 10 and (np.diff(when) >= 0).all()   # robots still scan after the first look; the viewer relies on scan order
    assert growth[0] == [0, 0, 0] and growth[-1][2] == len(points)   # the counts under the replay end on the real result
    assert growth[-1][1] == pytest.approx(run_log["score"]["coverage"]["0.1"], abs=1e-4)
    assert all(a[1] <= b[1] + 0.005 and a[2] <= b[2] for a, b in zip(growth, growth[1:]))
    assert [r["name"] for r in robots] == ["husky_1", "husky_2"] and all(r["track"] and len(r["plan"]) > 1 for r in robots)


def test_part_too_small_to_see_gives_empty_cloud(client, tmp_path):
    text, ply, _, _, replay = scan(client, box(tmp_path / "tiny.stl", (0.05,) * 3, (0, 0, 0.025)))
    assert "No object found" in text
    assert len(read_ply(ply)) == 0
    assert len(replay_data(replay)[0]) == 0 and replay_data(replay)[3][-1][1:] == [0, 0]


def fake_mission(stl, out):
    """Stands in for a scan: takes a moment, then 'finds' as many points as the file has triangles."""
    time.sleep(1)
    return len(trimesh.load(stl).faces)


def test_run_survives_a_closed_page_and_each_link_shows_its_own_run(client, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "mission", fake_mission)
    monkeypatch.setattr(app, "results", lambda found, out: [str(found), None, None, None, out])
    ball = trimesh.creation.icosphere()
    ball.export(tmp_path / "ball.stl")
    visitor = Client(client.src, verbose=False)
    first = visitor.predict(box(tmp_path / "box.stl", (1, 1, 1), (0, 0, 1)), api_name="/start")
    second = visitor.predict(handle_file(str(tmp_path / "ball.stl")), api_name="/start")   # waits behind the first
    visitor.submit(first, api_name="/results")
    visitor.close()
    later = Client(client.src, verbose=False)
    assert later.predict(second, api_name="/results")[0] == str(len(ball.faces))
    assert later.predict(first, api_name="/results")[0] == "12" == later.predict(first, api_name="/results")[0]   # opens twice
    assert len(first) >= 20 and first != second


@pytest.mark.parametrize("run_id", ["nobody", "../../etc/passwd", "x" * 5000])
def test_unknown_link_is_rejected(client, run_id):
    with pytest.raises(Exception, match="no longer on the server"):
        client.predict(run_id, api_name="/results")


def test_waiting_runs_are_limited_and_old_results_deleted(client, tmp_path, monkeypatch):
    finish = threading.Event()
    monkeypatch.setattr(app, "mission", lambda stl, out: finish.wait(30))
    monkeypatch.setattr(app, "results", lambda found, out: [str(found), None, None, None, out])
    monkeypatch.setattr(app, "RUNS", {})
    monkeypatch.setattr(app, "MAX_WAITING", 2)
    monkeypatch.setattr(app, "MAX_KEPT", 2)
    part = box(tmp_path / "box.stl", (1, 1, 1), (0, 0, 1))
    ids = [client.predict(part, api_name="/start") for _ in range(2)]
    with pytest.raises(Exception, match="Too many scans"):
        client.predict(part, api_name="/start")
    finish.set()
    folder = [client.predict(i, api_name="/results")[4] for i in ids][0]
    assert os.path.isdir(folder)
    client.predict(part, api_name="/start")
    assert not os.path.exists(folder)
    with pytest.raises(Exception, match="no longer on the server"):
        client.predict(ids[0], api_name="/results")


@pytest.mark.parametrize("size, centre", [((500, 500, 500), (0, 0, 250)), ((1, 1, 1), (300, 0, 0.5))])
def test_object_outside_hangar_is_rejected(client, tmp_path, size, centre):   # first case: 0.5 m part in mm
    with pytest.raises(Exception, match="not inside the hangar"):
        scan(client, box(tmp_path / "part.stl", size, centre))


def test_junk_and_missing_upload_are_rejected(client, tmp_path):
    junk = tmp_path / "junk.stl"
    junk.write_bytes(b"not a mesh")
    with pytest.raises(Exception, match="no triangles"):
        scan(client, handle_file(str(junk)))
    with pytest.raises(Exception, match="Choose an STL file"):
        scan(client, None)


def test_other_file_types_are_rejected(client, tmp_path):
    other = tmp_path / "notes.txt"
    other.write_text("hello")
    with pytest.raises(Exception, match="(?i)invalid file type|stl"):
        scan(client, handle_file(str(other)))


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
