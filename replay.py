"""3D replay of a run as one self-contained web page (opens by double click, and inside app.py).

Python packs the geometry into viewer/template.html; the template draws it with three.js.
Display only: shows the output cloud, the hangar map and the scanner mounts. Never feeds the pipeline.
"""
import base64
import json
from pathlib import Path

import numpy as np
import trimesh

from sim.avia import mount_pose

TEMPLATE = Path(__file__).resolve().parent / "viewer" / "template.html"
MAX_POINTS = 200_000   # shown in the browser; the .ply keeps every point
ROBOT_MODEL = TEMPLATE.parent / "models" / "husky_a300.json"   # made by build_husky.py next to it
STEP_M = 0.002         # coordinates are sent as 16-bit steps of 2 mm


def pack(array, dtype):
    return base64.b64encode(np.asarray(array).astype(dtype).tobytes()).decode()


def inner_faces(mesh):
    """Hangar triangles without the shell's outer skin. The viewer hides faces that point away from the
    camera, so the walls and roof nearest the viewer vanish and we look inside."""
    x, y, z = mesh.triangles_center.T
    roof = 31.0 - (31.0 - 24.0) / 36.0 * np.abs(y)   # inner roof surface: 31 m at the ridge, 24 m at the eaves
    return mesh.triangles[(np.abs(x) < 40.1) & (np.abs(y) < 36.1) & (z > -0.1) & (z < roof + 0.1)]


def write_replay(path, hangar_path, units, spec, dwell_s, points, when, robots):
    """points (N, 3) in metres, when (N,) as a fraction 0..1 of the dwell. N = 0 shows the empty hangar.
    robots: name, plan [[x, y], ...] and track (rows from sim.husky.drive)."""
    pick = np.random.default_rng(0).permutation(len(points))[:MAX_POINTS]
    pick = pick[np.argsort(when[pick])]   # in scan order, so the viewer draws the first n points at time t
    data = {
        "step": STEP_M, "dwell_s": dwell_s, "end_s": max([dwell_s, *(float(r["track"][-1, 0]) for r in robots)]),
        "fov_deg": [spec["fov_deg"]["horizontal"], spec["fov_deg"]["vertical"]],
        "hangar": pack(np.round(inner_faces(trimesh.load(hangar_path)) / STEP_M), "<i2"),
        "points": pack(np.round(points[pick] / STEP_M), "<i2"),
        "when": pack(when[pick] * dwell_s, "<f4"),
        "scanners": [{"name": u["name"], "pose": mount_pose(u).T.ravel().round(6).tolist()} for u in units],
        "robots": [{"name": r["name"], "plan": r["plan"], "track": pack(r["track"], "<f4")} for r in robots],
        "robot_model": json.loads(ROBOT_MODEL.read_text(encoding="utf-8")),
    }
    page = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data))
    Path(path).write_text(page, encoding="utf-8")
