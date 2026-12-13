"""3D replay of a run as one self-contained web page (opens by double click, and inside app.py).

Python packs the geometry into viewer/template.html; the template draws it with three.js.
Display only: shows the output cloud, the hangar map and the scanner mounts. Never feeds the pipeline.
"""
import base64
import json
from pathlib import Path

import numpy as np

from hangar import faces
from sim.avia import mount_pose, rail_clamp

TEMPLATE = Path(__file__).resolve().parent / "viewer" / "template.html"
MAX_POINTS = 200_000   # shown in the browser; the .ply keeps every point
MODELS = TEMPLATE.parent / "models"   # product models, made by the build_*.py tools next to them
STEP_M = 0.002         # coordinates are sent as 16-bit steps of 2 mm


def pack(array, dtype):
    return base64.b64encode(np.asarray(array).astype(dtype).tobytes()).decode()


def write_replay(path, hangar_path, scans, timetable, points, when, robots, lidar, lidar_spec, gauge_at, collisions, growth, absent=()):
    """scans: (unit, spec, start s, duration s) of the mounted scanners, timetable: rows (time s, x of the crane bridge).
    points (N, 3) in metres, when (N,) in seconds. N = 0 shows the empty hangar.
    robots: name, plan [[x, y], ...] and track (rows from sim.husky.drive).
    lidar: the robots' lidar mount (config/system.yaml), lidar_spec: its entry in config/sensors.yaml.
    gauge_at: where the laser that measures the crane bridge's position leaves its sensor.
    collisions: from sim.collisions.check. growth: rows [time s, share covered, points] from eval.score.coverage_over_time.
    absent: names of robots that stayed out, because the object stands on their parking spot."""
    pick = np.random.default_rng(0).permutation(len(points))[:MAX_POINTS]
    pick = pick[np.argsort(when[pick])]   # in scan order, so the viewer draws the first n points at time t
    fixed, bridge = faces(hangar_path, inside_only=True)
    scanners = {}
    for unit, spec, start, seconds in scans:   # a crane scanner has two entries: parked and driving
        entry = scanners.setdefault(unit["name"], {"name": unit["name"], "fov": spec["fov_deg"], "on_crane": "crane" in unit, "scans": [],
                                                   "pose": mount_pose(unit).T.ravel().round(6).tolist(), "rail": rail_clamp(unit)})
        entry["scans"].append([start, start + seconds])
    data = {
        "step": STEP_M, "end_s": max([s + d for _, _, s, d in scans] + [float(r["track"][-1, 0]) for r in robots]),
        # The viewer hides faces that point away from the camera, so without the outside skin we look in through the walls
        "hangar": pack(np.round(fixed / STEP_M), "<i2"),
        "points": pack(np.round(points[pick] / STEP_M), "<i2"),
        "when": pack(when[pick], "<f4"),
        "bridge": pack(np.round(bridge / STEP_M), "<i2"),
        "timetable": np.round(timetable, 3).tolist(),
        "scanners": list(scanners.values()),
        "robots": [{"name": r["name"], "plan": r["plan"], "track": pack(r["track"], "<f4")} for r in robots],
        "collisions": collisions,
        "absent": [name.replace("_", " ") for name in absent],
        "growth": [[round(t, 3), round(share, 4), count] for t, share, count in growth],
        "robot_model": json.loads((MODELS / "husky_a300.json").read_text(encoding="utf-8")),
        "lidar_model": json.loads((MODELS / "livox_mid360.json").read_text(encoding="utf-8")),
        "gauge": {"at": gauge_at, "model": json.loads((MODELS / "sick_dl100.json").read_text(encoding="utf-8"))},
        "avia_model": json.loads((MODELS / "livox_avia.json").read_text(encoding="utf-8")),
        "lidar": {"height": lidar["height_m"], "lowest": lidar_spec["fov_deg"]["lowest"], "highest": lidar_spec["fov_deg"]["highest"]},
    }
    page = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data))
    Path(path).write_text(page, encoding="utf-8")
