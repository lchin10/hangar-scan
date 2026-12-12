"""One mission: simulate the fixed Avias, localize them, stitch, score.

The only module that touches both sides. Truth (object mesh, true poses) stays with sim/ and the
error log; the pipeline gets the hangar STL, survey priors and sensor-frame returns only.

python run.py [--object data/b787_10.stl] [--out out] [--layout NAME] [--dwell S]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from cloud_io import write_ply
from eval.score import score
from pipeline.localize import HangarMap, refine_pose
from pipeline.merge import merge
from replay import write_replay
from sim.avia import build_scene, check_object, mount_pose, scan
from sim.husky import drive

ROOT = Path(__file__).resolve().parent
HANGAR = ROOT / "data" / "Hangar_model.stl"
MAX_PERCEPTION_SENSORS = 20   # Rule 04


def load_config():
    return [yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text(encoding="utf-8"))
            for name in ("sensors", "system", "layouts")]


def perturb(pose, err, rng):
    """Survey estimate of a true pose: Gaussian position and small-rotation error, 1 sigma per axis."""
    noisy = pose.copy()
    noisy[:3, 3] += rng.normal(0, err["position_m"], 3)
    noisy[:3, :3] = Rotation.from_rotvec(rng.normal(0, np.radians(err["angle_deg"]), 3)).as_matrix() @ pose[:3, :3]
    return noisy


def pose_error(estimate, truth):
    """(position error mm, rotation error deg). Truth side: logging only, never fed back."""
    angle = Rotation.from_matrix(estimate[:3, :3].T @ truth[:3, :3]).magnitude()
    return float(np.linalg.norm(estimate[:3, 3] - truth[:3, 3]) * 1000), float(np.degrees(angle))


def mm(value):
    return "n/a" if value is None else f"{value:.1f} mm"


def run(object_path, out_dir="out", layout=None, dwell_s=None, progress=lambda fraction, text: None):
    sensors, system, layouts = load_config()
    fixed = system["fixed_scanners"]
    layout = layout or fixed["layout"]
    dwell_s = dwell_s or fixed["dwell_s"]
    units = layouts[layout]
    assert len(units) <= MAX_PERCEPTION_SENSORS, f"{len(units)} sensors > Rule 04 limit"
    spec = sensors[fixed["sensor"]]
    rng = np.random.default_rng(system["seed"])
    t0 = time.perf_counter()

    check_object(object_path, HANGAR)
    world = build_scene(HANGAR, object_path)                               # TRUTH side scene
    hangar = HangarMap(HANGAR)                                             # PIPELINE map: hangar only

    scans, log = [], []
    print(f"layout {layout}, {len(units)} units, {dwell_s} s dwell")
    print(f"{'unit':12s} {'returns':>10s} | survey: pos mm  ang deg | after ICP: pos mm  ang deg | map RMS mm  | ICP kept")
    for i, unit in enumerate(units):
        progress(i / (len(units) + 1), f"Scanner {i + 1} of {len(units)}: scan and find position")
        true_pose = mount_pose(unit)
        prior = perturb(true_pose, fixed["survey_error"], rng)
        local = scan(world, true_pose, spec, int(spec["point_rate_hz"] * dwell_s), rng)
        estimate, info = refine_pose(hangar, local, prior, fixed["survey_error"], system["localization"])
        scans.append((local, estimate))
        (pos_b, ang_b), (pos_a, ang_a) = pose_error(prior, true_pose), pose_error(estimate, true_pose)
        log.append({"name": unit["name"], "returns": len(local), "survey_pos_mm": pos_b, "survey_angle_deg": ang_b,
                    "estimate_pos_mm": pos_a, "estimate_angle_deg": ang_a, **info})
        print(f"{unit['name']:12s} {len(local):>10,} | {pos_b:13.1f} {ang_b:8.3f} | {pos_a:16.1f} {ang_a:8.3f} | "
              f"{info['map_rms_before_mm']:5.1f}->{info['map_rms_after_mm']:5.1f} | {info['icp_accepted']}")

    progress(len(units) / (len(units) + 1), "Merging all scans into one point cloud")
    points, tags, when = merge(hangar, scans, spec, system["merge"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_ply(out / "scan.ply", points, tags, "hangar-scan stitched cloud, estimated poses")
    ground = system["ground_robots"]
    robots = [{"name": r["name"], "plan": [r["start"][:2], *r["route"]], "track": drive(r["start"], r["route"], ground)}
              for r in ground["robots"]]
    write_replay(out / "replay.html", HANGAR, units, spec, dwell_s, points, when, robots)
    result = score(out / "scan.ply", object_path)
    summary = {"layout": layout, "dwell_s": dwell_s, "simulated_scan_time_s": dwell_s, "object_found": len(points) > 0,
               "output_points": len(points),
               "wall_clock_s": time.perf_counter() - t0, "units": log, "score": result}
    (out / "run_log.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    cov = result["coverage"]
    print(f"wrote {out / 'scan.ply'} ({len(points):,} points)  coverage @100 mm {cov[0.1] * 100:.2f}%  "
          f"@3 mm {cov[0.003] * 100:.2f}%  RMS {mm(result['rms_mm'])}  ({summary['wall_clock_s']:.0f} s wall clock)")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default=str(ROOT / "data" / "b787_10.stl"))
    ap.add_argument("--out", default="out")
    ap.add_argument("--layout", help="key of config/layouts.yaml (default: system.yaml)")
    ap.add_argument("--dwell", type=float, help="override dwell_s (dev only)")
    args = ap.parse_args()
    run(args.object, args.out, args.layout, args.dwell)
