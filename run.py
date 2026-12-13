"""One mission: simulate the scanners on walls and crane and the driving Huskies, localize them, stitch, score.

The only module that touches both sides. Truth (object mesh, true poses) stays with sim/ and the
error log; the pipeline gets the hangar STL, survey priors and sensor-frame returns only.

python run.py [--object data/b787_10.stl] [--out out] [--layout NAME]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from cloud_io import write_ply
from eval.score import coverage_over_time, score
from hangar import BRIDGE_X, PARKED
from pipeline.crane import bridge_target
from pipeline.explore import Crew
from pipeline.floor_map import FloorMap
from pipeline.localize import HangarMap, refine_pose, transform
from pipeline.merge import has_neighbours, near_limit, merge, object_returns, place_moving, range_sigma
from pipeline.robot_localize import dead_reckon, refine_path
from replay import write_replay
from sim.avia import build_world, check_object, mount_pose, scan, scan_ride
from sim.collisions import check, check_bridge, zone_is_free
from sim.husky import ramp
from sim.robot import Robot

ROOT = Path(__file__).resolve().parent
HANGAR = ROOT / "data" / "Hangar_model.stl"
MAX_PERCEPTION_SENSORS = 20   # Rule 04


def load_config():
    """sensors, system, layouts. The design study's extra scanners and layouts (config/designs.yaml) are merged in."""
    sensors, system, layouts, designs = (yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text(encoding="utf-8"))
                                         for name in ("sensors", "system", "layouts", "designs"))
    return sensors | designs["sensors"], system, layouts | designs["layouts"]


def bridge_drive(target, start_s, cfg):
    """Timetable of the crane bridge, rows (time s, x): parked until start_s, then straight to the target."""
    way = target - BRIDGE_X
    if way == 0:
        return PARKED
    t, metres = ramp(abs(way), cfg["speed_m_s"], cfg["acceleration_m_s2"], 0.5)
    return np.vstack([[0.0, BRIDGE_X], [start_s, BRIDGE_X], np.column_stack([start_s + t, BRIDGE_X + np.sign(way) * metres])])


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


def path_error(estimate, truth):
    """(largest position error mm, largest heading error deg) over a drive. Truth side: logging only."""
    off = estimate[:, 1:4] - truth[:, 1:4]
    return float(np.hypot(off[:, 0], off[:, 1]).max() * 1000), float(np.degrees(np.abs(off[:, 2])).max())


def mm(value):
    return "n/a" if value is None else f"{value:.1f} mm"


def run(object_path, out_dir="out", layout=None, progress=lambda fraction, text: None, replay=True):
    sensors, system, layouts = load_config()
    fixed = system["fixed_scanners"]
    layout = layout or fixed["layout"]
    look_s = fixed["look_s"]
    units = layouts[layout]
    ground = system["ground_robots"]
    lidar = ground["lidar"]
    count = len(units) + len(ground["robots"])
    sensor_count = count + any("crane" in unit for unit in units)          # the crane's own position sensor
    assert sensor_count <= MAX_PERCEPTION_SENSORS, f"{sensor_count} sensors > Rule 04 limit"
    rng = np.random.default_rng(system["seed"])
    t0 = time.perf_counter()

    check_object(object_path, HANGAR)
    world = build_world(HANGAR, object_path)                               # TRUTH side scene
    hangar = HangarMap(HANGAR)                                             # PIPELINE map: hangar only

    floor = FloorMap(hangar, system["planner"])
    parts, log = [], []   # parts: object points of each sensor, with time stamps
    print(f"layout {layout}, {len(units)} units, {look_s} s first look")
    print(f"{'unit':12s} {'returns':>10s} recorded | survey: pos mm  ang deg | after ICP: pos mm  ang deg | map RMS mm  | ICP kept")
    scans, riders = [], []   # riders: the scanners on the crane with their true and estimated poses

    def keep_object(world_points, ranges, spec, seconds):
        return object_returns(hangar, world_points, seconds, ranges, spec, system["merge"]["near_range_m"]["standing"], system["merge"])

    def solid(points):   # without stray returns, which bunch up in front of a scanner and would look like an object to the planner
        merge_cfg = system["merge"]
        return points[has_neighbours(points, merge_cfg["outlier_min_neighbours"], merge_cfg["outlier_radius_m"])] if len(points) else points

    def record(stand, began, seconds):
        """One mounted scanner records. Keeps its object points and returns (those, all points, share of new 10 cm cells)."""
        spec = stand["spec"]
        local = scan(world, stand["true_pose"], spec, int(spec["point_rate_hz"] * seconds), rng)
        if "estimate" not in stand:
            stand["estimate"], stand["info"] = refine_pose(hangar, local, stand["prior"], stand["error"], system["localization"])
        world_points = transform(local, stand["estimate"]).astype(np.float32)
        keep = keep_object(world_points, np.linalg.norm(local, axis=1), spec, began)
        found = world_points[keep]
        sigma = range_sigma(spec, np.linalg.norm(local[keep], axis=1))
        parts.append((found, began + np.flatnonzero(keep) / max(len(local), 1) * seconds, sigma))
        stand["returns"] += len(local)
        cells = set(map(tuple, np.unique(np.floor(solid(found) / 0.1).astype(int), axis=0)))
        new = len(cells - stand["cells"]) / max(len(cells | stand["cells"]), 1)
        stand["cells"] |= cells
        return found, world_points, new

    stands = []   # the mounted scanners
    for i, unit in enumerate(units):
        progress(i / (count + 1), f"Scanner {i + 1} of {len(units)}: scan and find position")
        true_pose = mount_pose(unit)
        error = fixed["survey_error"] | ({"position_m": system["crane"]["position_error_m"]} if "crane" in unit else {})
        stand = {"unit": unit, "spec": sensors[unit.get("sensor", fixed["sensor"])], "true_pose": true_pose, "error": error,
                 "prior": perturb(true_pose, error, rng), "returns": 0, "cells": set()}
        found, world_points, _ = record(stand, 0, look_s)
        floor.add_object(solid(found))
        floor.add_floor(world_points)
        stands.append(stand)
        if "crane" in unit:
            riders.append((unit, stand["spec"], true_pose, stand["estimate"]))

    later, timetable = [], PARKED   # later: (time, object points, floor points) of everything scanned after the first look
    if riders:
        target = bridge_target(*floor.roofs(), [estimate[:3, 3] for *_, estimate in riders], riders[0][1], BRIDGE_X, system["crane"])
        if floor.tall_object_between(min(target, BRIDGE_X) - 3, max(target, BRIDGE_X) + 3, system["crane"]["keep_clear_above_m"]):
            print("the crane stays parked: the object reaches up to its hook or girders")
            target = BRIDGE_X
        timetable = bridge_drive(target, look_s + system["planner"]["plan_time_s"], system["crane"])
        world.timetable = hangar.timetable = timetable
        print(f"crane: x = {BRIDGE_X:.0f} m to {target:.0f} m, done after {timetable[-1, 0]:.0f} s")
    for stand in stands:   # each goes on until it finds nothing new; one that sees no object stops after the first look
        ends = look_s
        limit = timetable[1, 0] if "crane" in stand["unit"] and len(timetable) > 1 else fixed["longest_s"]
        new = 1.0
        while stand["cells"] and new > fixed["new_share"] and ends + fixed["piece_s"] <= limit:
            found, world_points, new = record(stand, ends, fixed["piece_s"])
            ends += fixed["piece_s"]
            later.append((ends, solid(found), world_points))
        scans.append((stand["unit"], stand["spec"], 0, ends))
        info = stand["info"]
        (pos_b, ang_b), (pos_a, ang_a) = (pose_error(stand[k], stand["true_pose"]) for k in ("prior", "estimate"))
        log.append({"name": stand["unit"]["name"], "returns": stand["returns"], "recorded_s": ends, "survey_pos_mm": pos_b, "survey_angle_deg": ang_b,
                    "estimate_pos_mm": pos_a, "estimate_angle_deg": ang_a, **info})
        print(f"{stand['unit']['name']:12s} {stand['returns']:>10,} {ends:6.0f} s | {pos_b:13.1f} {ang_b:8.3f} | {pos_a:16.1f} {ang_a:8.3f} | "
              f"{info['map_rms_before_mm']:5.1f}->{info['map_rms_after_mm']:5.1f} | {info['icp_accepted']}")
    if len(timetable) > 1:
        began, ended = timetable[1, 0], timetable[-1, 0]
        for unit, spec, true_pose, estimate in riders:
            progress(len(units) / (count + 1), "Crane: drive and scan")
            local, seconds = scan_ride(world, true_pose, spec, timetable, system["crane"]["point_rate_hz"], rng)
            # The clamp is rigid: the angle found while parked still holds, only the place moves along with the bridge
            world_points = transform(local, estimate).astype(np.float32)
            world_points[:, 0] += np.interp(seconds, *timetable.T) - BRIDGE_X
            keep = keep_object(world_points, np.linalg.norm(local, axis=1), spec, seconds)
            parts.append((world_points[keep], seconds[keep], range_sigma(spec, np.linalg.norm(local[keep], axis=1))))
            later.append((ended, solid(world_points[keep]), world_points))
            scans.append((unit, spec, began, ended - began))

    done = len(units) / (count + 1)
    progress(done, "Robots: plan routes, drive and scan")
    inside = HangarMap(HANGAR, inside_only=True)
    lidar_spec, parked = sensors[lidar["sensor"]], ground["start_error"]
    # A robot cannot stand where the object stands: it stays out of this scan, and the others work without it
    planner = system["planner"]
    absent = [r["name"] for r in ground["robots"] if not zone_is_free(r["start"], planner["obstacle_margin_m"], planner["band_m"][1], object_path)]
    for name in absent:
        print(f"{name} NOT USED: the object is inside the keep-out zone around its parking spot")
    crew_robots = [Robot(r["name"], r["start"], world, ground, lidar_spec, rng) for r in ground["robots"] if r["name"] not in absent]
    starts = [r.track[0, 1:4] + rng.normal(0, [parked["position_m"], parked["position_m"], np.radians(parked["angle_deg"])])
              for r in crew_robots]
    crew = Crew(crew_robots, starts, floor, hangar, inside, ground, lidar_spec, system)
    for moment, found, seen in later:
        crew.pending.append((moment, lambda found=found, seen=seen: (floor.add_object(found), floor.add_floor(seen))))
    crew.explore(look_s, parked, lambda seconds: progress(done, f"Robots drive and scan: {seconds:.0f} s of the mission"))

    robots, robot_log = [], []
    print(f"{'robot':12s} {'returns':>10s} | odometry only: worst mm  deg | after ICP: worst mm  deg | map RMS mm  | ICP kept")
    for robot, start, unit in zip(crew_robots, starts, crew.robots):
        progress(done, f"Finding the exact path of {robot.name.replace('_', ' ')}")
        robots.append({"name": robot.name, "plan": [p.tolist() for p in unit["plan"]], "track": robot.track})
        # Whole drive at once, more exact than leg by leg: late legs also correct early ones
        local, seconds = np.vstack([d[0] for d in unit["data"]]), np.concatenate([d[1] for d in unit["data"]])
        began = np.cumsum([0] + [d[2][-1, 0] for d in unit["data"]])
        rolled = np.vstack([unit["data"][0][2][:1]] + [d[2][1:] + [t, 0, 0] for d, t in zip(unit["data"], began)])
        path, info = refine_path(inside, local, seconds, rolled, start, parked, ground["odometry_error"], lidar["height_m"],
                                 system["robot_localization"], known=np.vstack([d[3] for d in unit["data"]]))
        world_points = place_moving(local, seconds, path, lidar["height_m"])
        keep = object_returns(hangar, world_points, seconds, np.linalg.norm(local, axis=1), lidar_spec,
                              near_limit(path, seconds, system["merge"]), system["merge"])
        parts.append((world_points[keep], seconds[keep], range_sigma(lidar_spec, np.linalg.norm(local[keep], axis=1))))
        (pos_b, ang_b), (pos_a, ang_a) = path_error(dead_reckon(start, rolled), robot.track), path_error(path, robot.track)
        used = float(robot.track[-1, 0]) / 3600 / ground["battery"]["runtime_h"]
        robot_log.append({"name": robot.name, "returns": len(local), "drive_s": float(robot.track[-1, 0]),
                          "battery_used": used, "recharge_min": used * ground["battery"]["charge_h"] * 60,
                          "odometry_worst_mm": pos_b, "odometry_worst_deg": ang_b, "estimate_worst_mm": pos_a, "estimate_worst_deg": ang_a, **info})
        print(f"{robot.name:12s} {len(local):>10,} | {pos_b:23.0f} {ang_b:4.2f} | {pos_a:19.1f} {ang_a:4.2f} | "
              f"{info['map_rms_before_mm']:5.1f}->{info['map_rms_after_mm']:5.1f} | {info['icp_accepted']}")
    print("Battery (Rule 03): " + ", ".join(f"{r['name']} used {r['battery_used'] * 100:.1f}%, recharge {r['recharge_min']:.1f} min" for r in robot_log))
    scan_time = max(*(start + seconds for _, _, start, seconds in scans), *(float(r["track"][-1, 0]) for r in robots))
    progress(done, "Checking for collisions")
    collisions, closest = check({r.name: r.track for r in crew_robots}, lidar["height_m"], HANGAR, object_path) if crew_robots else ([], {})
    touched, closest["crane"] = check_bridge(timetable, HANGAR, object_path)
    collisions = sorted(collisions + touched, key=lambda c: c["time_s"])
    for c in collisions:
        print(f"COLLISION {c['time_s']:.1f} s: {c['robot']} ({c['part']}) touched {c['touched']} at {c['position']}")
    print(f"{len(collisions)} collisions. Closest approach (m): "
          + ", ".join(f"{robot} to {other} {gap:.2f}" for robot, gaps in closest.items() for other, gap in gaps.items()))

    progress(count / (count + 1), "Merging all scans into one point cloud")
    points, tags, when = merge(parts, system["merge"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_ply(out / "scan.ply", points, tags, "hangar-scan stitched cloud, estimated poses")
    result = score(out / "scan.ply", object_path)
    if replay:
        progress(count / (count + 1), "Preparing the 3D replay")
        growth = coverage_over_time(points, when, object_path, scan_time)
        growth[-1][1] = result["coverage"][0.1]   # end on the score itself, which uses ten times more surface samples
        write_replay(out / "replay.html", HANGAR, scans, timetable, points, when, robots, lidar, lidar_spec, sensors["sick_dl100"]["mount_m"], collisions, growth, absent)
    summary = {"layout": layout, "perception_sensors": sensor_count, "simulated_scan_time_s": scan_time, "crane_moved_m": abs(float(timetable[-1, 1]) - BRIDGE_X), "object_found": len(points) > 0,
               "output_points": len(points),
               "wall_clock_s": time.perf_counter() - t0, "units": log, "robots": robot_log, "robots_not_used": absent, "collisions": collisions, "closest_approach_m": closest, "score": result}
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
    args = ap.parse_args()
    run(args.object, args.out, args.layout)
