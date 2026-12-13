"""Collision check with the TRUE shapes and TRUE positions (Rules 11 and 17). Runs after the mission; display and log only.

The robot's real surface (the same product models the replay shows) is covered with points. At every 0.1 s of the drive
each point's distance to the object, the hangar and the other robots is measured. Closer than CONTACT_M is a collision:
the points sit about 4 cm apart, so a smaller limit could miss a thin edge between them.
"""
import base64
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

from hangar import faces, scene_of, to_parked

MODELS = Path(__file__).resolve().parents[1] / "viewer" / "models"
CONTACT_M = 0.03
POINTS = 2500


def robot_surface(lidar_height):
    """(points (N, 3) in the robot frame with z = 0 on the floor, part name of each point)."""
    husky, lidar = (json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8")) for name in ("husky_a300", "livox_mid360"))

    def triangles(part, step):
        return np.frombuffer(base64.b64decode(part["triangles"]), "<i2").reshape(-1, 3, 3) * step

    lift = np.array([0, 0, husky["chassis_height"]])
    groups = {"body": np.vstack([triangles(p, husky["step"]) for p in husky["body"]]) + lift,
              "wheel": np.vstack([triangles(husky["wheel_shapes"][w["side"]], husky["step"]) + w["position"] for w in husky["wheels"]]) + lift,
              "lidar": np.vstack([triangles(p, lidar["step"]) for p in lidar["body"]]) + [0, 0, lidar_height]}
    points, parts = [], []
    for name, shape in groups.items():
        mesh = trimesh.Trimesh(**trimesh.triangles.to_kwargs(shape))
        points.append(trimesh.sample.sample_surface(mesh, POINTS if name != "lidar" else POINTS // 5, seed=0)[0])
        parts += [name] * len(points[-1])
    return np.vstack(points), np.array(parts)


def check(tracks, lidar_height, hangar_path, object_path):
    """tracks: {robot name: true track}. Returns (collisions, closest approach in metres per robot and obstacle).
    A collision: {time_s, end_s, robot, part, touched, position}, one entry per continuous contact."""
    surface, parts = robot_surface(lidar_height)
    hangar, _ = faces(hangar_path)   # the bridge is 19 m up, out of a robot's reach
    obstacles = {"hangar": scene_of(hangar[hangar[:, :, 2].max(axis=1) > 0.01]),   # without the floor the wheels stand on
                 "object": scene_of(trimesh.load(object_path).triangles)}
    end = max(track[-1, 0] for track in tracks.values())
    times = np.arange(0, end + 0.1, 0.1)
    placed = {}
    for name, track in tracks.items():
        x, y, yaw = (np.interp(times, track[:, 0], track[:, c]) for c in (1, 2, 3))
        cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        placed[name] = np.stack([x[:, None] + cos * surface[:, 0] - sin * surface[:, 1],
                                 y[:, None] + sin * surface[:, 0] + cos * surface[:, 1],
                                 np.broadcast_to(surface[:, 2], (len(times), len(surface)))], axis=-1)
    collisions, closest = [], {}

    def log(robot, touched, distance):
        """distance (T, N): every surface point at every time."""
        nearest = distance.argmin(axis=1)
        gap = distance[np.arange(len(times)), nearest]
        closest.setdefault(robot, {})[touched] = float(gap.min())
        touching = np.flatnonzero(gap < CONTACT_M)
        for run in np.split(touching, np.flatnonzero(np.diff(touching) > 1) + 1) if len(touching) else []:
            point = nearest[run[0]]
            collisions.append({"time_s": round(float(times[run[0]]), 1), "end_s": round(float(times[run[-1]]), 1), "robot": robot,
                               "part": str(parts[point]), "touched": touched,
                               "position": placed[robot][run[0], point].round(3).tolist()})

    for robot, points in placed.items():
        for touched, scene in obstacles.items():
            log(robot, touched, scene.compute_distance(o3d.core.Tensor(points.astype(np.float32))).numpy())
        for other in placed:
            if other != robot:
                apart = np.linalg.norm(points.mean(axis=1) - placed[other].mean(axis=1), axis=1)
                distance = np.repeat(np.maximum(apart - 1.4, 0)[:, None], len(surface), axis=1)   # far apart: centre distance is enough
                for i in np.flatnonzero(apart < 3):
                    distance[i] = cKDTree(placed[other][i]).query(points[i])[0]
                log(robot, other, distance)
    return sorted(collisions, key=lambda c: c["time_s"]), closest


def zone_is_free(spot, radius, height, object_path):
    """True if no part of the object is inside the keep-out zone around a parking spot [x, y]: a circle on the floor, up to `height`."""
    steps = np.arange(-radius, radius + 0.05, 0.1)
    grid = np.stack(np.meshgrid(steps, steps, np.arange(0.05, height, 0.1)), axis=-1).reshape(-1, 3)
    grid = grid[np.hypot(grid[:, 0], grid[:, 1]) <= radius] + [spot[0], spot[1], 0]
    gap = scene_of(trimesh.load(object_path).triangles).compute_distance(o3d.core.Tensor(grid.astype(np.float32))).numpy()
    return bool(gap.min() > 0.09)   # half the diagonal of a 0.1 m grid cube


def check_bridge(timetable, hangar_path, object_path):
    """The moving crane against the object. Same results as `check`, with the bridge in the place of the robot.
    The scanners under the girders hang higher than the hook, so the bridge's own shape is enough."""
    mesh = trimesh.load(object_path)
    points = np.vstack([mesh.vertices, trimesh.sample.sample_surface(mesh, 20_000, seed=0)[0]])
    points = points[np.argsort(-points[:, 2])][:20_000]   # the highest ones
    bridge = scene_of(faces(hangar_path)[1])
    gaps = np.array([bridge.compute_distance(o3d.core.Tensor(to_parked(points, t, timetable))).numpy() for t in timetable[:, 0]])
    nearest, gap = gaps.argmin(axis=1), gaps.min(axis=1)
    touching = np.flatnonzero(gap < CONTACT_M)
    collisions = [{"time_s": round(float(timetable[run[0], 0]), 1), "end_s": round(float(timetable[run[-1], 0]), 1), "robot": "crane",
                   "part": "bridge", "touched": "object", "position": points[nearest[run[0]]].round(3).tolist()}
                  for run in (np.split(touching, np.flatnonzero(np.diff(touching) > 1) + 1) if len(touching) else [])]
    return collisions, {"object": float(gap.min())}
