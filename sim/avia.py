"""Livox Avia simulator (TRUTH SIDE). Casts rays against the hangar + object meshes.

The sensor reports what a real Avia reports: points in its own frame (x forward, y left, z up).
Noise model, per return (values and reasons in config/sensors.yaml):
  - angle: the beam really leaves at the commanded angle + N(0, angle_sigma) per axis, but the
    sensor reports the commanded angle. So the point lands sideways from the true hit.
  - range: true hit distance + N(0, sigma(r)), sigma(r) = range_m * max(1, r / range_ref_m).
  - outliers: a fraction of returns report a random range between the blind zone and the true hit.
Scan pattern: Avia's non-repetitive rosette fills a near-round FOV. Simulated as directions
uniform inside the FOV ellipse; density grows linearly with dwell time.
"""
from pathlib import Path

import numpy as np
import open3d as o3d

CHUNK = 1_000_000

# Catwalk rail mounts, measured from data/Hangar_model.stl: guardrail inner face at |x| = 38.42,
# |y| = 34.42, top rail at deck + 1.1 m. The bracket holds the Avia 0.22 m inboard, 0.25 m above the rail.
RAIL_X, RAIL_Y = 38.2, 34.2
SENSOR_ABOVE_DECK_M = 1.35
DECKS_M = (6.0, 12.0)


def mount_position(unit):
    """World position of a rail mount. unit: {wall: N|S|E|W|NE|NW|SE|SW, at: along-wall coord, deck: 6|12}.
    N/S walls run along x (at = x), E/W walls along y (at = y); corners need no `at`."""
    wall, deck = unit["wall"], unit["deck"]
    assert deck in DECKS_M, f"{unit['name']}: deck must be one of {DECKS_M}"
    x = {"E": RAIL_X, "W": -RAIL_X}
    y = {"N": RAIL_Y, "S": -RAIL_Y}
    px = next((x[c] for c in wall if c in x), unit.get("at"))
    py = next((y[c] for c in wall if c in y), unit.get("at"))
    assert px is not None and py is not None and abs(px) <= RAIL_X and abs(py) <= RAIL_Y, f"{unit['name']}: off the rail"
    return np.array([px, py, deck + SENSOR_ABOVE_DECK_M])


def look_at(position, target):
    """Rotation matrix world_from_sensor for a sensor at `position` with x axis toward `target`, roll 0."""
    forward = np.asarray(target, float) - np.asarray(position, float)
    forward /= np.linalg.norm(forward)
    left = np.cross([0.0, 0.0, 1.0], forward)
    left /= np.linalg.norm(left)   # ponytail: breaks for straight up/down aim; no mount does that
    return np.column_stack([forward, left, np.cross(forward, left)])


def mount_pose(unit):
    """True 4x4 world_from_sensor pose of a fixed unit, from its layout entry."""
    pose = np.eye(4)
    pose[:3, 3] = mount_position(unit)
    pose[:3, :3] = look_at(pose[:3, 3], unit["aim"])
    return pose


def load_mesh(path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles():   # open3d only warns on a missing or unreadable file
        raise ValueError(f"no triangles in {Path(path).name}")
    return mesh


def check_object(object_path, hangar_path):
    """Reject an object that cannot be in the hangar, usually an STL in millimetres."""
    obj, hangar = (load_mesh(p).get_axis_aligned_bounding_box() for p in (object_path, hangar_path))
    size, centre = obj.get_extent(), obj.get_center()
    fits = np.all(size <= hangar.get_extent())
    inside = np.all(centre >= hangar.min_bound) and np.all(centre <= hangar.max_bound)
    if not (fits and inside):
        raise ValueError("object is not inside the hangar: size {:.1f} x {:.1f} x {:.1f}, centre ({:.1f}, {:.1f}, {:.1f}). "
                         "The STL must be in metres, in the hangar frame.".format(*size, *centre))


def build_scene(*mesh_paths):
    scene = o3d.t.geometry.RaycastingScene()
    for path in mesh_paths:
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(load_mesh(path)))
    return scene


def directions(az, el):
    """Unit vectors in the sensor frame from azimuth (left +) and elevation (up +), radians."""
    return np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def range_sigma(spec, r):
    noise = spec["noise"]
    return noise["range_m"] * np.maximum(1.0, r / noise["range_ref_m"])


def scan(scene, pose, spec, n_rays, rng):
    """One dwell of n_rays beams from a sensor at 4x4 `pose`. Returns (M, 3) float32 sensor-frame points."""
    half_h = np.radians(spec["fov_deg"]["horizontal"]) / 2
    half_v = np.radians(spec["fov_deg"]["vertical"]) / 2
    sigma_angle = np.radians(spec["noise"]["angle_deg"])
    r_min, r_max = spec["range_m"]["min"], spec["range_m"]["max"]
    out = []
    for start in range(0, n_rays, CHUNK):
        n = min(CHUNK, n_rays - start)
        radius, theta = np.sqrt(rng.random(n)), rng.uniform(0, 2 * np.pi, n)   # uniform in unit disk
        az, el = half_h * radius * np.cos(theta), half_v * radius * np.sin(theta)
        beam = directions(az + rng.normal(0, sigma_angle, n), el + rng.normal(0, sigma_angle, n))
        rays = np.hstack([np.broadcast_to(pose[:3, 3], (n, 3)), beam @ pose[:3, :3].T]).astype(np.float32)
        t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        keep = (t_hit >= r_min) & (t_hit <= r_max)
        true_range = t_hit[keep]
        measured = true_range + rng.normal(0, 1, len(true_range)) * range_sigma(spec, true_range)
        bad = rng.random(len(true_range)) < spec["noise"]["outlier_fraction"]
        measured[bad] = rng.uniform(r_min, true_range[bad])
        out.append(directions(az[keep], el[keep]) * measured[:, None])
    return np.vstack(out).astype(np.float32)
