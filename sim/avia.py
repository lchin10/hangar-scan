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

from hangar import BRIDGE_X, PARKED, faces, scene_of, to_parked

CHUNK = 1_000_000

# Catwalk rail mounts, measured from data/Hangar_model.stl: guardrail inner face at |x| = 38.42,
# |y| = 34.42, top rail at deck + 1.1 m. The bracket holds the Avia 0.22 m inboard, 0.25 m above the rail.
RAIL_X, RAIL_Y = 38.2, 34.2
SENSOR_ABOVE_DECK_M = 1.35
DECKS_M = (6.0, 12.0)
# Crane mounts: clamped under the west girder of the bridge (underside at z = 21.49 m, 1.1 m west of the bridge's middle)
GIRDER_X, CRANE_Z = -1.1, 21.4


def mount_position(unit):
    """World position of a mount. On a rail: {wall: N|S|E|W|NE|NW|SE|SW, at: along-wall coord, deck: 6|12}.
    N/S walls run along x (at = x), E/W walls along y (at = y); corners need no `at`.
    On the crane: {crane: [x of the bridge, y]}."""
    if "crane" in unit:
        return np.array([unit["crane"][0] + GIRDER_X, unit["crane"][1], CRANE_Z])
    wall, deck = unit["wall"], unit["deck"]
    assert deck in DECKS_M, f"{unit['name']}: deck must be one of {DECKS_M}"
    x = {"E": RAIL_X, "W": -RAIL_X}
    y = {"N": RAIL_Y, "S": -RAIL_Y}
    px = next((x[c] for c in wall if c in x), unit.get("at"))
    py = next((y[c] for c in wall if c in y), unit.get("at"))
    assert px is not None and py is not None and abs(px) <= RAIL_X and abs(py) <= RAIL_Y, f"{unit['name']}: off the rail"
    return np.array([px, py, deck + SENSOR_ABOVE_DECK_M])


def rail_clamp(unit):
    """Where a wall unit's bracket grips the top rail. None on the crane."""
    if "crane" in unit:
        return None
    outward = [("E" in unit["wall"]) - ("W" in unit["wall"]), ("N" in unit["wall"]) - ("S" in unit["wall"])]
    return (mount_position(unit) + [0.22 * outward[0], 0.22 * outward[1], -0.25]).tolist()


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
    pose[:3, :3] = look_at(pose[:3, 3], unit.get("aim", pose[:3, 3] + [1, 0, 0]))   # no aim: a level 360 deg scanner
    if unit.get("upside_down"):
        pose[:3, :3] = pose[:3, :3] @ np.diag([1, -1, -1])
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


class World:
    """What the beams really hit: the hangar, the object, and the crane bridge wherever it stands at that moment."""

    def __init__(self, fixed, bridge):
        self.fixed, self.bridge, self.timetable = scene_of(fixed), scene_of(bridge), PARKED

    def hit_range(self, rays, seconds):
        """Distance to the first hit of each ray (N, 6), infinite if there is none. seconds: mission time."""
        to_fixed, to_bridge = (scene.cast_rays(o3d.core.Tensor(r))["t_hit"].numpy() for scene, r in
                               ((self.fixed, rays), (self.bridge, to_parked(rays, seconds, self.timetable))))
        return np.minimum(to_fixed, to_bridge)


def build_world(hangar_path, object_path=None):
    fixed, bridge = faces(hangar_path)
    if object_path is not None:
        mesh = load_mesh(object_path)
        fixed = np.vstack([fixed, np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]])
    return World(fixed, bridge)


def directions(az, el):
    """Unit vectors in the sensor frame from azimuth (left +) and elevation (up +), radians."""
    return np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def range_sigma(spec, r):
    noise = spec["noise"]
    return noise["range_m"] * np.maximum(1.0, r / noise["range_ref_m"])


def measure(world, origins, to_world, az, el, seconds, spec, rng):
    """Fire one beam per (az, el), sensor frame, radians. origins: sensor position, one (3,) or one per beam (N, 3).
    to_world: turns sensor-frame directions into world directions. seconds: mission time, one or one per beam.
    Returns (measured points in the sensor frame (M, 3), which beams they came from (N,) bool)."""
    n = len(az)
    sigma_angle = np.radians(spec["noise"]["angle_deg"])
    r_min, r_max = spec["range_m"]["min"], spec["range_m"]["max"]
    beam = directions(az + rng.normal(0, sigma_angle, n), el + rng.normal(0, sigma_angle, n))
    rays = np.hstack([np.broadcast_to(origins, (n, 3)), to_world(beam)]).astype(np.float32)
    t_hit = world.hit_range(rays, seconds)
    keep = (t_hit >= r_min) & (t_hit <= r_max)
    true_range = t_hit[keep]
    measured = true_range + rng.normal(0, 1, len(true_range)) * range_sigma(spec, true_range)
    bad = rng.random(len(true_range)) < spec["noise"]["outlier_fraction"]
    measured[bad] = rng.uniform(r_min, true_range[bad])
    return (directions(az[keep], el[keep]) * measured[:, None]).astype(np.float32), keep


def turn_beams(spec, n, rng):
    """n beam directions (azimuth, elevation in radians) of a spinning scanner: all round, uniform in both angles."""
    az, el = rng.uniform(-np.pi, np.pi, n), np.radians(rng.uniform(spec["fov_deg"]["lowest"], spec["fov_deg"]["highest"], n))
    if "pattern_deg" in spec:   # repeats the same directions every turn, so waiting longer fills no gaps
        step_az, step_el = np.radians([spec["pattern_deg"]["azimuth"], spec["pattern_deg"]["elevation"]])
        az, el = np.round(az / step_az) * step_az, np.round(el / step_el) * step_el
    return az, el


def scan(world, pose, spec, n_rays, rng, seconds=0.0):
    """One dwell of n_rays beams from a sensor that stands at 4x4 `pose`, at mission time `seconds`. Returns (M, 3) float32 sensor-frame points."""
    fov = spec["fov_deg"]
    out = []
    for start in range(0, n_rays, CHUNK):
        n = min(CHUNK, n_rays - start)
        if "lowest" in fov:
            az, el = turn_beams(spec, n, rng)
        else:
            radius, theta = np.sqrt(rng.random(n)), rng.uniform(0, 2 * np.pi, n)   # uniform in unit disk
            az, el = np.radians(fov["horizontal"]) / 2 * radius * np.cos(theta), np.radians(fov["vertical"]) / 2 * radius * np.sin(theta)
        out.append(measure(world, pose[:3, 3], lambda beam: beam @ pose[:3, :3].T, az, el, seconds, spec, rng)[0])
    return np.vstack(out)


def scan_ride(world, pose, spec, timetable, rate, rng):
    """A crane scanner records while the bridge drives. pose: where it is while the bridge is parked; only its place
    changes on the way. rate: points per second to keep. Returns (sensor-frame points (M, 3), mission time of each (M,))."""
    began, ended = timetable[1, 0], timetable[-1, 0]
    seconds = np.arange(began, ended, 1 / rate)
    points, stamps = [], []
    for moments in np.array_split(seconds, len(seconds) // CHUNK + 1):
        origins = np.tile(pose[:3, 3], (len(moments), 1))
        origins[:, 0] += np.interp(moments, *timetable.T) - BRIDGE_X
        local, keep = measure(world, origins, lambda beam: beam @ pose[:3, :3].T, *turn_beams(spec, len(moments), rng), moments, spec, rng)
        points.append(local)
        stamps.append(moments[keep])
    return np.vstack(points), np.concatenate(stamps)
