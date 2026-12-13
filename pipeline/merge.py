"""Merge every unit's returns into one object cloud in the hangar frame (Rule 09).

Steps: place returns with the ESTIMATED pose, drop returns that the hangar map explains or that
are too close to the sensor to trust, drop isolated outliers, average to one point per voxel, drop small
lone clusters, then flatten the noise: move each point onto the plane that its neighbourhood forms.
In every average a precise point (close to its sensor) counts more than a noisy one (far away).
"""
import numpy as np
from scipy.spatial import cKDTree


def range_sigma(spec, r):
    """Range noise of the sensor model in config/sensors.yaml (public spec, not truth)."""
    noise = spec["noise"]
    return noise["range_m"] * np.maximum(1.0, r / noise["range_ref_m"])


def has_neighbours(points, count, radius):
    """True for points with at least `count` others within `radius`. Asks only for the distance to the count-th
    neighbour (k = count + 1, as the nearest "neighbour" is the point itself), so dense areas cost no extra time."""
    tree = cKDTree(points, balanced_tree=False, compact_nodes=False)   # quicker to build, same answers
    distance, _ = tree.query(points, k=[count + 1], distance_upper_bound=radius, workers=-1)
    return np.isfinite(distance[:, 0])   # infinite = no such neighbour within the radius


def cell_numbers(points, size):
    """(number of the cube each point lies in, step in that number to the next cube along x, y, z)."""
    cell = np.floor(points / size).astype(np.int64)
    cell -= cell.min(axis=0) - 1                    # one empty cube on every side, so that neighbours never wrap around
    wide, high = cell.max(axis=0)[1:] + 2
    step = np.array([wide * high, high, 1])
    return cell @ step, step


def voxel_mean(points, tags, when, weight, count, size):
    """One point per occupied voxel: the weighted mean of its returns, tagged with its earliest return's sensor and time.
    weight: 1 / sigma^2 of each point, count: returns behind each point. Both are summed."""
    order = np.argsort(when, kind="stable")
    points, tags, when, weight, count = points[order], tags[order], when[order], weight[order], count[order]
    _, first, inverse = np.unique(cell_numbers(points, size)[0], return_index=True, return_inverse=True)
    total = np.bincount(inverse, weights=weight)
    mean = np.column_stack([np.bincount(inverse, weights=points[:, k] * weight) for k in range(3)]) / total[:, None]
    return mean, tags[first], when[first], total, np.bincount(inverse, weights=count)


def flatten(points, weight, count, cfg):
    """Sensor noise makes a thin skin look like a thick layer. This moves each point straight onto the plane through all
    points of its cube and the 26 cubes around it. Points stay where they are if the neighbourhood is not a flat layer, if
    it is thicker than noise explains (an edge or a thin part seen from both sides), or if the point is more than 3 sigma away."""
    number, step = cell_numbers(points, cfg["plane_cell_m"])
    cubes, inverse = np.unique(number, return_inverse=True)
    middle = points.mean(axis=0)
    p = points - middle
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    # Per cube: sum of weights, of weighted x y z, of weighted products, points and returns. Sums can be added up over cubes.
    columns = [weight, *(weight * p[:, k] for k in range(3)), *(weight * p[:, a] * p[:, b] for a, b in pairs), np.ones(len(p)), count]
    own = np.column_stack([np.bincount(inverse, weights=c) for c in columns])
    total = np.zeros_like(own)
    for shift in np.ndindex(3, 3, 3):
        wanted = cubes + (np.array(shift) - 1) @ step
        at = np.searchsorted(cubes, wanted).clip(0, len(cubes) - 1)
        there = cubes[at] == wanted
        total[there] += own[at[there]]
    centre = total[:, 1:4] / total[:, :1]
    spread = np.empty((len(cubes), 3, 3))           # covariance: its smallest direction is the normal of the plane
    for k, (a, b) in enumerate(pairs):
        spread[:, a, b] = spread[:, b, a] = total[:, 4 + k] / total[:, 0] - centre[:, a] * centre[:, b]
    size, direction = np.linalg.eigh(spread)        # smallest first
    noise = total[:, 11] / total[:, 0]              # sigma^2 of one return here, since weight = 1 / sigma^2
    flat = (total[:, 10] >= cfg["plane_min_points"]) & (size[:, 0] < cfg["plane_max_ratio"] * size[:, 1]) & (size[:, 0] < noise)
    normal = direction[inverse, :, 0]
    off = ((p - centre[inverse]) * normal).sum(axis=1)
    off[~flat[inverse] | (off**2 > 9 * noise[inverse])] = 0
    return points - off[:, None] * normal


def place_moving(local, seconds, trajectory, height):
    """World position of returns from a lidar that drove while it recorded: each return is placed with the robot's
    position and heading at its own moment. trajectory: ESTIMATED rows starting with time s, x m, y m, yaw rad."""
    x, y, yaw = (np.interp(seconds, trajectory[:, 0], trajectory[:, column]) for column in (1, 2, 3))
    cos, sin = np.cos(yaw), np.sin(yaw)
    return np.column_stack([x + cos * local[:, 0] - sin * local[:, 1],
                            y + sin * local[:, 0] + cos * local[:, 1], height + local[:, 2]]).astype(np.float32)


def near_limit(path, seconds, cfg):
    """Shortest range to trust for each return of a robot. path: rows time, x, y, yaw."""
    speed = np.hypot(*np.diff(path[:, 1:3], axis=0).T) / np.maximum(np.diff(path[:, 0]), 1e-6)
    row = np.clip(np.searchsorted(path[:, 0], seconds) - 1, 0, len(speed) - 1)
    return np.where(speed[row] > 0.2, cfg["near_range_m"]["driving"], cfg["near_range_m"]["standing"])


def object_returns(hangar, world, seconds, ranges, spec, near_range, cfg):
    """True for returns that the hangar map does not explain and that are not too close to the sensor to trust.
    seconds: mission time of the returns, which tells where the crane bridge was."""
    clearance = np.maximum(cfg["map_clearance_m"], 3 * range_sigma(spec, ranges))
    return (hangar.distance(world, seconds) > clearance) & (ranges > near_range)


def merge(parts, cfg):
    """parts: one (world points (N, 3), time stamps in s (N,), range noise sigma in m (N,)) per sensor, object returns only.
    Returns (points (M, 3), sensor tags (M,), time first seen in s (M,))."""
    points = np.vstack([p for p, *_ in parts])
    tags = np.concatenate([np.full(len(p), i, np.uint8) for i, (p, *_) in enumerate(parts)])
    when = np.concatenate([t for _, t, _ in parts]).astype(np.float32)
    if len(points) == 0:
        return np.empty((0, 3), np.float32), tags, when
    inliers = has_neighbours(points, cfg["outlier_min_neighbours"], cfg["outlier_radius_m"])
    if not inliers.any():
        return np.empty((0, 3), np.float32), tags[inliers], when[inliers]
    weight = np.concatenate([sigma for *_, sigma in parts])[inliers].astype(float) ** -2
    cloud = voxel_mean(points[inliers].astype(float), tags[inliers], when[inliers], weight, np.ones(len(weight)), cfg["voxel_m"])
    surface = has_neighbours(cloud[0], cfg["cluster_min_neighbours"], cfg["cluster_radius_m"])
    points, tags, when, weight, count = (column[surface] for column in cloud)
    if len(points):
        points, tags, when, *_ = voxel_mean(flatten(points, weight, count, cfg), tags, when, weight, count, cfg["voxel_m"])
    return points.astype(np.float32), tags, when
