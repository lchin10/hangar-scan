"""Merge every unit's returns into one object cloud in the hangar frame (Rule 09).

Steps: place returns with the ESTIMATED pose, drop returns that the hangar map explains or that
are too close to the sensor to trust, drop isolated outliers, average to one point per voxel, then
drop small lone clusters.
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


def voxel_mean(points, tags, when, size):
    """One point per occupied voxel: the mean of its returns, tagged with its earliest return's sensor and time."""
    order = np.argsort(when, kind="stable")
    points, tags, when = points[order], tags[order], when[order]
    keys = np.floor(points / size).astype(np.int64)
    _, first, inverse, counts = np.unique(keys, axis=0, return_index=True, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    mean = np.column_stack([np.bincount(inverse, weights=points[:, k]) for k in range(3)]) / counts[:, None]
    return mean.astype(np.float32), tags[first], when[first]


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
    """parts: one (world points (N, 3), time stamps in s (N,)) per sensor, object returns only.
    Returns (points (M, 3), sensor tags (M,), time first seen in s (M,))."""
    points = np.vstack([p for p, _ in parts])
    tags = np.concatenate([np.full(len(p), i, np.uint8) for i, (p, _) in enumerate(parts)])
    when = np.concatenate([t for _, t in parts]).astype(np.float32)
    if len(points) == 0:
        return np.empty((0, 3), np.float32), tags, when
    inliers = has_neighbours(points, cfg["outlier_min_neighbours"], cfg["outlier_radius_m"])
    points, tags, when = voxel_mean(points[inliers], tags[inliers], when[inliers], cfg["voxel_m"])
    surface = has_neighbours(points, cfg["cluster_min_neighbours"], cfg["cluster_radius_m"])
    return points[surface], tags[surface], when[surface]
