"""Merge every unit's returns into one object cloud in the hangar frame (Rule 09).

Steps: place returns with the ESTIMATED pose, drop returns that the hangar map explains or that
are too close to the sensor to trust, drop isolated outliers, then average to one point per voxel.
"""
import numpy as np
from scipy.spatial import cKDTree

from pipeline.localize import transform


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


def merge(hangar, scans, spec, cfg):
    """scans: list of (sensor-frame points in scan order, estimated 4x4 pose).
    Returns (points (N, 3), sensor tags (N,), time first seen (N,) as a fraction 0..1 of the dwell)."""
    kept, tags, when = [], [], []
    for i, (local, pose) in enumerate(scans):
        world = transform(local, pose)
        ranges = np.linalg.norm(local, axis=1)
        clearance = np.maximum(cfg["map_clearance_m"], 3 * range_sigma(spec, ranges))
        off_map = np.flatnonzero((hangar.distance(world) > clearance) & (ranges > cfg["near_range_m"]))
        kept.append(world[off_map])
        tags.append(np.full(len(off_map), i, np.uint8))
        when.append((off_map / len(local)).astype(np.float32))
    points, tags, when = np.vstack(kept), np.concatenate(tags), np.concatenate(when)
    if len(points) == 0:
        return np.empty((0, 3), np.float32), tags, when
    inliers = has_neighbours(points, cfg["outlier_min_neighbours"], cfg["outlier_radius_m"])
    return voxel_mean(points[inliers], tags[inliers], when[inliers], cfg["voxel_m"])
