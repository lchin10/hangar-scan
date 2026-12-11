"""Merge every unit's returns into one object cloud in the hangar frame (Rule 09).

Steps: place returns with the ESTIMATED pose, drop returns that the hangar map explains,
drop isolated outliers, then average to one point per voxel.
"""
import numpy as np
import open3d as o3d

from pipeline.localize import transform


def range_sigma(spec, r):
    """Range noise of the sensor model in config/sensors.yaml (public spec, not truth)."""
    noise = spec["noise"]
    return noise["range_m"] * np.maximum(1.0, r / noise["range_ref_m"])


def voxel_mean(points, tags, size):
    """One point per occupied voxel: the mean of its returns. Tag = sensor of the voxel's first return."""
    keys = np.floor(points / size).astype(np.int64)
    _, first, inverse, counts = np.unique(keys, axis=0, return_index=True, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    mean = np.column_stack([np.bincount(inverse, weights=points[:, k]) for k in range(3)]) / counts[:, None]
    return mean.astype(np.float32), tags[first]


def merge(hangar, scans, spec, cfg):
    """scans: list of (sensor-frame points, estimated 4x4 pose). Returns (points (N, 3), sensor tags (N,))."""
    kept, tags = [], []
    for i, (local, pose) in enumerate(scans):
        world = transform(local, pose)
        clearance = np.maximum(cfg["map_clearance_m"], 3 * range_sigma(spec, np.linalg.norm(local, axis=1)))
        off_map = hangar.distance(world) > clearance
        kept.append(world[off_map])
        tags.append(np.full(off_map.sum(), i, np.uint8))
    points, tags = np.vstack(kept), np.concatenate(tags)
    if len(points) == 0:
        return np.empty((0, 3), np.float32), tags
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    _, inliers = cloud.remove_radius_outlier(cfg["outlier_min_neighbours"], cfg["outlier_radius_m"])
    return voxel_mean(points[inliers], tags[inliers], cfg["voxel_m"])
