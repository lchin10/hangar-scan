"""Score a point cloud against the ground-truth object mesh (judge-side only).

Coverage: sample the object surface uniformly by area. A sample is covered when an
accepted cloud point lies within the threshold. Accepted = within 100 mm of the surface.
RMS: point-to-surface distance over all accepted points.

Usage: python -m eval.score CLOUD.ply [--object data/b787_10.stl]
"""
import argparse

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

from cloud_io import read_ply

ACCEPT_M = 0.100
THRESHOLDS_M = (0.003, 0.100)


def score(cloud_path, object_path, n_samples=1_000_000, seed=0):
    mesh = trimesh.load(object_path)
    ply = read_ply(cloud_path)
    verts = np.column_stack([ply["x"], ply["y"], ply["z"]]).astype(np.float32)
    sensors = ply["sensor"] if "sensor" in ply.dtype.names else None

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                  o3d.utility.Vector3iVector(mesh.faces))))
    dist = scene.compute_distance(o3d.core.Tensor(verts)).numpy()
    accepted = dist <= ACCEPT_M

    samples, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=seed)

    def coverage(mask):
        if not mask.any():
            return {t: 0.0 for t in THRESHOLDS_M}
        d, _ = cKDTree(verts[mask]).query(samples, distance_upper_bound=max(THRESHOLDS_M))
        return {t: float((d <= t).mean()) for t in THRESHOLDS_M}

    result = {
        "points": len(verts),
        "accepted": int(accepted.sum()),
        "rms_mm": float(np.sqrt((dist[accepted] ** 2).mean()) * 1000) if accepted.any() else None,
        "coverage": coverage(accepted),
        "area_m2": float(mesh.area),
    }
    if sensors is not None:
        result["coverage_by_sensor"] = {int(s): coverage(accepted & (sensors == s)) for s in np.unique(sensors)}
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cloud")
    ap.add_argument("--object", default="data/b787_10.stl")
    args = ap.parse_args()
    r = score(args.cloud, args.object)
    print(f"points {r['points']:,}  accepted (<=100 mm) {r['accepted']:,}  RMS {'n/a' if r['rms_mm'] is None else round(r['rms_mm'], 1)} mm  area {r['area_m2']:.0f} m2")
    for t, c in r["coverage"].items():
        print(f"coverage @{t * 1000:.0f} mm: {c * 100:.2f}%")
    for s, cov in r.get("coverage_by_sensor", {}).items():
        print(f"  sensor {s}: " + "  ".join(f"@{t * 1000:.0f} mm {c * 100:.2f}%" for t, c in cov.items()))
