"""Highest coverage any lidar design could reach on an object (judge-side only, like eval/score.py).

A spot on the surface is visible if a straight free line leads from it to some place where a lidar could be: inside the
hangar, at least as high as a robot's lidar, at least 1 m away. Hidden spots within 100 mm of a visible one count too,
because the coverage score counts them. So coverage can never be higher than this.

Usage: python -m eval.visible OBJECT.stl [...]
"""
import sys

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

from eval.score import ACCEPT_M
from hangar import scene_of
from run import HANGAR, load_config

NEAREST_M = 1.0


def most_visible(object_path, lowest_m, floor_cut_m, n_samples=20_000, directions=1000):
    """(share of the surface (0 to 1), the same when spots lower than floor_cut_m above the floor give no points).
    lowest_m: height of the lowest lidar. floor_cut_m: below it the merge cannot tell an object from the floor."""
    mesh = trimesh.load(object_path)
    spots, face = trimesh.sample.sample_surface(mesh, n_samples, seed=0)
    scene = scene_of(mesh.triangles, trimesh.load(HANGAR).triangles)
    visible = np.zeros(n_samples, bool)
    normals = mesh.face_normals[face]
    k = np.arange(directions) + 0.5   # evenly spread directions on a sphere (Fibonacci spiral)
    z, turn = 1 - 2 * k / directions, np.pi * (1 + 5 ** 0.5) * k
    for way in np.column_stack([np.sqrt(1 - z**2) * np.cos(turn), np.sqrt(1 - z**2) * np.sin(turn), z]):
        outward = normals @ way
        begin = spots + normals * np.sign(outward)[:, None] * 0.001   # 1 mm off the surface, on the side where the line leaves
        hit = scene.cast_rays(o3d.core.Tensor(np.hstack([begin, np.broadcast_to(way, begin.shape)]).astype(np.float32)))
        free, on_object = hit["t_hit"].numpy(), hit["geometry_ids"].numpy() == 0
        highest = begin[:, 2] + way[2] * (free if way[2] > 0 else NEAREST_M)
        ok = np.isfinite(free) & (free > NEAREST_M) & (highest >= lowest_m)
        if mesh.is_watertight:   # a solid: no lidar stands inside it, also not where several solids overlap
            ok &= (outward > 0) & ~(on_object & (hit["primitive_normals"].numpy() @ way > 0))
        visible |= ok
    return tuple(float((cKDTree(spots[seen]).query(spots)[0] <= ACCEPT_M).mean()) if seen.any() else 0.0
                 for seen in (visible, visible & (spots[:, 2] > floor_cut_m)))


if __name__ == "__main__":
    system = load_config()[1]
    for path in sys.argv[1:]:
        seen, above = most_visible(path, system["ground_robots"]["lidar"]["height_m"], system["merge"]["map_clearance_m"])
        print(f"{path}: at most {seen * 100:.1f}%, without the lowest {system['merge']['map_clearance_m'] * 100:.0f} cm {above * 100:.1f}%", flush=True)
