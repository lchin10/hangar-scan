"""The hangar's shape, shared by all sides: the only mesh the pipeline may read (Rule 07).

GMR's STL shows the bridge crane parked at x = -12 m. Our crane drives, so its faces are split off here and can be moved.
"""
import numpy as np
import open3d as o3d
import trimesh

BRIDGE_X = -12.0   # where the STL shows the middle of the bridge
PARKED = np.array([[0.0, BRIDGE_X]])   # timetable of a bridge that never moves: rows of time s, x of its middle


def faces(path, inside_only=False):
    """(fixed hangar, crane bridge), both triangles (N, 3, 3). The bridge includes its trolley and hook.
    inside_only: without the outside skin of the 0.5 m thick shell, which nothing inside can see."""
    mesh = trimesh.load(path)
    triangles = mesh.triangles
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    bridge = np.all((low > [BRIDGE_X - 2.1, -35.4, 19.45]) & (high < [BRIDGE_X + 2.1, 35.4, 23.5]), axis=1)
    fixed = ~bridge
    if inside_only:
        x, y, z = mesh.triangles_center.T
        roof = 31.0 - (31.0 - 24.0) / 36.0 * np.abs(y)   # inner roof surface: 31 m at the ridge, 24 m at the eaves
        fixed &= (np.abs(x) < 40.1) & (np.abs(y) < 36.1) & (z > -0.1) & (z < roof + 0.1)
    return triangles[fixed], triangles[bridge]


def scene_of(*shapes):
    """Open3D scene for ray casting and distances, from sets of triangles (N, 3, 3)."""
    scene = o3d.t.geometry.RaycastingScene()
    for triangles in shapes:
        corners = np.asarray(triangles, np.float32).reshape(-1, 3)
        scene.add_triangles(o3d.core.Tensor(corners), o3d.core.Tensor(np.arange(len(corners), dtype=np.uint32).reshape(-1, 3)))
    return scene


def to_parked(points, seconds, timetable):
    """Moves points as if the bridge still stood at BRIDGE_X, so the parked bridge's shape can be used for any moment.
    seconds: one moment, or one per point."""
    moved = np.array(points, np.float32)
    moved[:, 0] -= np.interp(seconds, timetable[:, 0], timetable[:, 1]) - BRIDGE_X
    return moved
