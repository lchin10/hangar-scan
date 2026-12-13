"""Pose of each fixed scanner: survey prior refined by ICP onto the hangar map (Rule 08).

The pipeline never sees a true pose. It gets the survey estimate (and the survey's stated
uncertainty) plus the unit's own returns in the sensor frame. The hangar STL, the one mesh it may
read, is the map.

Why orientation only: the survey measures position to ~3 mm (total station on prisms), better
than ICP can with 3-15 cm range noise. Orientation is the weak part (~0.3 deg from prisms 0.3 m
apart), and 0.3 deg moves a point 26 cm at 50 m. Full 6-DoF ICP also slid hundreds of mm along x
for units whose view of the end walls the object blocks: the floor, long walls and roof do not
pin x. So ICP solves the 3 rotation angles about the surveyed sensor position.

Step 1, yaw grid search: roll and pitch are pinned by the floor, but yaw relies on vertical
surfaces far away (end walls 50-75 m), cluttered by catwalks and rails. A 0.5 deg yaw error puts
those returns 0.5 m off, and ICP's closest-point matches land on the wrong structure: a local
minimum. So first try yaw offsets over +-3 survey sigma and start ICP from the one with the lowest
capped map distance.

Step 2, rotation-regularised point-to-plane ICP, solved by Gauss-Newton. Each iteration:
  1. place the returns with the current pose; find the closest point q and face normal n on the map
  2. residual r = n . (p - q): how far each return sits off the map surface, along the normal
  3. Tukey weights: returns far off the map (object, outliers) get weight 0
  4. solve for a small rotation w (rad, about the sensor) that minimises
         sum weight (r + J w)^2 / sigma_r^2  +  (c + w)^T P (c + w)
     where J = (p - sensor) x n, c is the rotation already applied since the start pose and
     P = 1 / survey angle sigma^2. The prior holds any axis the hangar geometry cannot pin down.
"""
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from hangar import PARKED, faces, scene_of, to_parked


class HangarMap:
    """The hangar STL as the pipeline knows it: exact distance and closest point on the mesh.
    The crane bridge is no landmark, because it moves. Its place is known from `timetable` (rows of time s, x m; on the
    real crane the laser distance sensor gives it), so its returns are not mistaken for the object.
    inside_only: leave out the outside skin. Needed when a start pose can be off by more than 0.25 m, or points
    near a wall may match its outside face and settle half a metre off."""

    def __init__(self, path, inside_only=False):
        fixed, bridge = faces(path, inside_only)
        self.fixed, self.bridge, self.timetable = scene_of(fixed), scene_of(bridge), PARKED

    def distance(self, points, seconds=None):
        """Distance to the hangar. seconds: when each point was measured; given, the bridge counts too."""
        gap = self.fixed.compute_distance(o3d.core.Tensor(np.asarray(points, np.float32))).numpy()
        if seconds is None or len(points) == 0:
            return gap
        return np.minimum(gap, self.bridge.compute_distance(o3d.core.Tensor(to_parked(points, seconds, self.timetable))).numpy())

    def closest(self, points):
        ans = self.fixed.compute_closest_points(o3d.core.Tensor(np.asarray(points, np.float32)))
        return ans["points"].numpy().astype(np.float64), ans["primitive_normals"].numpy().astype(np.float64)


def transform(points, pose):
    """Sensor-frame points to world with a 4x4 world_from_sensor pose."""
    return points @ pose[:3, :3].T + pose[:3, 3]


def map_rms_mm(hangar, points_world, cap):
    """RMS distance to the map, each distance capped: object points and outliers then weigh the same
    for every pose, so only the fit of the hangar returns changes the value."""
    return float(np.sqrt(np.mean(np.minimum(hangar.distance(points_world), cap) ** 2)) * 1000)


def icp(hangar, source, start, prior_sigma, cfg):
    """Gauss-Newton rotation-only point-to-plane ICP. source: sensor-frame points. Returns 4x4 pose."""
    pose = start.copy()
    prior_info = np.eye(3) * np.radians(prior_sigma["angle_deg"]) ** -2
    correction = np.zeros(3)   # total rotation vector applied so far, relative to the start pose
    for p in cfg["passes"]:
        k = p["tukey_k_m"]
        for _ in range(p["iterations"]):
            world = transform(source, pose)
            q, n = hangar.closest(world)
            r = np.einsum("ij,ij->i", world - q, n)
            w = np.where(np.abs(r) < k, (1 - (r / k) ** 2) ** 2, 0.0) / cfg["residual_sigma_m"] ** 2
            jac = np.cross(world - pose[:3, 3], n)   # dr / d(rotation about the sensor)
            hessian = jac.T @ (w[:, None] * jac) + prior_info
            gradient = jac.T @ (w * r) + prior_info @ correction
            delta = -np.linalg.solve(hessian, gradient)
            pose[:3, :3] = Rotation.from_rotvec(delta).as_matrix() @ pose[:3, :3]
            correction += delta
            if np.abs(delta).max() < 1e-6:   # 0.00006 deg
                break
    return pose


def yaw_search(hangar, source, prior, prior_sigma, cfg):
    """Best start pose among yaw offsets (about world z, at the sensor) of +-3 survey sigma."""
    limit = 3 * prior_sigma["angle_deg"]
    best = None
    for deg in np.arange(-limit, limit + 1e-9, cfg["yaw_step_deg"]):
        pose = prior.copy()
        pose[:3, :3] = Rotation.from_euler("z", deg, degrees=True).as_matrix() @ prior[:3, :3]
        cost = map_rms_mm(hangar, transform(source, pose), cfg["passes"][-1]["tukey_k_m"])
        if best is None or cost < best[0]:
            best = (cost, pose)
    return best[1]


def refine_pose(hangar, local, prior, prior_sigma, cfg):
    """Yaw grid + ICP from the survey prior. Keeps the result only if it lowers the capped map RMS
    on held-out returns; otherwise returns the survey prior."""
    stride = cfg["icp_stride"]
    source = local[::stride].astype(np.float64)
    pose = icp(hangar, source, yaw_search(hangar, source, prior, prior_sigma, cfg), prior_sigma, cfg)
    held_out = local[1::stride]
    before = map_rms_mm(hangar, transform(held_out, prior), cfg["cost_cap_m"])
    after = map_rms_mm(hangar, transform(held_out, pose), cfg["cost_cap_m"])
    accepted = after < before
    info = {"map_rms_before_mm": before, "map_rms_after_mm": after, "icp_accepted": bool(accepted)}
    return (pose if accepted else prior), info
