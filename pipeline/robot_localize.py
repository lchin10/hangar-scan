"""Path of a driving robot: wheel and gyro readings corrected by matching lidar points to the hangar map (Rule 08).

The pipeline never sees the true path. It gets the parking spot (roughly known), the robot's odometry (metres rolled
and angle turned per step) and the lidar returns with time stamps.

Step 1, dead reckoning: add up all odometry steps from the parking spot. Smooth, but small errors add up to one to
three metres and one to three degrees at the end of a drive.

Step 2, correction. One unknown pose (x, y, heading) per second of driving, called a knot. Two kinds of "springs"
pull on the knots, and the solver finds the poses that relax all of them together:
  - odometry: two neighbouring knots must be as far apart as the robot measured
  - map: the lidar returns around a knot must lie on the hangar surface (point-to-plane ICP, as in localize.py)
All knots are solved at once, so a wall seen late in the drive also corrects earlier poses. Where the walls say nothing
about one direction, odometry bridges the gap.

The floor is flat and the robot level, so height, roll and pitch are known.
"""
import numpy as np

from pipeline.localize import map_rms_mm
from pipeline.merge import place_moving


def dead_reckon(start, odometry):
    """start: estimated [x m, y m, yaw rad]. Returns rows (N, 4): time s, x, y, yaw."""
    yaw = start[2] + np.cumsum(odometry[:, 2])
    middle = yaw - odometry[:, 2] / 2   # heading halfway through each step
    x = start[0] + np.cumsum(odometry[:, 1] * np.cos(middle))
    y = start[1] + np.cumsum(odometry[:, 1] * np.sin(middle))
    return np.column_stack([odometry[:, 0], x, y, yaw])


def at(path, seconds):
    """Pose rows (M, 3) x, y, yaw of a path at the given times."""
    return np.column_stack([np.interp(seconds, path[:, 0], path[:, column]) for column in (1, 2, 3)])


def rotate(vectors, angle):
    """Turn xy vectors (N, 2) by angles (N,)."""
    cos, sin = np.cos(angle), np.sin(angle)
    return np.column_stack([cos * vectors[:, 0] - sin * vectors[:, 1], sin * vectors[:, 0] + cos * vectors[:, 1]])


def solve_knots(hangar, guess, first, points, owner, start_error, odometry_error, knot_s, passes, cfg):
    """Gauss-Newton over all knots. guess (K, 3): dead-reckoned knot poses, first (K, 3): where
    the search begins. points (N, 3): returns in the frame of
    their knot, owner (N,): which knot. Returns corrected knot poses (K, 3)."""
    count, pose = len(guess), first.copy()
    step, turn = np.diff(guess[:, :2], axis=0), np.diff(guess[:, 2])   # what odometry measured between knots
    metres = np.hypot(*step.T)
    # Stiffness of the odometry springs = 1 / variance of what odometry may get wrong between two knots
    sigma_xy = 0.005 + (odometry_error["wheel_scale"] + odometry_error["wheel_slip"]) * metres \
        + odometry_error["turn_slip_m_rad"] * np.abs(turn)
    sigma_yaw = np.radians(odometry_error["gyro_bias_deg_s"] * knot_s + odometry_error["gyro_noise_deg_sqrt_s"] * np.sqrt(knot_s)) \
        + odometry_error["gyro_scale"] * np.abs(turn)
    spring = np.column_stack([sigma_xy, sigma_xy, sigma_yaw]) ** -2.0
    anchor = np.array([start_error["position_m"], start_error["position_m"], np.radians(start_error["angle_deg"])]) ** -2.0
    k = np.arange(count - 1)

    for settings in passes:
        width = settings["tukey_k_m"]
        for _ in range(settings["iterations"]):
            hessian, gradient = np.zeros((count, 3, count, 3)), np.zeros((count, 3))
            # Map springs: r = distance off the map surface; its slope for x, y and heading
            lever = rotate(points[:, :2], pose[owner, 2])
            world = np.column_stack([lever + pose[owner, :2], points[:, 2]])
            closest, normal = hangar.closest(world)
            r = np.einsum("ij,ij->i", world - closest, normal)
            weight = np.where(np.abs(r) < width, (1 - (r / width) ** 2) ** 2, 0.0) / cfg["residual_sigma_m"] ** 2
            slope = np.column_stack([normal[:, 0], normal[:, 1], lever[:, 0] * normal[:, 1] - lever[:, 1] * normal[:, 0]])
            for i in range(3):
                gradient[:, i] += np.bincount(owner, weight * slope[:, i] * r, count)
                for j in range(3):
                    hessian[np.arange(count), i, np.arange(count), j] += np.bincount(owner, weight * slope[:, i] * slope[:, j], count)
            # Odometry springs: error = where the next knot is - where odometry says it is, seen from this knot
            expected = rotate(step, pose[:-1, 2] - guess[:-1, 2])
            error = np.column_stack([pose[1:, :2] - pose[:-1, :2] - expected, pose[1:, 2] - pose[:-1, 2] - turn])
            back = np.tile(-np.eye(3), (count - 1, 1, 1))            # slope of the error for this knot
            back[:, 0, 2], back[:, 1, 2] = expected[:, 1], -expected[:, 0]
            stiff = back.transpose(0, 2, 1) * spring[:, None, :]     # back^T * stiffness
            hessian[k, :, k, :] += stiff @ back
            hessian[k, :, k + 1, :] += stiff
            hessian[k + 1, :, k, :] += stiff.transpose(0, 2, 1)
            hessian[k + 1, :, k + 1, :] += spring[:, :, None] * np.eye(3)
            gradient[:-1] += np.einsum("kij,kj->ki", stiff, error)
            gradient[1:] += spring * error
            # Anchor: the first knot stays near the parking spot
            hessian[0, :, 0, :] += np.diag(anchor)
            gradient[0] += anchor * (pose[0] - guess[0])

            change = -np.linalg.solve(hessian.reshape(3 * count, -1), gradient.ravel()).reshape(count, 3)
            pose += change
            if np.abs(change).max() < 1e-5:
                break
    return pose


def refine_path(hangar, local, seconds, odometry, start, start_error, odometry_error, height, cfg, known=None):
    """hangar: a HangarMap of the inside faces only. known: a path estimated earlier (rows as below) to begin from.
    Without it the search begins at dead reckoning, which is only safe for short drives: after a metre of drift
    the search can settle in a wrong place (seen once: 1.4 m off).
    Returns the estimated path, rows (N, 4) time, x, y, yaw, and a log entry. Keeps the correction only if it lowers the
    capped map RMS on held-out returns; otherwise returns the path it began from."""
    reckoned = dead_reckon(start, odometry)
    count = max(2, int(np.ceil(reckoned[-1, 0] / cfg["knot_s"])) + 1)
    times = np.linspace(0, reckoned[-1, 0], count)
    guess = at(reckoned, times)
    began = reckoned if known is None else np.column_stack([reckoned[:, 0], at(known, reckoned[:, 0])])
    passes = cfg["passes"] if known is None else cfg["passes"][1:]   # already close: no coarse pass

    # Put each return into the frame of its nearest knot; odometry is good enough over half a second
    used = slice(None, None, cfg["icp_stride"])
    owner = np.rint(seconds[used] / times[1]).astype(int)
    placed = place_moving(local[used], seconds[used], reckoned, height).astype(np.float64)
    points = np.column_stack([rotate(placed[:, :2] - guess[owner, :2], -guess[owner, 2]), placed[:, 2]])
    knots = solve_knots(hangar, guess, at(began, times), points, owner, start_error, odometry_error, times[1], passes, cfg)

    correction = np.column_stack([np.interp(reckoned[:, 0], times, (knots - guess)[:, i]) for i in range(3)])
    refined = reckoned + np.column_stack([np.zeros(len(reckoned)), correction])
    held_out = slice(1, None, cfg["icp_stride"])
    before, after = (map_rms_mm(hangar, place_moving(local[held_out], seconds[held_out], path, height), cfg["cost_cap_m"])
                     for path in (began, refined))
    accepted = after < before
    return (refined if accepted else began), {"map_rms_before_mm": before, "map_rms_after_mm": after, "icp_accepted": bool(accepted)}
