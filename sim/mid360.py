"""Livox Mid-360 on a driving robot (TRUTH SIDE). Same noise model as sim/avia.py.

The robot moves while the lidar records, so every beam leaves from its own place: the robot's true
position and heading at that beam's moment. The sensor reports points in its own frame plus a time stamp.
The floor is flat and the robot is taken as level: no pitch, roll or vibration.
"""
import numpy as np

from sim.avia import CHUNK, measure, turn_beams


def scan_drive(world, track, lidar, spec, rng, began=0.0):
    """track: rows from sim.husky.drive. lidar: the `lidar` block of config/system.yaml.
    began: mission time at the start of the track.
    Returns (sensor-frame points (M, 3), time stamp of each in seconds (M,)), in scan order."""
    beams = int(track[-1, 0] * lidar["point_rate_hz"])
    points, stamps = [], []
    for start in range(0, beams, CHUNK):
        seconds = np.arange(start, min(start + CHUNK, beams)) / lidar["point_rate_hz"]
        n = len(seconds)
        x, y, yaw = (np.interp(seconds, track[:, 0], track[:, column]) for column in (1, 2, 3))
        cos, sin = np.cos(yaw), np.sin(yaw)

        def to_world(beam):   # turn each beam by the robot's heading at its moment
            return np.column_stack([cos * beam[:, 0] - sin * beam[:, 1], sin * beam[:, 0] + cos * beam[:, 1], beam[:, 2]])

        local, keep = measure(world, np.column_stack([x, y, np.full(n, lidar["height_m"])]), to_world,
                              *turn_beams(spec, n, rng), began + seconds, spec, rng)
        points.append(local)
        stamps.append(seconds[keep])
    return np.vstack(points), np.concatenate(stamps)
