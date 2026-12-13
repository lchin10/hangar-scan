"""A simulated robot that takes commands and returns only what its real sensors would (truth side).

The planner in pipeline/explore.py drives it through `wait` and `go`. The true position stays in here; run.py reads it
afterwards for the collision check, the replay and the error log.
"""
import numpy as np

from sim.husky import drive, drive_errors, odometry
from sim.mid360 import scan_drive


class Robot:
    def __init__(self, name, start, world, ground, spec, rng):
        self.name, self.world, self.ground, self.spec, self.rng = name, world, ground, spec, rng
        self.errors = drive_errors(ground["odometry_error"], rng)
        self.track = np.array([[0, start[0], start[1], np.radians(start[2]), 0, 0]], float)   # TRUE path so far

    def wait(self, seconds):
        """Stand still and keep scanning."""
        leg = np.zeros((max(2, round(seconds / self.ground["time_step_s"]) + 1), 6))
        leg[:, 0] = np.linspace(0, seconds, len(leg))
        return self._record(leg + [0, *self.track[-1, 1:]])

    def go(self, waypoints, believed, speed_at=None):
        """Drive along waypoints [[x, y], ...]. believed: where the robot thinks it is now. It steers by that, so the
        real route is shifted by its position error. speed_at: speed limit for believed places, see sim.husky.drive."""
        x, y, yaw = self.track[-1, 1:4]
        shift = np.array([x, y]) - believed[:2]
        leg = drive([x, y, np.degrees(yaw)], np.asarray(waypoints) + shift, self.ground, speed_at and (lambda places: speed_at(places - shift)))
        leg[:, 4:] += self.track[-1, 4:]
        return self._record(leg)

    def _record(self, leg):
        """Returns (sensor-frame points, their time stamps, odometry rows), times counted from the start of this leg."""
        local, seconds = scan_drive(self.world, leg, self.ground["lidar"], self.spec, self.rng, began=self.track[-1, 0])
        rolled = odometry(leg, self.ground["odometry_error"], self.errors, self.rng)
        self.track = np.vstack([self.track, leg[1:] + [self.track[-1, 0], 0, 0, 0, 0, 0]])
        return local, seconds, rolled
