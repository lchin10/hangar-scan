"""Clearpath Husky A300: true motion along a route, and what its own sensors report about it (truth side).

The robot turns on the spot towards each waypoint, then drives straight to it. Every turn and every straight
speeds up, cruises and brakes within the limits in config/system.yaml, so drive times are realistic. Near the object
it slows down to scan speed without stopping.
"""
import numpy as np


def ramp(distance, top_speed, acceleration, dt):
    """Times and distances covered when starting and ending at rest (trapezoid speed profile)."""
    t_up = min(top_speed / acceleration, np.sqrt(distance / acceleration))   # short moves never reach top speed
    speed = acceleration * t_up
    t_end = distance / speed + t_up
    t = np.append(np.arange(dt, t_end, dt), t_end)
    covered = np.where(t < t_up, acceleration * t ** 2 / 2,
                       np.where(t < t_end - t_up, speed * (t - t_up / 2), distance - acceleration * (t_end - t) ** 2 / 2))
    return t, covered


def straight(length, limit_at, acceleration, dt, step_m=0.001):
    """Like ramp, but the speed limit may change on the way. limit_at: metres along the line (N,) -> m/s (N,)."""
    metres = np.linspace(0, length, max(3, int(np.ceil(length / step_m)) + 1))
    squared = limit_at(metres) ** 2
    squared[[0, -1]] = 0                  # starts and ends at rest
    gain = 2 * acceleration * metres      # v^2 grows by 2 a s, so every limit also binds the metres before and after it
    squared = np.minimum.accumulate(squared - gain) + gain
    squared = np.minimum.accumulate((squared + gain)[::-1])[::-1] - gain
    speed = np.sqrt(np.maximum(squared, 0))
    clock = np.append(0, np.cumsum(2 * np.diff(metres) / (speed[1:] + speed[:-1])))
    t = np.append(np.arange(dt, clock[-1] - 1e-9, dt), clock[-1])
    return t, np.interp(t, clock, metres)


def drive(start, route, cfg, speed_at=None):
    """start: [x, y, yaw_deg], route: [[x, y], ...] in metres. speed_at: places (N, 2) -> speed limit there (N,),
    transit speed everywhere if None. Returns rows (N, 6) of
    time s, x m, y m, yaw rad, left wheel angle rad, right wheel angle rad."""
    speed_at = speed_at or (lambda places: np.full(len(places), cfg["transit_speed_m_s"]))
    # Skid steer: wheels scrub sideways in a turn, so they roll further than the bare geometry says.
    turn_radius = cfg["wheel_separation_m"] * cfg["turn_slip_factor"] / 2
    rows = [np.array([[0, start[0], start[1], np.radians(start[2]), 0, 0]], float)]
    for x, y in route:
        step = np.array([x, y]) - rows[-1][-1, 1:3]
        length = np.hypot(*step)
        if length < 1e-6:
            continue
        turn = (np.arctan2(step[1], step[0]) - rows[-1][-1, 3] + np.pi) % (2 * np.pi) - np.pi   # shortest way round
        if abs(turn) > 1e-6:
            t, angle = ramp(abs(turn), cfg["turn_rate_rad_s"], cfg["turn_acceleration_rad_s2"], cfg["time_step_s"])
            angle = angle * np.sign(turn)
            roll = angle * turn_radius / cfg["wheel_radius_m"]
            rows.append(rows[-1][-1] + np.column_stack([t, 0 * t, 0 * t, angle, -roll, roll]))
        here = rows[-1][-1, 1:3]
        t, metres = straight(length, lambda m: speed_at(here + m[:, None] * step / length), cfg["acceleration_m_s2"], cfg["time_step_s"])
        roll = metres / cfg["wheel_radius_m"]
        rows.append(rows[-1][-1] + np.column_stack([t, *(metres[:, None] * step / length).T, 0 * t, roll, roll]))
    return np.vstack(rows)


def drive_errors(error, rng):
    """The errors that stay the same for a whole mission: (wheel scale, gyro scale, gyro bias rad/s)."""
    wheel, gyro = 1 + rng.normal(0, [error["wheel_scale"], error["gyro_scale"]])
    return wheel, gyro, np.radians(rng.normal(0, error["gyro_bias_deg_s"]))


def odometry(track, error, fixed, rng):
    """What the robot measures about its own motion, with realistic errors (`odometry_error` in config/system.yaml,
    fixed: from drive_errors).
    Returns rows (N, 3): time s, metres rolled forward since the last row (wheels), radians turned since the last row
    (gyro). Small errors add up, so a path built from these rows drifts away from the true one."""
    dt, turn = np.diff(track[:, 0]), np.diff(track[:, 3])
    forward = np.hypot(np.diff(track[:, 1]), np.diff(track[:, 2]))
    wheel_scale, gyro_scale, bias = fixed
    slip = rng.normal(0, 1, len(dt)) * (error["wheel_slip"] * forward + error["turn_slip_m_rad"] * np.abs(turn))
    wander = rng.normal(0, 1, len(dt)) * np.radians(error["gyro_noise_deg_sqrt_s"]) * np.sqrt(dt)
    return np.vstack([[0, 0, 0], np.column_stack([track[1:, 0], forward * wheel_scale + slip, turn * gyro_scale + bias * dt + wander])])
