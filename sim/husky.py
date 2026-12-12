"""Clearpath Husky A300: true motion along a route (truth side).

The robot turns on the spot towards each waypoint, then drives straight to it. Every turn and every straight
speeds up, cruises and brakes within the limits in config/system.yaml, so drive times are realistic.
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


def drive(start, route, cfg):
    """start: [x, y, yaw_deg], route: [[x, y], ...] in metres. Returns rows (N, 6) of
    time s, x m, y m, yaw rad, left wheel angle rad, right wheel angle rad."""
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
        t, metres = ramp(length, cfg["speed_m_s"], cfg["acceleration_m_s2"], cfg["time_step_s"])
        roll = metres / cfg["wheel_radius_m"]
        rows.append(rows[-1][-1] + np.column_stack([t, *(metres[:, None] * step / length).T, 0 * t, roll, roll]))
    return np.vstack(rows)
