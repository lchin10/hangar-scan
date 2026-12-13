"""Husky motion: real speed limits, wheels that roll exactly as far as the robot moves."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim.husky import drive, straight

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config" / "system.yaml").read_text(encoding="utf-8"))["ground_robots"]
REAL_SPEED, REAL_ACCELERATION, REAL_TURN_RATE, REAL_TURN_ACCELERATION = 2.0, 2.0, 2.0, 4.0   # Clearpath controller file


def test_straight_drive_takes_the_hand_computed_time():
    # 15 m at 1.5 m/s with 2 m/s2: 15 / 1.5 + 1.5 / 2 = 10.75 s
    end = drive([0, 0, 0], [[15, 0]], CFG | {"transit_speed_m_s": 1.5, "acceleration_m_s2": 2.0})[-1]
    assert end == pytest.approx([10.75, 15, 0, 0, 15 / 0.1651, 15 / 0.1651], rel=1e-3)


def test_short_move_never_reaches_top_speed():
    # 0.5 m at 2 m/s2: speed up for 0.5 s, brake for 0.5 s
    assert drive([0, 0, 0], [[0.5, 0]], CFG | {"acceleration_m_s2": 2.0})[-1, :2] == pytest.approx([1.0, 0.5], rel=1e-3)


def test_robot_slows_down_before_the_scan_zone_without_stopping():
    """Zone from 10 m to 20 m along a 30 m line at 0.4 m/s, 1.2 m/s outside, 0.5 m/s2."""
    t, metres = straight(30, lambda m: np.where((m >= 10) & (m <= 20), 0.4, 1.2), 0.5, 0.1)
    speed, middle = np.diff(metres[:-1]) / 0.1, (metres[1:-1] + metres[:-2]) / 2
    assert speed[(middle > 10.1) & (middle < 19.9)] == pytest.approx(0.4, abs=0.01)
    assert speed[(middle > 3) & (middle < 8)] == pytest.approx(1.2, abs=0.01)    # 1.28 m are enough to slow down
    assert speed[(middle > 2) & (middle < 28)].min() > 0.39 and np.abs(np.diff(speed)).max() / 0.1 < 0.55
    # by hand: two outer parts of 10 m, each up from 0 (2.4 s), across, down to 0.4 (1.6 s), then the zone (25 s)
    outer = 2.4 + 1.6 + (10 - 1.44 - 1.28) / 1.2
    assert t[-1] == pytest.approx(2 * outer + 25, abs=0.1)


def test_turn_goes_the_short_way_with_wheels_opposed():
    track = drive([0, 0, 170], [[-1, -1]], CFG)   # 170 to 225 deg: 55 deg left, not 305 deg right
    turn = track[track[:, 1] == 0][-1]
    assert np.degrees(turn[3]) == pytest.approx(225)
    assert turn[5] > 0 and turn[4] == pytest.approx(-turn[5])


def test_waypoint_at_current_position_is_skipped():
    assert len(drive([1, 2, 0], [[1, 2]], CFG)) == 1


def test_drive_respects_the_real_limits():
    track = drive([0, 0, 0], [[12, 3], [4, 9], [4, 8.8], [-20, 0]], CFG)
    dt = np.diff(track[:, 0])
    speed, turn_rate = np.hypot(*np.diff(track[:, 1:3], axis=0).T) / dt, np.abs(np.diff(track[:, 3])) / dt
    assert (dt > 0).all()
    assert 0 < CFG["scan_speed_m_s"] < CFG["transit_speed_m_s"] == pytest.approx(speed.max()) and speed.max() < REAL_SPEED
    assert turn_rate.max() <= REAL_TURN_RATE
    assert CFG["acceleration_m_s2"] <= REAL_ACCELERATION and CFG["turn_acceleration_rad_s2"] <= REAL_TURN_ACCELERATION
    assert track[-1, 1:3] == pytest.approx([-20, 0])
