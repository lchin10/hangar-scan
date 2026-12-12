"""Husky motion: real speed limits, wheels that roll exactly as far as the robot moves, routes clear of the hangar."""
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from sim.husky import drive

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config" / "system.yaml").read_text(encoding="utf-8"))["ground_robots"]
REAL_SPEED, REAL_ACCELERATION, REAL_TURN_RATE, REAL_TURN_ACCELERATION = 2.0, 2.0, 2.0, 4.0   # Clearpath controller file


def test_straight_drive_takes_the_hand_computed_time():
    # 15 m at 1.5 m/s with 2 m/s2: 15 / 1.5 + 1.5 / 2 = 10.75 s
    end = drive([0, 0, 0], [[15, 0]], CFG)[-1]
    assert end == pytest.approx([10.75, 15, 0, 0, 15 / 0.1651, 15 / 0.1651])


def test_short_move_never_reaches_top_speed():
    # 0.5 m at 2 m/s2: speed up for 0.5 s, brake for 0.5 s
    assert drive([0, 0, 0], [[0.5, 0]], CFG)[-1, :2] == pytest.approx([1.0, 0.5])


def test_turn_goes_the_short_way_with_wheels_opposed():
    track = drive([0, 0, 170], [[-1, -1]], CFG)   # 170 to 225 deg: 55 deg left, not 305 deg right
    turn = track[track[:, 1] == 0][-1]
    assert np.degrees(turn[3]) == pytest.approx(225)
    assert turn[5] > 0 and turn[4] == pytest.approx(-turn[5])


def test_waypoint_at_current_position_is_skipped():
    assert len(drive([1, 2, 0], [[1, 2]], CFG)) == 1


@pytest.mark.parametrize("robot", CFG["robots"], ids=lambda r: r["name"])
def test_configured_routes_respect_the_real_limits(robot):
    track = drive(robot["start"], robot["route"], CFG)
    dt = np.diff(track[:, 0])
    speed, turn_rate = np.hypot(*np.diff(track[:, 1:3], axis=0).T) / dt, np.abs(np.diff(track[:, 3])) / dt
    assert (dt > 0).all()
    assert speed.max() <= REAL_SPEED and turn_rate.max() <= REAL_TURN_RATE
    assert CFG["acceleration_m_s2"] <= REAL_ACCELERATION and CFG["turn_acceleration_rad_s2"] <= REAL_TURN_ACCELERATION
    assert track[-1, 1:3] == pytest.approx(robot["route"][-1])


@pytest.mark.parametrize("robot", CFG["robots"], ids=lambda r: r["name"])
def test_configured_routes_clear_the_hangar(robot):
    """No hangar surface between 5 cm and 1 m above the floor within 0.65 m (half the robot's diagonal) of the route."""
    hangar = trimesh.load(ROOT / "data" / "Hangar_model.stl")
    low = trimesh.intersections.mesh_multiplane(hangar, [0, 0, 0], [0, 0, 1], np.arange(0.05, 1.0, 0.1))[0]
    a, b = (np.vstack([s[:, i] for s in low if len(s)]) for i in (0, 1))
    route = drive(robot["start"], robot["route"], CFG)[:, 1:3]
    along = b - a
    for point in route[::5]:
        t = np.clip(((point - a) * along).sum(1) / np.maximum((along ** 2).sum(1), 1e-12), 0, 1)
        assert np.hypot(*(a + t[:, None] * along - point).T).min() > 0.65
