"""Collision check: every contact is found, with the right time, part and obstacle; a near miss is not a contact."""
import numpy as np
import pytest
import trimesh

from run import HANGAR, load_config
from sim.collisions import check
from sim.husky import drive

GROUND = load_config()[1]["ground_robots"]
LIDAR = GROUND["lidar"]["height_m"]
FAR = drive([-30, -30, 0], [[-29, -30]], GROUND)


def box(path, size, centre):
    mesh = trimesh.creation.box(size)
    mesh.apply_translation(centre)
    mesh.export(path)
    return path


def test_driving_into_the_object_is_logged_with_time_and_part(tmp_path):
    """The Husky is 0.99 m long, so its front is 0.49 m ahead of its centre and meets the box at x = 5 once it has
    driven about 4.5 m: 4.5 / 1.5 m/s + 0.375 s for speeding up = 3.4 s."""
    fast = GROUND | {"transit_speed_m_s": 1.5, "acceleration_m_s2": 2.0}
    wall = box(tmp_path / "box.stl", (1, 4, 2), (5.5, 0, 1))
    collisions, closest = check({"husky_1": drive([0, 0, 0], [[10, 0]], fast)}, LIDAR, HANGAR, wall)
    assert len(collisions) == 1                                  # one entry for one continuous contact
    hit = collisions[0]
    assert (hit["robot"], hit["touched"]) == ("husky_1", "object") and hit["part"] in ("body", "wheel")
    assert hit["time_s"] == pytest.approx(3.4, abs=0.15) and hit["end_s"] > hit["time_s"]
    assert hit["position"][0] == pytest.approx(5, abs=0.1)
    assert closest["husky_1"]["hangar"] > 20


def test_low_object_touches_only_the_lidar(tmp_path):
    """Underside at 0.5 m: above the Husky's top plate (0.38 m), below the top of its lidar (0.64 m)."""
    roof = box(tmp_path / "roof.stl", (1, 4, 0.2), (5, 0, 0.6))
    collisions, _ = check({"husky_1": drive([0, 0, 0], [[10, 0]], GROUND)}, LIDAR, HANGAR, roof)
    assert collisions and {c["part"] for c in collisions} == {"lidar"}


def test_near_miss_is_no_collision(tmp_path):
    side = box(tmp_path / "side.stl", (1, 1, 1), (5, 0.95, 0.5))      # 0.45 m beside the route, robot is 0.35 m to each side
    collisions, closest = check({"husky_1": drive([0, 0, 0], [[10, 0]], GROUND)}, LIDAR, HANGAR, side)
    assert collisions == []
    assert 0.05 < closest["husky_1"]["object"] < 0.15


def test_hangar_wall_and_robot_contacts_are_found(tmp_path):
    part = box(tmp_path / "part.stl", (1, 1, 1), (20, 20, 0.5))
    into_wall = drive([30, 0, 0], [[39.8, 0]], GROUND)
    assert {c["touched"] for c in check({"husky_1": into_wall, "husky_2": FAR}, LIDAR, HANGAR, part)[0]} == {"hangar"}
    crossing = {"husky_1": drive([-5, 0, 0], [[5, 0]], GROUND), "husky_2": drive([5, 0, 180], [[-5, 0]], GROUND)}
    assert {(c["robot"], c["touched"]) for c in check(crossing, LIDAR, HANGAR, part)[0]} == {("husky_1", "husky_2"), ("husky_2", "husky_1")}


def test_parked_on_a_spot_touches_nothing(tmp_path):
    part = box(tmp_path / "part.stl", (1, 1, 1), (20, 20, 0.5))
    parked = {r["name"]: np.array([[0, *r["start"][:2], np.radians(r["start"][2]), 0, 0]], float) for r in GROUND["robots"]}
    assert check(parked, LIDAR, HANGAR, part)[0] == []
