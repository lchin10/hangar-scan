"""Mid-360 on a driving robot: its points land on the right surface after placing, inside its view and range."""
import numpy as np
import pytest
import trimesh

from pipeline.merge import place_moving
from run import load_config
from sim.avia import World
from sim.husky import drive
from sim.mid360 import scan_drive

SENSORS, SYSTEM, _ = load_config()
SPEC, GROUND = SENSORS["livox_mid360"], SYSTEM["ground_robots"]
LIDAR = GROUND["lidar"]


def room(half):
    """Scene with only the inside of a square room, walls at +-half, floor at 0."""
    box = trimesh.creation.box([2 * half] * 3, trimesh.transformations.translation_matrix((0, 0, half)))
    return World(fixed=box.triangles, bridge=np.empty((0, 3, 3)))


@pytest.fixture(scope="module")
def drive_in_room():
    track = drive([-3, -3, 0], [[3, -3], [3, 3]], GROUND)   # two straights with a 90 degree turn between
    return track, *scan_drive(room(10), track, LIDAR, SPEC, np.random.default_rng(1))


def test_points_from_a_turning_robot_land_on_the_walls(drive_in_room):
    track, local, seconds = drive_in_room
    world = place_moving(local, seconds, track[:, :4], LIDAR["height_m"])
    off_wall = np.abs(np.abs(world[:, :2]).max(axis=1) - 10)
    off_floor = np.abs(world[:, 2])
    miss = np.minimum(off_wall, off_floor)
    assert np.median(miss) < 0.03            # 3 cm range noise, 0.15 deg beam error
    assert np.quantile(miss, 0.99) < 0.15    # leaves out the 0.3% outliers


def test_a_wrong_heading_moves_the_points(drive_in_room):
    """The placing step really uses the estimate it is given: 5 deg off must show."""
    track, local, seconds = drive_in_room
    wrong = track[:, :4] + [0, 0, 0, np.radians(5)]
    right = place_moving(local, seconds, track[:, :4], LIDAR["height_m"])
    moved = np.linalg.norm(place_moving(local, seconds, wrong, LIDAR["height_m"]) - right, axis=1)
    assert np.median(moved) > 0.3


def test_points_stay_inside_view_and_range(drive_in_room):
    track, local, seconds = drive_in_room
    ranges = np.linalg.norm(local, axis=1)
    elevation = np.degrees(np.arcsin(local[:, 2] / ranges))
    assert elevation.min() >= -7.001 and elevation.max() <= 52.001
    assert (np.diff(seconds) > 0).all() and 0 <= seconds[0] and seconds[-1] <= track[-1, 0]
    assert len(local) == pytest.approx(track[-1, 0] * LIDAR["point_rate_hz"], rel=0.001)   # closed room: every beam returns


def test_walls_beyond_range_return_nothing():
    track = drive([0, 0, 0], [[1, 0]], GROUND)
    local, seconds = scan_drive(room(60), track, LIDAR, SPEC, np.random.default_rng(1))
    far = np.linalg.norm(local, axis=1) > SPEC["range_m"]["max"] + 1   # + 1 m: room for range noise
    assert 0 < len(local) < track[-1, 0] * LIDAR["point_rate_hz"] and not far.any()   # floor only
    assert len(local) == len(seconds)
