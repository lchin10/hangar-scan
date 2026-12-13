"""Scanner designs, and the crane that carries two of them: timetable, mounts, what its bridge does to scans, price."""
import numpy as np
import pytest
import trimesh

from eval.compare_designs import cost
from hangar import BRIDGE_X
from pipeline.crane import bridge_target
from pipeline.floor_map import FloorMap
from pipeline.localize import HangarMap
from run import HANGAR, MAX_PERCEPTION_SENSORS, bridge_drive, load_config, run
from sim.avia import build_world, mount_pose, scan, scan_ride
from sim.collisions import check_bridge

SENSORS, SYSTEM, LAYOUTS = load_config()
DESIGN = LAYOUTS["crane_and_walls"]
CRANE, MID360 = SYSTEM["crane"], SENSORS["livox_mid360"]
FAST = CRANE | {"speed_m_s": 0.5, "acceleration_m_s2": 0.2}   # round numbers for hand-computed times, not our real setting
TIMETABLE = bridge_drive(20, 10, FAST)
GIRDER = 21.49   # height of the girders' underside in the STL


@pytest.fixture(scope="module")
def tower(tmp_path_factory):
    """2 x 2 m and 20.5 m high, in the way of the crane's hook."""
    path = tmp_path_factory.mktemp("tower") / "tower.stl"
    trimesh.creation.box((2, 2, 20.5), trimesh.transformations.translation_matrix((5, 6, 10.25))).export(path)
    return path


def test_bridge_keeps_its_speed_and_acceleration_limits():
    """Parked for 10 s, then 32 m at 0.5 m/s with 0.2 m/s2: 32 / 0.5 + 0.5 / 0.2 = 66.5 s."""
    assert np.interp([0, 10, 76.5, 200], *TIMETABLE.T) == pytest.approx([-12, -12, 20, 20])
    assert np.diff(TIMETABLE[:, 1]).max() / 0.5 <= FAST["speed_m_s"] + 1e-6
    assert bridge_drive(-30, 10, FAST)[-1].tolist() == pytest.approx([10 + 18 / 0.5 + 0.5 / 0.2, -30])


def target(columns, tops):
    scanners = [mount_pose(unit)[:3, 3] for unit in DESIGN if "crane" in unit]
    return bridge_target(np.array(columns, float).reshape(-1, 2), np.array(tops, float), scanners, MID360, BRIDGE_X, CRANE)


def test_bridge_drives_only_as_far_as_the_object_needs():
    assert target([[-12, 0]], [1]) == BRIDGE_X          # seen from where it is parked
    assert target([], []) == BRIDGE_X                   # nothing found
    near, far = target([[12, 0]], [1]), target([[30, 0]], [1])
    assert BRIDGE_X < near < far < 30
    assert target([[-36, 0]], [1]) < BRIDGE_X


def test_bridge_moves_off_a_tall_object_right_below_a_scanner():
    """Its roof at 17 m lies under the steepest beam of the scanner above it and is too far from the other one."""
    x, y, _ = mount_pose(DESIGN[0])[:3, 3]
    assert target([[x, y]], [17]) != BRIDGE_X


def test_unseen_flat_roof_counts_for_the_crane():
    floor = FloorMap(HangarMap(HANGAR), SYSTEM["planner"])
    side = np.arange(-3, 3, 0.02)
    edge = np.vstack([np.column_stack(pair) for pair in ((side, np.full(len(side), -2.9)), (side, np.full(len(side), 2.9)),
                                                         (np.full(len(side), -2.9), side), (np.full(len(side), 2.9), side))])
    floor.add_object(np.vstack([np.column_stack([edge, np.full(len(edge), z)]) for z in (4.2, 4.5, 4.8)]))
    assert len(floor.object_columns()[0]) == 20         # the rim of a 6 x 6 m roof
    columns, tops = floor.roofs()
    assert len(columns) == 36 and set(tops) == {5}


def test_points_scanned_on_the_way_are_placed_with_the_bridge():
    """The floor must come out flat and the walls in place although the scanner moved 32 m."""
    world = build_world(HANGAR)
    world.timetable = TIMETABLE
    pose = mount_pose(DESIGN[0])
    local, seconds = scan_ride(world, pose, MID360, TIMETABLE, 5000, np.random.default_rng(0))
    assert 10 <= seconds.min() and seconds.max() <= 76.5
    placed = local @ pose[:3, :3].T + pose[:3, 3]
    placed[:, 0] += np.interp(seconds, *TIMETABLE.T) - BRIDGE_X
    assert np.median(np.abs(placed[placed[:, 2] < 0.5][:, 2])) < 0.08   # 3 cm range noise and 0.05 deg at 25 m
    assert abs(placed[:, 0]).max() < 41 and abs(placed[:, 1]).max() < 37


def test_upside_down_scanner_looks_down():
    """A Mid-360 sees 52 deg up and 7 deg down; hanging upside down it is the other way round."""
    pose = mount_pose(DESIGN[0])
    local = scan(build_world(HANGAR), pose, SENSORS["livox_mid360"], 50_000, np.random.default_rng(0))
    rays = local @ pose[:3, :3].T
    steepness = np.degrees(np.arctan2(rays[:, 2], np.hypot(rays[:, 0], rays[:, 1])))
    assert steepness.min() == pytest.approx(-52, abs=0.5) and steepness.max() == pytest.approx(7, abs=0.5)


def test_crane_scanners_hang_right_under_the_girder():
    world = build_world(HANGAR)
    world.timetable = TIMETABLE
    for unit, seconds, driven in ((DESIGN[0], 0, 0), (DESIGN[1], 80, 32)):
        x, y, z = mount_pose(unit)[:3, 3]
        assert world.hit_range(np.array([[x + driven, y, z, 0, 0, 1]], np.float32), seconds)[0] == pytest.approx(GIRDER - z, abs=0.02)


def test_beams_hit_the_bridge_where_it_stands_at_that_moment():
    world = build_world(HANGAR)
    world.timetable = TIMETABLE
    up = np.array([[x, 20, 5, 0, 0, 1] for x in (BRIDGE_X - 1.1, 20 - 1.1)], np.float32)   # below its old and its new place
    assert (world.hit_range(up, 0) + 5 < 22).tolist() == [True, False]
    assert (world.hit_range(up, np.array([100, 100])) + 5 < 22).tolist() == [False, True]


def test_returns_from_the_moved_bridge_are_not_taken_for_the_object():
    hangar = HangarMap(HANGAR)
    hangar.timetable = TIMETABLE
    girder = np.array([[20 - 1.1, 20, GIRDER]])
    assert hangar.distance(girder, 100)[0] < 0.02 and hangar.distance(girder, 0)[0] > 1


def test_crane_stays_parked_when_the_object_is_too_tall(tower, tmp_path):
    summary = run(tower, tmp_path)
    assert summary["crane_moved_m"] == 0 and summary["collisions"] == []
    assert summary["score"]["coverage"][0.1] > 0.9


def test_low_object_does_not_stop_the_crane():
    floor = FloorMap(HangarMap(HANGAR), SYSTEM["planner"])
    z = np.repeat(np.arange(0, 17.0, 0.02), 4)
    floor.add_object(np.column_stack([np.full((len(z), 2), 5.0), z]))
    assert not floor.tall_object_between(-15, 23, 18)
    assert floor.tall_object_between(-15, 23, 15) and not floor.tall_object_between(-15, 0, 15)


def test_crane_touching_the_object_is_logged(tower):
    (hit, *_), gap = check_bridge(TIMETABLE, HANGAR, tower)   # more than one contact: hook and trolley pass one after the other
    assert (hit["robot"], hit["touched"]) == ("crane", "object") and 10 < hit["time_s"] < 76.5 and hit["position"][2] > 19
    assert gap["object"] < 0.03
    assert check_bridge(np.array([[0, BRIDGE_X]]), HANGAR, tower)[0] == []


def test_price_counts_a_crane_scanner_once_and_adds_the_bridge_drive():
    robots = 2 * (25036 + 899)
    assert cost(LAYOUTS["mixed10"]) == robots + 10 * (2079 + 150)
    assert cost(DESIGN) == robots + 6 * (899 + 150) + 2 * (2079 + 150) + 4064 + 4000


@pytest.mark.parametrize("name", LAYOUTS)
def test_every_design_keeps_the_sensor_limit(name):
    assert len({unit["name"] for unit in LAYOUTS[name]}) == len(LAYOUTS[name])
    assert len(LAYOUTS[name]) + 2 <= MAX_PERCEPTION_SENSORS


def test_crane_laser_sees_the_bridge_at_every_stop():
    spec = SENSORS["sick_dl100"]
    ray = np.array([[*spec["mount_m"], 1, 0, 0]], np.float32)
    world = build_world(HANGAR)
    first, last = CRANE["reach_x_m"]
    for x in (first, BRIDGE_X, last):
        world.timetable = np.array([[0.0, x]])
        distance = float(world.hit_range(ray, np.zeros(1))[0])
        assert distance == pytest.approx(x - 2 - spec["mount_m"][0], abs=0.01)   # the bridge is 4 m wide
        assert spec["range_m"]["min"] < distance < spec["range_m"]["max"]
