"""Floor map, route search and the whole planned mission on an object the planner has never seen."""
import numpy as np
import pytest
import trimesh

from pipeline.explore import Crew, roomiest
from pipeline.floor_map import FloorMap, Routes, clear_line
from pipeline.localize import HangarMap
from run import HANGAR, load_config, run

PLANNER = load_config()[1]["planner"]
HERE = np.array([0.0, 0.0, 0.0])


@pytest.fixture(scope="module")
def hangar():
    return HangarMap(HANGAR)


@pytest.fixture
def floor(hangar):
    """A floor map on which all bare floor has been checked."""
    floor = FloorMap(hangar, PLANNER)
    floor.looked[:] = True
    return floor


def wall(height):
    """Scanned points of a wall across the robot's way at x = 5, 10 m wide."""
    y, z = np.meshgrid(np.arange(-5, 5, 0.05), np.arange(*height, 0.05))
    return np.column_stack([np.full(y.size, 5.0), y.ravel(), z.ravel()])


def test_route_goes_around_a_wall_with_the_margin(floor):
    floor.add_object(wall((0.2, 2)))
    route = Routes(floor, floor.passable(HERE, []), HERE).to([10, 0])
    assert route[-1] == pytest.approx([10, 0], abs=0.3)
    corners = np.vstack([HERE[:2], route])
    for a, b in zip(corners[:-1], corners[1:]):
        path = a + np.linspace(0, 1, 200)[:, None] * (b - a)
        gap = np.hypot(path[:, 0] - 5, np.maximum(np.abs(path[:, 1]) - 5, 0))
        assert gap.min() > PLANNER["obstacle_margin_m"] - 0.3


def test_route_goes_straight_under_a_high_part(floor):
    floor.add_object(wall((1.5, 4)))
    assert len(Routes(floor, floor.passable(HERE, []), HERE).to([10, 0])) == 1


def test_narrow_lane_between_object_and_wall_gets_a_spot(floor):
    """Regression: an object 2 m from the wall was never seen from behind, because no candidate spot lay in the lane."""
    x, z = np.meshgrid(np.arange(-15, -13, 0.05), np.arange(0.2, 2, 0.05))
    for y in (-33.5, -31.5):
        floor.add_object(np.column_stack([x.ravel(), np.full(x.size, y), z.ravel()]))
    free = np.isfinite(Routes(floor, floor.passable(HERE, []), HERE).metres)
    spots = floor.centres[roomiest(free, 8)]
    assert free[roomiest(free, 8)].all()
    assert ((np.abs(spots[:, 0] + 14) < 2) & (spots[:, 1] < -34)).any()


def test_small_part_with_few_returns_is_an_object(floor):
    """Regression: a 20 cm part gave 6 to 9 returns per cubic metre, so no robot drove to it."""
    floor.add_object(np.tile([[3.5, 4.5, 0.2]], (6, 1)))
    assert floor.object_columns()[0].tolist() == [[3.5, 4.5]]


def test_stairs_and_walls_block(floor):
    ok = floor.passable(HERE, [])
    assert not ok[floor.cells(np.array([[36.5, 30.0], [39.2, 0.0]]))].any()


def test_unchecked_floor_is_not_driven_on(hangar):
    ok = FloorMap(hangar, PLANNER).passable(HERE, [])
    assert np.hypot(*(FloorMap(hangar, PLANNER).centres[ok] - HERE[:2]).T).max() < 1


def test_look_stops_at_the_first_obstacle(hangar):
    floor = FloorMap(hangar, PLANNER)
    floor.look(HERE[:2], wall((0.2, 0.9)))
    assert floor.looked[floor.cells(np.array([[4.0, 0.0]]))].all()
    assert not floor.looked[floor.cells(np.array([[6.0, 0.0], [-4.0, 0.0]]))].any()   # behind it, and never looked at


def test_other_robots_route_is_kept_clear(floor):
    others = np.column_stack([np.full(40, 5.0), np.linspace(-10, 10, 40)])
    ok = floor.passable(HERE, others)
    assert not clear_line(ok, floor, HERE[:2], np.array([10.0, 0.0]))


def test_mission_scans_the_underside_of_an_unseen_object_without_contact(tmp_path):
    """A 12 x 8 m table, 3 m high, on four legs: its underside is out of sight for the fixed scanners."""
    parts = [((12, 8, 0.4), (0, 0, 3.2))] + [((0.4, 0.4, 3), (x, y, 1.5)) for x in (-5.5, 5.5) for y in (-3.5, 3.5)]
    table = trimesh.util.concatenate([trimesh.creation.box(size, trimesh.transformations.translation_matrix(at)) for size, at in parts])
    table.apply_translation((-10, -12, 0))
    table.export(tmp_path / "table.stl")
    summary = run(tmp_path / "table.stl", tmp_path / "out")
    assert summary["collisions"] == []
    assert min(gaps["object"] for gaps in summary["closest_approach_m"].values()) > 0.3
    assert summary["score"]["coverage"][0.1] > 0.97
    assert all(robot["estimate_worst_mm"] < 250 for robot in summary["robots"])


def test_hanging_part_needs_two_opposite_sides_and_standing_part_four(hangar):
    for bottom, done in ((0.2, 1), (3.0, 3)):   # how many of the four sides one look from the west settles
        floor = FloorMap(hangar, PLANNER)
        floor.add_object(np.repeat(wall((bottom, bottom + 2)), 3, axis=0))
        crew = Crew([object()], [[0, 0, 0]], floor, hangar, hangar, load_config()[1]["ground_robots"], None, load_config()[1])
        crew.mark(np.array([[-3.0, 0.0]]))
        sides = crew.seen[floor.cells(np.array([[5.5, 0.5]]), 1.0, crew.seen.shape[:2])][0]
        assert sides.sum() == done


def test_robot_stops_when_the_rest_is_not_worth_the_drive(hangar):
    """The same object far away: worth a first drive, but not another one once most of it has been seen."""
    floor = FloorMap(hangar, PLANNER)
    floor.looked[:] = True
    floor.add_object(np.repeat(wall((0.2, 3)), 3, axis=0))
    crew = Crew([object()], [[-34.0, 0, 0]], floor, hangar, hangar, load_config()[1]["ground_robots"], None, load_config()[1])
    unit = crew.robots[0]
    assert crew.best_route(unit) is not None
    crew.seen[:] = True
    crew.seen[floor.cells(np.array([[5.5, 4.5]]), 1.0, crew.seen.shape[:2])] = False   # one column of ten is left
    assert crew.best_route(unit) is not None           # 10% of the views: enough for a first drive
    unit["route"] = (unit["pose"], [unit["pose"][:2]])
    crew.cfg = {**crew.cfg, "min_gain_per_s": 0.01}    # 10% in about 30 s is below 1% per second
    assert crew.best_route(unit) is None


def test_robot_points_count_less_as_proof_of_an_object(floor):
    point = np.array([[3.5, 4.5, 0.2]])
    floor.add_object(np.tile(point, (30, 1)), robot=True)
    assert len(floor.object_columns()[0]) == 0
    floor.add_object(np.tile(point, (10, 1)), robot=True)
    assert len(floor.object_columns()[0]) == 1


def test_robot_sees_lower_obstacles_than_the_wall_scanners(hangar):
    """A 13 cm high skid, such as under a helicopter: only a robot's own returns make it an obstacle."""
    skid = np.tile([[3.5, 4.5, 0.13]], (50, 1))
    for robot in (False, True):
        floor = FloorMap(hangar, PLANNER)
        before = floor.hits.sum()
        floor.add_object(skid, robot=robot)
        assert (floor.hits.sum() > before) == robot


def test_robot_behind_unchecked_floor_still_approaches_the_object(hangar):
    """Regression: robots parked in the corners stayed there when nothing new was visible from the floor in reach."""
    robots = [object()]
    ground = load_config()[1]["ground_robots"]
    floor = FloorMap(hangar, PLANNER)
    floor.add_object(np.repeat(wall((0.2, 3)), 3, axis=0))
    floor.looked[:floor.shape[0] // 4] = True                       # checked floor ends at x = -20, the object is at x = 5
    crew = Crew(robots, [[-38.7, 0, 0]], floor, hangar, hangar, ground, None, load_config()[1])
    route = crew.best_route(crew.robots[0])
    assert route is not None and -24 < route[-1][0] < -20
