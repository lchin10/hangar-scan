"""Robot path: odometry drifts by a metre, matching to the hangar map brings it back to centimetres."""
import numpy as np
import pytest

from pipeline.localize import HangarMap
from pipeline.robot_localize import dead_reckon, refine_path
from run import HANGAR, load_config, path_error
from sim.avia import build_world
from sim.husky import drive, drive_errors, odometry
from sim.mid360 import scan_drive

SENSORS, SYSTEM, _ = load_config()
GROUND = SYSTEM["ground_robots"]
LIDAR, PARKED, ERRORS = GROUND["lidar"], GROUND["start_error"], GROUND["odometry_error"]
PERFECT = {name: 0.0 for name in ERRORS}
ROUTES = [([-37.5, -33.5, 0], [[37.5, -33.5], [37.5, 22.0]]), ([33.0, 33.5, 180], [[-37.5, 33.5], [-37.5, -31.0]])]   # along the walls


@pytest.fixture(scope="module")
def hangar():
    return HangarMap(HANGAR, inside_only=True)


@pytest.fixture(scope="module", params=ROUTES, ids=["south_east", "north_west"])
def recorded(request):
    track = drive(*request.param, GROUND)
    return track, *scan_drive(build_world(HANGAR), track, LIDAR, SENSORS["livox_mid360"], np.random.default_rng(1))


def refine(hangar, recorded, seed, cfg=SYSTEM["robot_localization"]):
    track, local, seconds = recorded
    rng = np.random.default_rng(seed)
    rolled = odometry(track, ERRORS, drive_errors(ERRORS, rng), rng)
    start = track[0, 1:4] + rng.normal(0, [PARKED["position_m"], PARKED["position_m"], np.radians(PARKED["angle_deg"])])
    path, info = refine_path(hangar, local, seconds, rolled, start, PARKED, ERRORS, LIDAR["height_m"], cfg)
    return dead_reckon(start, rolled), path, info


def test_perfect_odometry_gives_the_true_path():
    track, rng = drive(*ROUTES[0], GROUND), np.random.default_rng(0)
    worst_mm, worst_deg = path_error(dead_reckon(track[0, 1:4], odometry(track, PERFECT, drive_errors(PERFECT, rng), rng)), track)
    assert worst_mm < 1e-3 and worst_deg < 1e-6


def test_map_matching_removes_the_drift(hangar, recorded):
    for seed in range(3):
        reckoned, path, info = refine(hangar, recorded, seed)
        assert path_error(reckoned, recorded[0])[0] > 200      # the drift is real ...
        worst_mm, worst_deg = path_error(path, recorded[0])
        assert worst_mm < 80 and worst_deg < 0.5               # ... and gone
        assert info["icp_accepted"] and info["map_rms_after_mm"] < info["map_rms_before_mm"]


def test_no_improvement_keeps_odometry(hangar, recorded):
    reckoned, path, info = refine(hangar, recorded, 0, {**SYSTEM["robot_localization"], "passes": []})
    assert not info["icp_accepted"]
    assert np.array_equal(path, reckoned)


def test_inside_map_never_matches_the_outside_of_a_wall(hangar):
    """40.45 m east is nearer to the wall's outside (40.5) than to its inside (40.0)."""
    point = np.array([[40.45, 0.0, 2.0]])
    assert hangar.closest(point)[0][0, 0] == pytest.approx(40.0, abs=0.01)
    assert HangarMap(HANGAR).closest(point)[0][0, 0] == pytest.approx(40.5, abs=0.01)
