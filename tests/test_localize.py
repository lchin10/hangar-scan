"""Pipeline localization: survey prior + ICP onto the hangar map recovers a mount's orientation."""
import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.localize import HangarMap, refine_pose
from run import HANGAR, load_config, perturb, pose_error
from sim.avia import build_scene, mount_pose, scan

SENSORS, SYSTEM, LAYOUTS = load_config()
SURVEY = SYSTEM["fixed_scanners"]["survey_error"]


def test_icp_corrects_survey_orientation():
    unit = LAYOUTS["mixed10"][0]
    truth = mount_pose(unit)
    prior = perturb(truth, SURVEY, np.random.default_rng(3))
    local = scan(build_scene(HANGAR), truth, SENSORS["livox_avia"], 1_000_000, np.random.default_rng(4))
    estimate, info = refine_pose(HangarMap(HANGAR), local, prior, SURVEY, SYSTEM["localization"])
    assert info["icp_accepted"]
    assert pose_error(estimate, truth)[1] < 0.02                     # deg, from ~0.3
    assert pose_error(estimate, truth)[0] == pose_error(prior, truth)[0]   # position stays at the survey


def test_bad_result_falls_back_to_survey():
    """A unit that sees nothing on the map: ICP cannot improve the fit, so the survey pose is kept."""
    prior = mount_pose(LAYOUTS["mixed10"][0])
    sky = np.random.default_rng(0).uniform([5, -2, -2], [9, 2, 2], (1000, 3)).astype(np.float32)
    # 1000 returns 5-9 m in front of the sensor, in empty air: every map distance is past the cap
    estimate, info = refine_pose(HangarMap(HANGAR), sky, prior, SURVEY, dict(SYSTEM["localization"], icp_stride=1))
    assert not info["icp_accepted"]
    assert np.array_equal(estimate, prior)
