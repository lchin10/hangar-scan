"""Avia simulator: noise grows with range, outliers, FOV and blind zone match config/sensors.yaml."""
import numpy as np
import open3d as o3d
import pytest

from run import load_config
from sim.avia import build_scene, look_at, mount_position, scan

SPEC = load_config()[0]["livox_avia"]


def wall_scene(x):
    """One huge square wall at distance x on the +x axis."""
    v = np.array([[x, -1e3, -1e3], [x, 1e3, -1e3], [x, 1e3, 1e3], [x, -1e3, 1e3]], np.float32)
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(v)
    mesh.triangle.indices = o3d.core.Tensor(np.array([[0, 1, 2], [0, 2, 3]], np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    return scene


def run_wall(x, n=200_000):
    pose = np.eye(4)
    pose[:3, :3] = look_at([0, 0, 0], [1, 0, 0])
    return scan(wall_scene(x), pose, SPEC, n, np.random.default_rng(1))


def narrow(p, max_angle_deg=5):
    """Returns near the centre line, where the wall is at almost one range."""
    off_axis = np.degrees(np.arccos(p[:, 0] / np.linalg.norm(p, axis=1)))
    return p[off_axis < max_angle_deg]


@pytest.mark.parametrize("x, expected_sigma", [(10.0, 0.03), (20.0, 0.03), (60.0, 0.09)])
def test_range_noise_grows_with_range(x, expected_sigma):
    p = narrow(run_wall(x))
    err = np.linalg.norm(p, axis=1) - x / (p[:, 0] / np.linalg.norm(p, axis=1))
    core = err[np.abs(err) < 6 * expected_sigma]   # leaves out the 0.3% outliers
    assert abs(core.mean()) < 0.005
    assert core.std() == pytest.approx(expected_sigma, rel=0.1)


def test_outlier_fraction_lands_in_front():
    p = run_wall(50.0)
    r = np.linalg.norm(p, axis=1)
    true_range = 50.0 / (p[:, 0] / r)
    outliers = r < true_range - 6 * SPEC["noise"]["range_m"] * true_range / SPEC["noise"]["range_ref_m"]
    assert outliers.mean() == pytest.approx(SPEC["noise"]["outlier_fraction"], rel=0.2)


def test_points_stay_inside_fov_and_every_beam_returns():
    p = run_wall(20.0)
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    el = np.degrees(np.arcsin(p[:, 2] / np.linalg.norm(p, axis=1)))
    assert np.abs(az).max() <= SPEC["fov_deg"]["horizontal"] / 2 + 1e-3
    assert np.abs(el).max() <= SPEC["fov_deg"]["vertical"] / 2 + 1e-3
    assert len(p) == 200_000


def test_no_returns_inside_blind_zone():
    assert len(run_wall(SPEC["range_m"]["min"] / 2)) == 0


def test_rail_mounts():
    assert mount_position({"name": "n", "wall": "N", "at": 13.3, "deck": 6}) == pytest.approx([13.3, 34.2, 7.35])
    assert mount_position({"name": "sw", "wall": "SW", "deck": 12}) == pytest.approx([-38.2, -34.2, 13.35])
    with pytest.raises(AssertionError):
        mount_position({"name": "off", "wall": "E", "at": 40, "deck": 12})


@pytest.mark.parametrize("content", [None, b"", b"junk"])   # None: the file does not exist
def test_bad_mesh_file_gives_clear_error(tmp_path, content):
    path = tmp_path / "object.stl"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(ValueError, match="no triangles"):
        build_scene(path)
