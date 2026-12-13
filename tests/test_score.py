"""Scorer must reproduce GMR's published score card for their sample run."""
import numpy as np
import pytest
import trimesh

from eval.score import coverage_over_time, score


def test_matches_gmr_sample_card():
    r = score("data/gmr_sample_scan.ply", "data/b787_10.stl")
    assert r["points"] == 297_459
    assert abs(r["coverage"][0.100] - 0.109) < 0.002
    assert abs(r["coverage"][0.003] - 0.0013) < 0.0005
    assert abs(r["coverage_by_sensor"][1][0.100] - 0.108) < 0.002
    assert abs(r["area_m2"] - 2128) < 2


def test_coverage_grows_with_the_points_seen_so_far(tmp_path):
    """A 2 m plate: left half scanned in the first 3 s, right half at the very end. One point far away covers nothing."""
    trimesh.creation.box((2, 2, 0.001)).export(tmp_path / "plate.stl")
    x, y = np.meshgrid(np.arange(-1, 1.01, 0.05), np.arange(-1, 1.01, 0.05))
    points = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    when = np.where(points[:, 0] < 0, 2.5, 9.7).astype(np.float32)
    points, when = np.vstack([points, [50, 0, 0]]), np.append(when, np.float32(5))
    rows = coverage_over_time(points, when, tmp_path / "plate.stl", 9.7)
    share, count = {t: s for t, s, _ in rows}, {t: n for t, _, n in rows}
    assert rows[0] == [0, 0, 0] and rows[-1][0] == 9.7
    assert share[2] == 0 and share[3] == pytest.approx(0.52, abs=0.03) and share[9] == share[3]   # half, and 10 cm past it
    assert count[4] == count[3] and count[5] == count[4] + 1
    assert rows[-1][1:] == [1, len(points)]


def test_coverage_stays_zero_without_points(tmp_path):
    trimesh.creation.box((1, 1, 1)).export(tmp_path / "box.stl")
    assert coverage_over_time(np.empty((0, 3)), np.empty(0), tmp_path / "box.stl", 2.5)[-1] == [2.5, 0, 0]


def test_most_visible_of_a_closed_box_is_all_but_its_hidden_underside(tmp_path):
    """A 2 m box on the floor: five of six faces, plus the rim of the underside within 100 mm of a side: 1 - 1.8^2 / 24 = 86.5%."""
    from eval.visible import most_visible
    path = tmp_path / "box.stl"
    trimesh.creation.box((2, 2, 2), trimesh.transformations.translation_matrix((0, 0, 1))).export(path)
    seen, above_cut = most_visible(path, 0.628, 0.09, n_samples=5000, directions=300)
    assert seen == pytest.approx(0.865, abs=0.015)
    assert 5 / 6 - 0.02 < above_cut < seen
