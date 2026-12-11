"""Scorer must reproduce GMR's published score card for their sample run."""
from eval.score import score


def test_matches_gmr_sample_card():
    r = score("data/gmr_sample_scan.ply", "data/b787_10.stl")
    assert r["points"] == 297_459
    assert abs(r["coverage"][0.100] - 0.109) < 0.002
    assert abs(r["coverage"][0.003] - 0.0013) < 0.0005
    assert abs(r["coverage_by_sensor"][1][0.100] - 0.108) < 0.002
    assert abs(r["area_m2"] - 2128) < 2
