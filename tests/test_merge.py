"""Merging: noise is flattened onto planes, and shape that is not noise stays."""
import numpy as np

from pipeline.merge import merge
from run import load_config

CFG = load_config()[1]["merge"]


def sheet(rng, height, sigma, n=40_000, size=2.0):
    """One sensor's returns from a flat square at this height, with range noise straight up and down."""
    points = np.column_stack([rng.uniform(0, size, (n, 2)), height + rng.normal(0, sigma, n)])
    return points.astype(np.float32), np.linspace(0, 1, n), np.full(n, sigma)


def inner(points):   # without the rim, where a plane has neighbours on one side only
    return points[((points[:, :2] > 0.3) & (points[:, :2] < 1.7)).all(axis=1)]


def test_noise_on_a_flat_surface_is_flattened():
    points, tags, when = merge([sheet(np.random.default_rng(0), 1.0, 0.03)], CFG)
    off = inner(points)[:, 2] - 1
    assert np.sqrt((off**2).mean()) < 0.02             # 30 mm went in
    assert len(points) == len(tags) == len(when) and when.max() <= 1


def test_close_returns_count_more_than_far_ones():
    """The far sensor is 2.5 times less precise and 3 cm too high: the surface must stay near the close sensor's one."""
    rng = np.random.default_rng(1)
    points, *_ = merge([sheet(rng, 1.0, 0.03), sheet(rng, 1.03, 0.075)], CFG)
    assert abs(np.median(inner(points)[:, 2]) - 1) < 0.008   # equal weights give 1.014


def test_two_sides_of_a_thin_part_do_not_collapse():
    """Two sheets 20 cm apart are not noise of 3 cm, so both stay at their height."""
    rng = np.random.default_rng(2)
    points, *_ = merge([sheet(rng, 1.0, 0.03), sheet(rng, 1.2, 0.03)], CFG)
    height = inner(points)[:, 2]
    assert ((height > 1.08) & (height < 1.12)).mean() < 0.02
    assert (height < 1.1).mean() > 0.3 and (height > 1.1).mean() > 0.3


def test_nothing_or_only_stray_returns_give_an_empty_cloud():
    nothing = (np.empty((0, 3), np.float32), np.empty(0), np.empty(0))
    stray = (np.array([[0, 0, 1], [9, 9, 1]], np.float32), np.zeros(2), np.full(2, 0.03))
    for parts in ([nothing], [nothing, stray]):
        points, tags, when = merge(parts, CFG)
        assert points.shape == (0, 3) and len(tags) == len(when) == 0
