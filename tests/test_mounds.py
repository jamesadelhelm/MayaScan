"""Prominence mound detector on synthetic terrain."""
import math

import numpy as np
import pytest

from mayascan.mounds import MoundSettings, convexity, detect_mounds, fill_nodata

SIZE = 200


def grid():
    return np.mgrid[0:SIZE, 0:SIZE].astype(float)


def gaussian(y, x, row, col, height, sigma):
    return height * np.exp(-((x - col) ** 2 + (y - row) ** 2) / (2 * sigma**2))


def near(mounds, row, col, tol=3.0):
    return [m for m in mounds if math.hypot(m.row - row, m.col - col) <= tol]


def test_convexity_is_zero_on_a_steep_plane():
    y, x = grid()
    plane = (0.3 * x - 0.2 * y).astype(np.float32)
    c = convexity(plane, 8.0)
    assert np.abs(c[20:-20, 20:-20]).max() < 1e-3


def test_mound_on_level_ground_scores_its_height_and_half_height_footprint():
    y, x = grid()
    dtm = (100 + gaussian(y, x, 100, 100, 1.0, 5.0)).astype(np.float32)
    mounds = detect_mounds(dtm, 1.0)
    assert len(mounds) == 1
    m = mounds[0]
    assert abs(m.row - 100) < 1 and abs(m.col - 100) < 1
    assert 0.85 < m.prominence_m <= 1.0  # 1 m smoothing trims the top slightly
    # Half-height contour of a Gaussian: radius sigma * sqrt(2 ln 2).
    expected_area = math.pi * (5.0 * math.sqrt(2 * math.log(2))) ** 2
    assert m.area_m2 == pytest.approx(expected_area, rel=0.2)
    assert m.elongation < 1.1
    shape = m.shape_metrics(1.0)
    assert shape["compactness"] > 0.8 and shape["solidity"] > 0.9
    ring = m.footprint_ring()
    assert ring[0] == ring[-1] and len(ring) > 8


def test_mound_on_a_hillslope_is_found():
    y, x = grid()
    dtm = (100 + 0.03 * x + gaussian(y, x, 100, 100, 1.0, 5.0)).astype(np.float32)
    found = near(detect_mounds(dtm, 1.0), 100, 100)
    assert len(found) == 1
    assert 0.4 < found[0].prominence_m < 0.8  # the uphill saddle is higher than on level ground


def test_ranked_highest_first_and_low_bumps_dropped():
    y, x = grid()
    dtm = 50 + gaussian(y, x, 60, 60, 0.6, 4.0) + gaussian(y, x, 140, 140, 2.0, 6.0)
    dtm += gaussian(y, x, 60, 140, 0.15, 4.0)  # under the 0.3 m default
    mounds = detect_mounds(dtm.astype(np.float32), 1.0)
    assert [(round(m.row), round(m.col)) for m in mounds] == [(140, 140), (60, 60)]
    assert mounds[0].prominence_m > mounds[1].prominence_m


def test_ridge_running_off_the_tile_is_not_a_mound():
    y, x = grid()
    dtm = (100 + 1.5 * np.exp(-((x - 100) ** 2) / (2 * 4.0**2))).astype(np.float32)
    assert detect_mounds(dtm, 1.0) == []


def test_bluff_spur_is_not_a_mound():
    """A tongue sloping down from a plateau is convex at its tip but joins higher ground."""
    y, x = grid()
    plateau = np.clip(10.0 - 1.0 * (y - 80), 0.0, 10.0)
    crest = np.clip(10.0 - 0.2 * (y - 80), 0.0, 10.0)
    tongue = np.where(y > 80, crest * np.exp(-((x - 100) ** 2) / (2 * 8.0**2)), 0.0)
    dtm = np.maximum(plateau, tongue).astype(np.float32)
    assert convexity(dtm, 12.0)[100:130, 95:105].max() > 0.5  # it does look convex
    assert detect_mounds(dtm, 1.0) == []


def test_pit_is_not_a_mound():
    y, x = grid()
    dtm = (100 - gaussian(y, x, 100, 100, 1.5, 6.0)).astype(np.float32)
    assert detect_mounds(dtm, 1.0) == []


def test_nodata_gap_next_to_a_mound():
    y, x = grid()
    dtm = (100 + gaussian(y, x, 100, 100, 1.0, 5.0)).astype(np.float32)
    dtm[:, 130:150] = np.nan
    assert len(near(detect_mounds(dtm, 1.0), 100, 100)) == 1


def test_coarser_raster_skips_scales_below_two_pixels():
    y, x = np.mgrid[0:100, 0:100].astype(float)
    dtm = (100 + gaussian(y, x, 50, 50, 1.5, 3.0)).astype(np.float32)  # 2 m cells: sigma 6 m
    found = near(detect_mounds(dtm, 2.0), 50, 50, tol=2)
    assert len(found) == 1 and found[0].scale_m >= 5


def test_min_prominence_setting():
    y, x = grid()
    dtm = (100 + gaussian(y, x, 100, 100, 0.5, 5.0)).astype(np.float32)
    assert detect_mounds(dtm, 1.0, MoundSettings(min_prominence_m=0.6)) == []
    assert len(detect_mounds(dtm, 1.0, MoundSettings(min_prominence_m=0.2))) == 1


def test_fill_nodata():
    a = np.array([[1.0, np.nan], [np.nan, 4.0]], dtype=np.float32)
    assert np.isfinite(fill_nodata(a)).all()
    with pytest.raises(ValueError):
        fill_nodata(np.full((3, 3), np.nan, dtype=np.float32))
