"""Prominence and dome-fit mound detector on synthetic terrain."""
import math

import numpy as np
import pytest

from mayascan.mounds import MoundSettings, best_dome, detect_mounds, fill_nodata

SIZE = 200


def grid():
    return np.mgrid[0:SIZE, 0:SIZE].astype(float)


def gaussian(y, x, row, col, height, sigma):
    return height * np.exp(-((x - col) ** 2 + (y - row) ** 2) / (2 * sigma**2))


def near(mounds, row, col, tol=3.0):
    return [m for m in mounds if math.hypot(m.row - row, m.col - col) <= tol]


def dome(y, x, row, col, height, radius):
    d = np.hypot(y - row, x - col)
    return np.where(d < radius, height * np.cos(np.pi * d / (2 * radius)) ** 2, 0.0)


def noise(sd=0.03, seed=0):
    return np.random.default_rng(seed).normal(0.0, sd, (SIZE, SIZE))


def test_dome_fit_is_zero_on_a_steep_plane_and_curved_ground():
    y, x = grid()
    ground = 0.3 * x - 0.2 * y + 0.002 * (x - 100) ** 2 - 0.001 * (x - 100) * (y - 100)
    height, _, _ = best_dome(ground, 1.0, (4.0, 8.0))
    assert np.abs(height[30:-30, 30:-30]).max() < 1e-3


def test_dome_fit_reaches_the_raster_edge_and_is_the_same_in_row_blocks(monkeypatch):
    import mayascan.mounds as mounds

    y, x = grid()
    ground = 40.0 + 0.2 * x + 0.1 * y + dome(y, x, 8, 100, 0.6, 5.0) + noise()
    height, fit, _ = best_dome(ground, 1.0, (4.0, 6.0))
    assert height[8, 100] == pytest.approx(0.6, abs=0.06)  # a mound 8 m from the edge
    assert np.abs(height[30:, :]).max() < 0.1  # no false relief from the edge
    monkeypatch.setattr(mounds, "_BLOCK_ROWS", 37)
    blocked, _, _ = best_dome(ground, 1.0, (4.0, 6.0))
    assert np.abs(blocked - height).max() < 1e-4


def test_dome_fit_measures_a_mound_on_a_slope():
    y, x = grid()
    height, fit, radius = best_dome(0.15 * x + dome(y, x, 100, 100, 0.7, 6.0) + noise(), 1.0, (4.0, 6.0, 8.0))
    assert height[100, 100] == pytest.approx(0.7, abs=0.05)
    assert radius[100, 100] == 6.0 and fit[100, 100] > 10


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


def test_mound_on_a_steep_hillslope_is_found_by_the_dome_fit():
    y, x = grid()
    dtm = (100 + 0.12 * x + dome(y, x, 100, 100, 0.6, 6.0) + noise()).astype(np.float32)
    found = near(detect_mounds(dtm, 1.0), 100, 100)
    assert len(found) == 1
    m = found[0]
    assert m.source == "dome" and m.prominence_m == 0.0
    assert m.score_m == pytest.approx(0.6, abs=0.06)
    assert m.area_m2 == pytest.approx(math.pi * 3.0**2, rel=0.25)  # half-height contour of a cos² dome: radius 3 m
    assert detect_mounds(dtm, 1.0, MoundSettings(min_dome_fit=0)) == []


def test_mound_row_on_a_sloping_ridge_crest():
    """Conical mounds strung along a ridge that descends to the east, as at Effigy Mounds."""
    y, x = grid()
    dtm = 100 - 0.08 * x - 0.01 * (y - 100) ** 2 + noise()
    for col in (60, 90, 120, 150):
        dtm += dome(y, x, 100, col, 0.5, 5.0)
    found = detect_mounds(dtm.astype(np.float32), 1.0)
    assert sorted(round(m.col / 10) * 10 for m in found) == [60, 90, 120, 150]
    assert all(abs(m.row - 100) < 2 for m in found)


def test_summit_keeps_prominence_and_records_its_dome():
    y, x = grid()
    dtm = (100 + dome(y, x, 100, 100, 1.0, 6.0) + noise()).astype(np.float32)
    (m,) = detect_mounds(dtm, 1.0)
    assert m.source == "summit" and m.dome_accepted
    assert 0.8 < m.prominence_m <= 1.05  # 1 m smoothing trims the peak
    assert m.dome_m == pytest.approx(1.0, abs=0.08)


def test_ranked_highest_first_and_low_bumps_dropped():
    y, x = grid()
    dtm = 50 + gaussian(y, x, 60, 60, 0.6, 4.0) + gaussian(y, x, 140, 140, 2.0, 6.0)
    dtm += gaussian(y, x, 60, 140, 0.15, 4.0)  # under the 0.3 m default
    mounds = detect_mounds(dtm.astype(np.float32), 1.0)
    assert [(round(m.row), round(m.col)) for m in mounds] == [(140, 140), (60, 60)]
    assert mounds[0].prominence_m > mounds[1].prominence_m


def test_ridge_running_off_the_tile_is_not_a_mound():
    y, x = grid()
    dtm = (100 + 0.05 * y + 1.5 * np.exp(-((x - 100) ** 2) / (2 * 4.0**2)) + noise()).astype(np.float32)
    assert detect_mounds(dtm, 1.0) == []


def test_bluff_spur_is_not_a_mound():
    """A tongue sloping down from a plateau is convex at its tip but joins higher ground."""
    y, x = grid()
    plateau = np.clip(10.0 - 1.0 * (y - 80), 0.0, 10.0)
    crest = np.clip(10.0 - 0.2 * (y - 80), 0.0, 10.0)
    tongue = np.where(y > 80, crest * np.exp(-((x - 100) ** 2) / (2 * 8.0**2)), 0.0)
    dtm = (np.maximum(plateau, tongue) + noise()).astype(np.float32)
    assert detect_mounds(dtm, 1.0) == []


def test_bluff_edge_is_not_a_mound():
    y, x = grid()
    dtm = (100 + np.where(y < 100, 0.02 * x, 0.02 * x - 0.5 * (y - 100)) + noise()).astype(np.float32)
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


def test_coarser_raster_skips_dome_radii_below_one_and_a_half_cells():
    y, x = np.mgrid[0:100, 0:100].astype(float)
    dtm = (100 + gaussian(y, x, 50, 50, 1.5, 3.0)).astype(np.float32)  # 2 m cells: sigma 6 m
    found = near(detect_mounds(dtm, 2.0), 50, 50, tol=2)
    assert len(found) == 1 and found[0].dome_radius_m >= 4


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
