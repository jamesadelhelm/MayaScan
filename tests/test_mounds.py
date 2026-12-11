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


def test_dome_fit_uses_only_windows_on_data_and_is_the_same_in_row_blocks(monkeypatch):
    import mayascan.mounds as mounds

    y, x = grid()
    ground = 40.0 + 0.2 * x + 0.1 * y + dome(y, x, 8, 60, 0.6, 4.0) + dome(y, x, 16, 140, 0.6, 4.0) + noise()
    height, fit, radius = best_dome(ground, 1.0, (4.0, 6.0))
    assert height[8, 60] == 0.0  # 8 m from the edge no window fits: nothing is invented past the edge
    assert height[16, 140] == pytest.approx(0.6, abs=0.06) and radius[16, 140] == 4.0  # a 10 m window fits
    assert np.abs(height[30:, :]).max() < 0.1
    monkeypatch.setattr(mounds, "_BLOCK_ROWS", 37)
    blocked, _, _ = best_dome(ground, 1.0, (4.0, 6.0))
    assert np.abs(blocked - height).max() < 1e-4


def test_dome_fit_does_not_depend_on_where_the_raster_or_its_data_ends():
    y, x = grid()
    ground = 40.0 + 0.3 * x - 0.1 * y + 0.001 * (x - 90) ** 2 + dome(y, x, 100, 40, 0.5, 6.0) + noise()
    radii = (3.0, 4.0, 6.0, 8.0)
    full = best_dome(ground, 1.0, radii)
    cut = best_dome(ground[:, 20:], 1.0, radii)  # the raster ends 20 m west of the mound
    holed = ground.copy()
    holed[:, :20] = np.nan  # the same edge as a band of nodata, as in a survey tile
    filled = best_dome(fill_nodata(holed), 1.0, radii, inside=np.isfinite(holed))
    # A raster edge and a band of nodata are treated alike.
    for b, c in zip(cut, filled):
        assert np.allclose(b, c[:, 20:], atol=1e-4)
    # Wherever the same radius wins, the cut raster gives the full raster's answer.
    assert cut[0][100, 20] == pytest.approx(0.5, abs=0.06)  # the mound is still found, by a window that fits
    same = (cut[2] == full[2][:, 20:]) & (cut[2] > 0)
    assert same.mean() > 0.5
    assert np.allclose(cut[0][same], full[0][:, 20:][same], atol=1e-3)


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



def test_a_spike_too_steep_for_earth_is_not_a_dome():
    """A 2 m bump 3 m across on a slope (a boulder, stump or void edge) fits a dome well, but no mound is that steep."""
    y, x = grid()
    slope = 100 + 0.12 * x + noise()
    found = near(detect_mounds((slope + dome(y, x, 100, 100, 2.0, 3.0)).astype(np.float32), 1.0), 100, 100)
    assert not [m for m in found if m.source == "dome"]
    found = near(detect_mounds((slope + dome(y, x, 100, 100, 1.2, 4.0)).astype(np.float32), 1.0), 100, 100)
    assert [m.source for m in found] == ["dome"]  # a steep real mound: 1.2 m high, 4 m radius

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


def test_detection_is_the_same_where_the_raster_ends_and_where_the_data_ends():
    y, x = grid()
    rng = np.random.default_rng(3)
    ground = 30.0 + 0.01 * x + 2.0 * np.sin(y / 23.0) + noise(0.02, 4)
    for _ in range(25):  # mounds and domes everywhere, some close to the western edge
        r, c = rng.uniform(15, SIZE - 15, 2)
        ground += dome(y, x, r, c, rng.uniform(0.3, 1.0), rng.uniform(3, 7))
    ground += dome(y, x, 108, 46, 0.8, 4.0)  # a summit 6 m from the edge of the data, on level ground
    ground += dome(y, x, 170, 58, 0.6, 5.0)  # a mound on the slope 18 m from it
    ground[60:64, 90:95] = np.nan  # a gap inside the data stays a gap in both
    cut = ground[:, 40:]
    padded = ground.copy()
    padded[:, :40] = np.nan  # the same edge of the data, as in a survey tile with overlap
    a = detect_mounds(cut, 1.0)
    b = detect_mounds(padded, 1.0)
    key = lambda m: (m.peak_row, m.peak_col, round(m.prominence_m, 4), round(m.dome_m, 4), m.source)  # noqa: E731
    assert len(a) > 10
    assert sorted(key(m) for m in a) == sorted((r, c - 40, p, d, s) for r, c, p, d, s in map(key, b))


def test_regularity_favours_round_centred_footprints_over_lobed_lopsided_ones():
    y, x = grid()
    round_mound = gaussian(y, x, 60, 60, 1.0, 5.0)
    # a knoll with a spur: a lobe off one side pulls the footprint away from the top
    lobed = gaussian(y, x, 140, 140, 1.0, 5.0) + gaussian(y, x, 140, 152, 0.7, 4.0) + gaussian(y, x, 150, 140, 0.6, 3.0)
    mounds = detect_mounds(round_mound + lobed + noise(0.005), 1.0, MoundSettings())
    (r,) = near(mounds, 60, 60)
    (k,) = near(mounds, 140, 140, tol=6.0)
    assert r.regularity(1.0) > 0.8
    assert k.regularity(1.0) < 0.75 * r.regularity(1.0)
    assert 0.0 <= k.regularity(1.0) <= 1.0


def test_linear_mound_with_its_top_off_centre_stays_regular():
    y, x = grid()
    # a 40 m linear mound whose crest rises gently toward one end
    along = np.clip((x - 80) / 40, 0, 1)
    ridge = np.where((x >= 80) & (x <= 120), (0.8 + 0.2 * along) * np.exp(-((y - 100) ** 2) / (2 * 3.0**2)), 0.0)
    ends = np.exp(-np.minimum(np.abs(x - 80), np.abs(x - 120)) ** 2 / 8.0) * (1 - ((x >= 80) & (x <= 120)))
    dtm = ridge + ends * 0.8 * np.exp(-((y - 100) ** 2) / (2 * 3.0**2)) + noise(0.005)
    (m,) = near(detect_mounds(dtm, 1.0, MoundSettings()), 100, 100, tol=8.0)
    assert m.elongation > 3 and abs(m.peak_col - m.col) > 10  # long, with its top near one end
    assert m.regularity(1.0) > 0.7


def test_narrow_bumps_in_rough_ground_are_dropped_and_mounds_kept():
    y, x = grid()
    rng = np.random.default_rng(3)
    dtm = 50 + 0.02 * x + noise(0.005)
    mounds = ((60, 60, 0.6, 3.5), (140, 140, 1.0, 5.0), (60, 140, 0.7, 3.0))  # 7-12 m across
    bumps = [(int(r), int(c)) for r, c in rng.integers(20, 180, (80, 2))
             if min(math.hypot(r - mr, c - mc) for mr, mc, _, _ in mounds) > 15]
    for r, c in bumps:  # 0.8 m bumps about 2.5 m across at half height: rough ground, tree throws
        dtm += gaussian(y, x, r, c, 0.8, 1.1)
    for r, c, h, s in mounds:
        dtm += gaussian(y, x, r, c, h, s)
    kept = detect_mounds(dtm, 1.0, MoundSettings(min_dome_fit=0.0, min_retention=0.4))
    for r, c in ((60, 60), (140, 140), (60, 140)):
        assert near(kept, r, c), (r, c)
        assert near(kept, r, c)[0].retention > 0.5
    everything = detect_mounds(dtm, 1.0, MoundSettings(min_dome_fit=0.0, min_retention=0.0))
    narrow = [m for m in everything if m.retention < 0.4]
    assert len(narrow) >= 20 and len(kept) <= len(everything) - len(narrow)


def test_through_ridge_marks_embankments_not_mounds_or_mound_rows():
    y, x = grid()
    dtm = 50 + 0.01 * y + noise(0.005)
    # a road embankment: 1.5 m high, running right across the raster, rising 0.6 m where it crosses something
    dtm += np.exp(-((y - 40) ** 2) / (2 * 3.0**2)) * (1.5 + 0.6 * np.exp(-((x - 100) ** 2) / (2 * 10.0**2)))
    dtm += dome(y, x, 100, 40, 1.0, 8)  # an isolated round mound
    ridge = np.exp(-((y - 100) ** 2) / (2 * 3.0**2)) * np.clip(1 - np.abs(x - 120) / 20, 0, 1) ** 0.3
    dtm += np.where((x >= 100) & (x <= 140), 0.9 * ridge, 0.0)  # a 40 m linear mound that ends
    for col in (60, 85, 110, 135):  # a row of round mounds 25 m apart
        dtm += dome(y, x, 160, col, 0.8, 7)
    mounds = detect_mounds(dtm, 1.0, MoundSettings())
    (road,) = near(mounds, 40, 100, tol=15.0)
    assert road.through_ridge > 0.6
    assert near(mounds, 100, 40)[0].through_ridge < 0.2
    assert near(mounds, 100, 120, tol=15.0)[0].through_ridge < 0.3
    row = [m for m in mounds if abs(m.peak_row - 160) <= 3 and 50 <= m.peak_col <= 145]
    assert len(row) == 4 and max(m.through_ridge for m in row) < 0.3



def test_through_ridge_does_not_depend_on_where_the_raster_stops():
    y, x = grid()
    dtm = 50 + 0.01 * y + noise(0.005)
    dtm += np.exp(-((y - 40) ** 2) / (2 * 3.0**2)) * (1.5 + 0.6 * np.exp(-((x - 100) ** 2) / (2 * 10.0**2)))
    dtm += dome(y, x, 120, 100, 1.0, 8)
    cut = dtm[:, 82:]  # the hump on the embankment ends up 18 m from the raster's left edge
    padded = np.full((cut.shape[0], cut.shape[1] + 30), np.nan)
    padded[:, 30:] = cut  # the same data inside a larger raster, as in a survey tile
    a = {(m.peak_row, m.peak_col): m.through_ridge for m in detect_mounds(cut, 1.0, MoundSettings())}
    b = {(m.peak_row, m.peak_col - 30): m.through_ridge for m in detect_mounds(padded, 1.0, MoundSettings())}
    assert a and a == b
    assert any(abs(r - 40) <= 3 and c < 30 for r, c in a)  # the hump near the edge is among them


def test_ridge_demotion_leaves_mounds_alone_and_lowers_ridges():
    from mayascan.mounds import ridge_demoted

    assert ridge_demoted(2.0, 0.0) == 2.0 and ridge_demoted(2.0, 0.3) == 2.0
    assert ridge_demoted(2.0, 0.8) == pytest.approx(2.0 / math.e)
    assert ridge_demoted(2.0, 1.3) < ridge_demoted(2.0, 0.8) < ridge_demoted(2.0, 0.5) < 2.0


def capsule(y, x, row, col0, col1, height, radius, along_rows=False):
    """A linear mound with a level crest from col0 to col1 on ``row`` (or rows, if along_rows)."""
    u, v = (y, x) if along_rows else (x, y)
    d = np.hypot(np.clip(np.maximum(col0 - u, u - col1), 0, None), v - row)
    return np.where(d < radius, height * np.cos(np.pi * d / (2 * radius)) ** 2, 0.0)


def test_linear_mounds_on_a_slope_are_found_and_embankments_are_not():
    y, x = grid()
    dtm = 50 + 0.10 * y + noise(0.01)  # a 10% slope: neither linear mound is a summit
    dtm += capsule(y, x, 50, 50, 95, 0.7, 5)  # 45 m long, along the contour
    dtm += capsule(y, x, 150, 95, 140, 0.7, 5, along_rows=True)  # 45 m long, down the slope
    dtm += capsule(y, x, 175, -50, 250, 1.2, 4)  # an embankment across the whole raster
    mounds = detect_mounds(dtm, 1.0, MoundSettings())

    def on_crest(row0, row1, col0, col1):
        return [m for m in mounds if row0 - 4 <= m.peak_row <= row1 + 4 and col0 - 4 <= m.peak_col <= col1 + 4]

    across, down = on_crest(50, 50, 50, 95), on_crest(95, 140, 150, 150)
    assert across and down
    assert {m.source for m in across + down} == {"linear"}
    m = max(across, key=lambda m: m.linear_m)
    assert 0.5 < m.linear_m < 0.9 and 35 < m.crest_length_m < 60 and m.score_m == m.linear_m
    assert m.outline is not None and m.elongation > 2.5  # outlined along its crest
    assert not [m for m in on_crest(175, 175, 0, 199) if m.source == "linear"]
    off = MoundSettings(min_linear_fit=0.0)
    assert not [m for m in detect_mounds(dtm, 1.0, off) if m.source == "linear"]


def test_orthonormal_ridge_fit_matches_plain_least_squares_in_every_orientation():
    from mayascan import mounds as M

    y, x = grid()
    z = 0.05 * x - 0.02 * y + 0.0004 * (x - 90) ** 2 + capsule(y, x, 100, 60, 140, 0.8, 5) + noise(0.02)
    z = z - z.mean()
    spectra = M._Spectra(z, 30)
    signs = set()
    for k in range(M.LINEAR_THETAS):
        for r in M.LINEAR_RADII_M:
            mask, cols, inv = M._ridge_design(r, math.pi * k / M.LINEAR_THETAS, M.LINEAR_ALONG_M)
            kernels, r_last = M._orthonormal(mask, cols)
            signs.add(r_last > 0)
            plain = M._template_fit(z, mask, cols, inv)
            fast = M._orthonormal_fit(spectra, mask, kernels, r_last)
            for a, b in zip(plain, fast):
                np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-5)
    assert signs == {True, False}  # both signs of R's last entry occur, and both give the same fit


def test_ridge_fit_gives_the_same_answer_on_any_number_of_threads():
    from mayascan import mounds as M

    y, x = grid()
    z = 50 + 0.08 * y + capsule(y, x, 60, 40, 90, 0.7, 5) + capsule(y, x, 150, 100, 140, 0.6, 4, along_rows=True)
    z = z + noise(0.02)
    try:
        M.set_threads(1)
        one = M.best_ridge(z, 1.0)
        M.set_threads(4)
        four = M.best_ridge(z, 1.0)
    finally:
        M.set_threads(None)
    for a, b in zip(one, four):
        assert np.array_equal(a, b, equal_nan=True)


def test_a_steep_faced_knoll_ranks_below_a_lower_barrow_even_on_a_hillside():
    from mayascan.mounds import rank_height

    y, x = grid()
    hill = 0.3 * x  # a 30% hillside
    barrow = dome(y, x, 60, 100, 1.5, 9.0)
    d = np.hypot(y - 140, x - 100)
    knoll = 3.0 / (1 + np.exp((d - 6.0) / 0.4))  # a bedrock knob twice as high, with near-vertical sides
    found = detect_mounds(hill + barrow + knoll + noise(0.01), 1.0)
    (m_barrow,) = near(found, 60, 100, tol=4)
    (m_knoll,) = near(found, 140, 100, tol=4)
    assert m_barrow.flank_slope < 0.4 < m_knoll.flank_slope
    assert rank_height(m_barrow) == rank_height(m_barrow, steep_demotion=False)  # the barrow is left alone
    assert m_knoll.score_m > m_barrow.score_m and rank_height(m_knoll) < rank_height(m_barrow)
    assert rank_height(m_knoll, False, False, False) == m_knoll.score_m  # --rank-by-height: height alone


def test_steep_demotion_keeps_a_floor_for_tall_built_faces():
    from mayascan.mounds import STEEP_DEMOTE_FLOOR, steep_demoted

    assert steep_demoted(1.0, 0.3) == 1.0  # flanks like an earth mound's: left alone
    assert 0.3 < steep_demoted(1.0, 0.6) < 1.0
    # a 5 m tumulus with a near-vertical revetment ranks as a 1.5 m mound, still near the top of the list
    assert steep_demoted(5.0, 1.5) == 5.0 * STEEP_DEMOTE_FLOOR == 1.5


def test_likeness_prefers_a_barrow_to_a_steep_knoll_of_the_same_height():
    from mayascan.likeness import model
    from mayascan.mounds import rank_height

    y, x = grid()
    barrow = dome(y, x, 60, 100, 1.5, 9.0)
    d = np.hypot(y - 140, x - 100)
    knoll = 1.5 / (1 + np.exp((d - 6.0) / 0.4))  # same height, near-vertical sides
    found = detect_mounds(barrow + knoll + noise(0.01), 1.0)
    (m_barrow,) = near(found, 60, 100, tol=4)
    (m_knoll,) = near(found, 140, 100, tol=4)
    assert m_barrow.context is not None and set(model().features) <= set(m_barrow.context) | {
        "log_height", "log_area", "log_area_sq", "shape_fit", "retention", "flank_slope", "regularity",
        "ground_roughness", "through_ridge", "log_rank_height", "dome_fit", "is_summit", "is_dome", "is_linear"}
    assert 0.0 < m_knoll.likeness < m_barrow.likeness < 1.0
    assert rank_height(m_barrow) == pytest.approx(rank_height(m_barrow, likeness=False) * m_barrow.likeness)
