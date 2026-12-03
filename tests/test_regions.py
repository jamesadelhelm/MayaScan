import numpy as np
import pytest
from rasterio.transform import from_origin

from mayascan.params import Params
from mayascan.regions import (
    _compute_primary_consensus_support,
    _region_perimeter_pixels,
    _region_solidity,
    detect_candidates,
    detect_regions,
)
from mayascan.terrain import build_multiscale_lrm, compute_slope_degrees

PROFILE = {
    "driver": "GTiff",
    "width": 300,
    "height": 300,
    "count": 1,
    "dtype": "float32",
    "crs": "EPSG:32616",
    "transform": from_origin(282000, 1881000, 1, 1),
}


def test_solidity_of_square_and_l_shape():
    ys, xs = np.where(np.ones((10, 10), dtype=bool))
    assert _region_solidity(xs, ys) == pytest.approx(1.0)

    ell = np.zeros((20, 20), dtype=bool)
    ell[:, :3] = True
    ell[-3:, :] = True
    ys, xs = np.where(ell)
    assert _region_solidity(xs, ys) < 0.6


def test_perimeter_counts_exposed_edges():
    assert _region_perimeter_pixels(np.ones((10, 10), dtype=bool)) == 40


def test_detects_mound_and_measures_shape(tmp_path):
    rr, cc = np.mgrid[:300, :300]
    dtm = 100 + 0.8 * np.exp(-((rr - 150) ** 2 + (cc - 90) ** 2) / (2 * 5**2))
    params = Params(pos_relief_threshold_spec="0.2", consensus_enabled=False)
    lrm = build_multiscale_lrm(dtm.astype("float32"), params)
    slope = compute_slope_degrees(dtm, 1.0)

    regions, density, thresh, _, _ = detect_candidates(lrm, slope, PROFILE, params, tmp_path / "d.tif")

    assert thresh == pytest.approx(0.2)
    assert len(regions) == 1
    r = regions[0]
    assert (r["cy"], r["cx"]) == pytest.approx((150, 90), abs=0.5)
    assert r["aspect"] == pytest.approx(1.0, abs=0.1)
    assert r["peak_offset_ratio"] < 0.1
    assert r["prominence_m"] > 0.1
    assert density.shape == dtm.shape
    assert (tmp_path / "d.tif").exists()


def test_ridge_is_elongated_and_less_compact(tmp_path):
    rr, cc = np.mgrid[:300, :300]
    ridge = 100 + 0.8 * np.exp(-((rr - 150) ** 2) / (2 * 3**2) - ((cc - 150) ** 2) / (2 * 40**2))
    params = Params(pos_relief_threshold_spec="0.2", consensus_enabled=False)
    lrm = build_multiscale_lrm(ridge.astype("float32"), params)
    slope = compute_slope_degrees(ridge, 1.0)
    regions, _ = detect_regions(lrm, slope, PROFILE, params)
    assert max(r["aspect"] for r in regions) > params.max_aspect


def test_consensus_support_requires_overlap():
    primary = np.zeros((40, 40), dtype=int)
    primary[5:15, 5:15] = 1
    primary[25:35, 25:35] = 2
    other = np.zeros_like(primary)
    other[6:14, 6:14] = 1
    regs = [
        {"rid": 1, "x0": 5, "x1": 14, "y0": 5, "y1": 14, "cx": 9.5, "cy": 9.5, "pixels": 100},
        {"rid": 2, "x0": 25, "x1": 34, "y0": 25, "y1": 34, "cx": 29.5, "cy": 29.5, "pixels": 100},
    ]
    other_regs = [{"rid": 1, "cx": 9.5, "cy": 9.5, "pixels": 64}]
    _compute_primary_consensus_support(primary, regs, [(other, other_regs)], match_radius_pix=12)
    assert [r["consensus_support"] for r in regs] == [2, 1]
