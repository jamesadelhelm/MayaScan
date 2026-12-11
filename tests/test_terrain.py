from pathlib import Path

import numpy as np
import pytest

from mayascan.params import Params
from mayascan.terrain import (
    build_multiscale_lrm,
    check_dtm_coverage,
    compute_slope_degrees,
    compute_tpi,
    looks_height_normalized,
)


def gaussian_mound(shape, row, col, amp, sigma):
    rr, cc = np.mgrid[: shape[0], : shape[1]]
    return amp * np.exp(-((rr - row) ** 2 + (cc - col) ** 2) / (2 * sigma**2))


def test_lrm_is_zero_on_flat_ground():
    lrm = build_multiscale_lrm(np.full((80, 80), 100.0, dtype="float32"), Params())
    assert np.abs(lrm).max() < 1e-3


def test_lrm_peaks_at_the_mound():
    dtm = (100 + gaussian_mound((120, 120), 40, 70, 0.6, 4)).astype("float32")
    lrm = build_multiscale_lrm(dtm, Params())
    assert np.unravel_index(np.argmax(lrm), lrm.shape) == (40, 70)


def test_lrm_keeps_nodata_masked():
    dtm = np.full((60, 60), 10.0, dtype="float32")
    dtm[5:10, 5:10] = np.nan
    lrm = build_multiscale_lrm(dtm, Params())
    assert np.isnan(lrm[5:10, 5:10]).all()
    assert np.isfinite(lrm[30, 30])


def test_slope_of_a_known_plane():
    plane = np.tile(np.arange(50, dtype="float32"), (50, 1))  # 1 m rise per 1 m run
    assert compute_slope_degrees(plane, 1.0)[25, 25] == pytest.approx(45.0, abs=1e-3)


def test_tpi_sign():
    dtm = (100 + gaussian_mound((200, 200), 100, 100, 5, 8)).astype("float32")
    tpi = compute_tpi(dtm, radius_m=50, res_m=1.0)
    assert tpi[100, 100] > 1.0
    assert abs(tpi[10, 10]) < 0.1


def test_height_normalized_input_is_flagged():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.2, (100, 100))
    assert looks_height_normalized(noise)


@pytest.mark.parametrize(
    "dtm",
    [
        np.full((50, 50), 100.0),  # flat, but at a real elevation
        np.tile(np.linspace(-20, 20, 50), (50, 1)),  # centred on zero, real relief
        np.tile(np.linspace(-0.2, 2.5, 50), (50, 1)),  # coastal marsh with shell mounds
        np.full((50, 50), np.nan),
    ],
)
def test_real_terrain_is_not_flagged(dtm):
    assert not looks_height_normalized(dtm)


def test_coverage_counts_finite_pixels():
    dtm = np.ones((10, 10))
    dtm[:2] = np.nan
    assert check_dtm_coverage(dtm) == (80, 100, 0.8)


def test_sparse_ground_gaps_are_filled_but_voids_in_dense_ground_are_not():
    from mayascan.pointcloud import SPARSE_RADIUS_CELLS, fill_sparse_cells

    rng = np.random.default_rng(0)
    shape = (80, 80)
    wide_min = np.full(shape, 10.0, np.float32)
    scattered = rng.random(shape) < 0.1
    per_cell = np.pi * SPARSE_RADIUS_CELLS ** 2  # count within the wide radius at one point per cell

    sparse = np.where(scattered, np.nan, 10.0).astype(np.float32)
    assert fill_sparse_cells(sparse, wide_min, np.full(shape, 0.5 * per_cell, np.float32), 1.0) == scattered.sum()
    assert np.isfinite(sparse).all()

    dense = np.where(scattered, np.nan, 10.0).astype(np.float32)
    assert fill_sparse_cells(dense, wide_min, np.full(shape, 3 * per_cell, np.float32), 1.0) == 0

    # A building in dense ground: no points inside, so the wide count there is low, but the
    # density is measured over the cells with points and the building stays empty.
    void = np.zeros(shape, bool)
    void[30:45, 30:45] = True
    building = np.where(void, np.nan, 10.0).astype(np.float32)
    count = np.where(void, 0.0, 3 * per_cell).astype(np.float32)
    assert fill_sparse_cells(building, wide_min, count, 1.0) == 0
    assert np.isnan(building[void]).all()


def test_classified_points_grid_their_ground_class_and_unclassified_all_but_noise(monkeypatch, capsys):
    from mayascan import pointcloud as P

    monkeypatch.setattr(P, "point_classes", lambda path: [1, 2, 5, 6, 7, 18])
    assert P._ground_stages(Path("vendor.laz")) == [{"type": "filters.range", "limits": "Classification[2:2]"}]
    monkeypatch.setattr(P, "point_classes", lambda path: [9])  # a classified tile of open water: no ground, no DTM
    assert P._ground_stages(Path("lake.laz")) == [{"type": "filters.range", "limits": "Classification[2:2]"}]

    noise = [{"type": "filters.range", "limits": "Classification![7:7]"},
             {"type": "filters.range", "limits": "Classification![18:18]"}]
    monkeypatch.setattr(P, "point_classes", lambda path: [0, 1])
    assert P._ground_stages(Path("raw.laz")) == noise
    assert "--try-smrf" in capsys.readouterr().err
    monkeypatch.setattr(P, "point_classes", lambda path: None)
    assert P._ground_stages(Path("odd.laz")) == noise


def test_point_density_is_points_per_square_metre():
    from mayascan.pointcloud import SPARSE_RADIUS_CELLS, point_density

    # Two points per m²: the count within the wide radius of a 1 m cell is 2·π·r².
    count = np.full((40, 40), 2 * np.pi * SPARSE_RADIUS_CELLS ** 2, np.float32)
    assert np.allclose(point_density(count, 1.0)[10:30, 10:30], 2.0, atol=1e-3)
    # At 2 m cells the same points give four times the count per cell, and the same density.
    assert np.allclose(point_density(count * 4, 2.0)[10:30, 10:30], 2.0, atol=1e-3)
