import shutil
import sqlite3
import struct
import subprocess

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from mayascan.gpkg import Layer, gpkg_geometry, write_gpkg
from mayascan.views import compute_views, multi_hillshade, sky_view_and_openness, write_views


def bump(amplitude, size=101, sigma=4.0):
    y, x = np.mgrid[0:size, 0:size]
    c = size // 2
    return amplitude * np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2 * sigma**2))


def test_flat_ground_is_fully_open():
    svf, openness = sky_view_and_openness(np.zeros((40, 40)), res_m=1.0)
    assert np.allclose(svf, 1.0) and np.allclose(openness, 90.0)


def test_tilted_plane_has_openness_90():
    y, _ = np.mgrid[0:60, 0:60]
    _, openness = sky_view_and_openness(y * 0.3, res_m=1.0, radius_m=5.0)
    # Exact value is 90; stepping along jagged pixel paths biases a 17° slope by about a degree.
    assert openness[30, 30] == pytest.approx(90.0, abs=1.5)


def test_mound_and_pit_read_opposite_ways():
    mound = compute_views(bump(2.0), res_m=1.0)
    pit = compute_views(bump(-2.0), res_m=1.0)
    assert mound.positive_openness[50, 50] > 90.0 > mound.negative_openness[50, 50]
    assert pit.negative_openness[50, 50] > 90.0 > pit.positive_openness[50, 50]
    assert pit.sky_view_factor[50, 50] < 0.9 and mound.sky_view_factor[50, 50] == pytest.approx(1.0)


def test_views_keep_nodata_masked():
    dtm = bump(1.0)
    dtm[:10, :10] = np.nan
    views = compute_views(dtm, res_m=1.0)
    for _, arr in views.items():
        assert np.isnan(arr[:10, :10]).all()
        assert np.isfinite(arr[50, 50])


def test_multi_hillshade_is_bounded():
    hs = multi_hillshade(bump(3.0), res_m=1.0)
    assert np.nanmin(hs) >= 0.0 and np.nanmax(hs) <= 1.0


def test_views_do_not_depend_on_the_number_of_threads(monkeypatch):
    from mayascan import mounds, terrain

    rng = np.random.default_rng(1)
    dtm = rng.normal(0, 0.3, (60, 70)).cumsum(0) * 0.1
    dtm[5:9, 10:20] = np.nan
    runs = []
    for n in (1, 3, 16):
        monkeypatch.setattr(mounds, "_THREAD_LIMIT", n)
        runs.append(compute_views(dtm, 1.0))
    for other in runs[1:]:
        for (_, a), (_, b) in zip(runs[0].items(), other.items()):
            assert np.array_equal(a, b, equal_nan=True)
    # one light from the shared surface angles is the single hillshade
    assert np.array_equal(terrain.shade(*terrain.surface_angles(dtm, 1.0), 315.0, 35.0),
                          terrain.hillshade(dtm, 1.0, 315.0, 35.0))


def test_write_views_creates_georeferenced_tiffs(tmp_path):
    profile = {"driver": "GTiff", "height": 60, "width": 60, "crs": "EPSG:32615",
               "transform": from_origin(600000, 4800000, 1.0, 1.0)}
    paths = write_views(bump(1.0, size=60), 1.0, profile, tmp_path / "views")
    assert {p.stem for p in paths} == {
        "hillshade", "hillshade_multi", "slope", "sky_view_factor", "openness_positive", "openness_negative"
    }
    with rasterio.open(paths[0]) as src:
        assert src.crs.to_epsg() == 32615 and src.shape == (60, 60)


POINT = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [-91.18, 43.09]},
         "properties": {"cand_id": 1, "score": 2.5, "feature_type": "mound", "dist_to_core_km": None}}
POLY = {"type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [2, 0], [2, 1], [0, 1], [0, 0]]]},
        "properties": {"cand_id": 1}}


def test_gpkg_geometry_header_and_wkb():
    blob = gpkg_geometry(POINT["geometry"])
    assert blob[:2] == b"GP" and blob[3] == 1  # little-endian, no envelope
    assert struct.unpack("<i", blob[4:8])[0] == 4326
    assert struct.unpack("<BIdd", blob[8:]) == (1, 1, -91.18, 43.09)
    poly = gpkg_geometry(POLY["geometry"])
    assert poly[3] == 3 and struct.unpack("<dddd", poly[8:40]) == (0, 2, 0, 1)


def test_gpkg_tables_and_attributes(tmp_path):
    path = write_gpkg(tmp_path / "c.gpkg", [Layer("candidates", "Point", [POINT]), Layer("fp", "Polygon", [POLY])])
    con = sqlite3.connect(path)
    try:
        assert con.execute("PRAGMA application_id").fetchone()[0] == 0x47504B47
        contents = con.execute("SELECT table_name, data_type, srs_id FROM gpkg_contents ORDER BY table_name").fetchall()
        assert contents == [("candidates", "features", 4326), ("fp", "features", 4326)]
        cols = {r[1]: r[2] for r in con.execute('PRAGMA table_info("candidates")')}
        assert cols["cand_id"] == "INTEGER" and cols["score"] == "REAL" and cols["feature_type"] == "TEXT"
        assert con.execute('SELECT cand_id, score, dist_to_core_km FROM "candidates"').fetchone() == (1, 2.5, None)
    finally:
        con.close()


def test_gpkg_rewrites_and_handles_empty_layers(tmp_path):
    path = tmp_path / "c.gpkg"
    write_gpkg(path, [Layer("candidates", "Point", [POINT])])
    write_gpkg(path, [Layer("candidates", "Point", [])])
    con = sqlite3.connect(path)
    try:
        assert con.execute('SELECT COUNT(*) FROM "candidates"').fetchone()[0] == 0
    finally:
        con.close()
    with pytest.raises(ValueError):
        write_gpkg(path, [Layer("lines", "LineString", [])])


@pytest.mark.skipif(shutil.which("ogrinfo") is None, reason="GDAL command-line tools not installed")
def test_gdal_reads_the_gpkg(tmp_path):
    path = write_gpkg(tmp_path / "c.gpkg", [Layer("candidates", "Point", [POINT]), Layer("fp", "Polygon", [POLY])])
    out = subprocess.run(["ogrinfo", "-al", "-ro", str(path)], capture_output=True, text=True, check=True).stdout
    assert "POINT (-91.18 43.09)" in out and "POLYGON ((0 0,2 0,2 1,0 1,0 0))" in out
