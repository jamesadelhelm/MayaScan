"""DTM rasters as input: units, CRSs, resolution, tiling, and runs without PDAL."""
import csv
import json

import numpy as np
import pytest
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from mayascan import cli, pipeline
from mayascan.dtm_input import find_rasters, scan_rasters
from mayascan.errors import InputError
from mayascan.params import Params
from mayascan.survey import run_raster_survey

ORIGIN_X, ORIGIN_Y, SIZE = 640000.0, 4775000.0, 600  # metres, EPSG:32615
MOUNDS = [(100, 100), (100, 400), (300, 250), (450, 120), (480, 480), (299, 301)]  # (row, col) at 1 m
FT = 0.3048006096012192  # US survey foot


def terrain(res=1.0):
    n = int(round(SIZE / res))
    y, x = (np.mgrid[0:n, 0:n].astype(float) + 0.5) * res
    z = 200.0 + 0.01 * x + 0.004 * y + 0.3 * np.sin(x / 90.0)
    for row, col in MOUNDS:
        z += 1.0 * np.exp(-((x - col - 0.5) ** 2 + (y - row - 0.5) ** 2) / (2 * 4.0**2))
    return z.astype("float32")


def write(path, z, transform, crs="EPSG:32615", nodata=-9999.0):
    profile = dict(driver="GTiff", width=z.shape[1], height=z.shape[0], count=1, dtype="float32",
                   transform=transform, nodata=nodata, **({"crs": crs} if crs else {}))
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(z, 1)
    return path


def metric_raster(path, res=1.0):
    return write(path, terrain(res), from_origin(ORIGIN_X, ORIGIN_Y, res, res))


def candidates(run):
    with (run / "candidates.csv").open() as f:
        return list(csv.DictReader(f))


def found_mounds(rows, crs="EPSG:32615"):
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    hits = set()
    for r in rows:
        x, y = to_utm.transform(float(r["lon"]), float(r["lat"]))
        row, col = ORIGIN_Y - y - 0.5, x - ORIGIN_X - 0.5
        for i, (mr, mc) in enumerate(MOUNDS):
            if np.hypot(row - mr, col - mc) < 2.0:
                hits.add(i)
    return hits


def params():
    return Params(terrain_views=False, html_report=False)


def test_raster_runs_without_pdal_and_finds_the_mounds(tmp_path, monkeypatch):
    def no_pdal(*a, **k):
        raise AssertionError("PDAL must not be used for raster input")
    monkeypatch.setattr(pipeline, "build_dtm_from_laz", no_pdal)
    monkeypatch.setattr(pipeline, "check_point_cloud_density", no_pdal)
    monkeypatch.setattr(pipeline, "pdal_version", no_pdal)
    src = metric_raster(tmp_path / "dtm.tif")
    out = pipeline.run_pipeline(params(), src, tmp_path / "runs", "r")
    rows = candidates(out)
    assert found_mounds(rows) == set(range(len(MOUNDS)))
    assert all(0.8 < float(r["relief_m"]) < 1.2 for r in rows if float(r["relief_m"]) > 0.5)
    run_params = json.loads((out / "run_params.json").read_text())
    assert run_params["source"]["dtm_raster"] == str(src) and run_params["params"]["dtm_resolution_m"] == 1.0
    with rasterio.open(out / "dtm.tif") as d, rasterio.open(src) as s:  # same grid: copied cell for cell
        assert d.transform == s.transform and np.allclose(d.read(1), s.read(1))


def test_feet_raster_in_state_plane_gives_the_same_mounds(tmp_path):
    metric = metric_raster(tmp_path / "m.tif", res=0.5)
    feet_crs = CRS.from_epsg(2288)  # NAD83 / Wisconsin Central (ftUS); the data is in UTM 15N, near enough
    with rasterio.open(metric) as s:
        z = s.read(1)
        to_ft = Transformer.from_crs(s.crs, feet_crs, always_xy=True)
        x0, y1 = to_ft.transform(s.bounds.left, s.bounds.top)
        x1, y0 = to_ft.transform(s.bounds.right, s.bounds.bottom)
        cell = 1.5  # feet, ~0.46 m
        w, h = int((x1 - x0) / cell) + 40, int((y1 - y0) / cell) + 40
        tr = from_origin(x0 - 30 * cell, y1 + 30 * cell, cell, cell)
        out = np.full((h, w), np.nan, dtype="float32")
        reproject(z, out, src_transform=s.transform, src_crs=s.crs, dst_transform=tr, dst_crs=feet_crs,
                  dst_nodata=np.nan, resampling=Resampling.bilinear)
    out = np.where(np.isfinite(out), out / FT, -9999.0).astype("float32")  # heights in US survey feet
    feet = write(tmp_path / "ft.tif", out, tr, crs=feet_crs.to_wkt())

    scan = scan_rasters([feet], 1.0)
    assert scan.reproject and scan.crs.to_epsg() in (32615, 32616)
    assert any("heights × 0.3048006096" in n for n in scan.notes)
    run = pipeline.run_pipeline(params(), feet, tmp_path / "runs", "ft")
    rows = candidates(run)
    assert found_mounds(rows) == set(range(len(MOUNDS)))
    tall = [float(r["relief_m"]) for r in rows if float(r["relief_m"]) > 0.5]
    assert len(tall) == len(MOUNDS) and all(0.8 < h < 1.2 for h in tall)  # metres, not feet


def test_folder_of_tiles_survey_equals_one_raster(tmp_path):
    whole = metric_raster(tmp_path / "whole.tif")
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    z = terrain()
    for r0 in (0, 300):
        for c0 in (0, 300):
            write(tiles / f"t_{r0}_{c0}.tif", z[r0:r0 + 300, c0:c0 + 300].copy(),
                  from_origin(ORIGIN_X + c0, ORIGIN_Y - r0, 1.0, 1.0))
    single = candidates(pipeline.run_pipeline(params(), whole, tmp_path / "runs", "one"))
    survey = run_raster_survey(params(), find_rasters(tiles), tmp_path / "runs", "tiled", tile_m=250.0, overlap_m=200.0)
    assert len(json.loads((survey / "run_params.json").read_text())["tiles"]) == 9
    tiled = candidates(survey)
    key = ("lon", "lat", "score", "prominence_m", "dome_m")
    assert [tuple(r[k] for k in key) for r in tiled] == [tuple(r[k] for k in key) for r in single]


def test_coarse_raster_keeps_its_resolution(tmp_path):
    src = metric_raster(tmp_path / "coarse.tif", res=2.0)
    scan = scan_rasters([src], 1.0)
    assert scan.res_m == 2.0 and any("tuned on 1 m DTMs" in n for n in scan.notes)
    out = pipeline.run_pipeline(params(), src, tmp_path / "runs", "c")
    assert json.loads((out / "run_params.json").read_text())["params"]["dtm_resolution_m"] == 2.0
    assert found_mounds(candidates(out)) == set(range(len(MOUNDS)))


def test_raster_without_crs_needs_input_crs(tmp_path):
    src = write(tmp_path / "nocrs.tif", terrain(), from_origin(ORIGIN_X, ORIGIN_Y, 1.0, 1.0), crs=None)
    with pytest.raises(InputError, match="--input-crs"):
        pipeline.run_pipeline(params(), src, tmp_path / "runs", "x")
    assert not (tmp_path / "runs" / "x").exists()  # failed before making a run folder
    out = pipeline.run_pipeline(params(), src, tmp_path / "runs", "y", input_crs=CRS.from_epsg(32615))
    assert found_mounds(candidates(out)) == set(range(len(MOUNDS)))


@pytest.mark.needs_pdal_check
def test_cli_scans_a_raster_without_pdal(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "pdal_available", lambda: False)
    src = metric_raster(tmp_path / "dtm.tif")
    cli.main(["-i", str(src), "--name", "r", "--runs-dir", str(tmp_path / "runs"), "--no-html", "--no-views"])
    assert found_mounds(candidates(tmp_path / "runs" / "r")) == set(range(len(MOUNDS)))
    with pytest.raises(SystemExit):  # point clouds still need it
        cli.main(["-i", str(tmp_path / "x.laz"), "--name", "p", "--runs-dir", str(tmp_path / "runs")])
    with pytest.raises(SystemExit):  # and --input-crs is for rasters only
        cli.main(["-i", str(tmp_path / "x.laz"), "--name", "p", "--input-crs", "EPSG:32615"])


def test_fastbinary_named_laz_is_explained(tmp_path):
    fake = tmp_path / "Centro_NFI_l2s395_GND_v1.laz"
    fake.write_bytes(b"FASTBIN\x00\x01\x00\x00\x00" + bytes(64))
    with pytest.raises(InputError, match="TerraScan FastBinary"):
        pipeline.run_pipeline(params(), fake, tmp_path / "runs", "fb")
    assert not (tmp_path / "runs" / "fb").exists()


def test_small_gaps_inside_the_data_are_filled_and_large_or_edge_gaps_are_not():
    from mayascan.dtm_input import fill_small_gaps

    z = np.arange(100 * 100, dtype="float32").reshape(100, 100) / 100
    z[40:45, 40:45] = np.nan    # 25 m²: a tree crown, filled
    z[60:70, 60:70] = np.nan    # 100 m²: a building, kept
    z[0:3, 10:13] = np.nan      # 9 m² at the edge: may be the edge of the data, kept
    assert fill_small_gaps(z, 1.0) == 25
    assert np.isfinite(z[40:45, 40:45]).all() and np.isnan(z[60:70, 60:70]).all() and np.isnan(z[0:3, 10:13]).all()
    assert z[42, 40] == pytest.approx(z[42, 39])  # the nearest value
    assert fill_small_gaps(z, 1.0) == 0           # filling twice changes nothing
    z2 = np.full((20, 20), np.nan, "float32")
    z2[5:8, 5:8] = 1.0
    assert fill_small_gaps(z2, 0.5) == 0          # only gaps inside data


def test_a_mound_with_a_tree_gap_on_its_top_is_found_from_a_raster(tmp_path):
    """AHN-style rasters leave cells empty under trees; a barrow with a tree on it is still a barrow."""
    z = terrain()
    for row, col in MOUNDS:
        z[row - 2:row + 3, col - 2:col + 3] = np.nan  # a 25 m² gap on every summit
    src = write(tmp_path / "holed.tif", np.where(np.isfinite(z), z, -9999.0).astype("float32"),
                from_origin(ORIGIN_X, ORIGIN_Y, 1.0, 1.0))
    run = pipeline.run_pipeline(params(), src, tmp_path / "runs", "r")
    assert found_mounds(candidates(run)) == set(range(len(MOUNDS)))
