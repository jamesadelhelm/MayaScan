"""Runs the whole pipeline in-process on a synthetic DTM, with PDAL replaced by a stub."""
import csv
import json
import sqlite3

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from mayascan import pipeline
from mayascan.mounds import ridge_demoted
from mayascan.params import Params
from mayascan.threedep import AreaRequest, BBox

ORIGIN_X, ORIGIN_Y, SIZE = 640000.0, 4775000.0, 240
MOUNDS_PX = [(60, 60), (60, 120), (120, 60), (120, 120), (90, 180), (180, 90)]
EVIL_NAME = "</script><img src=x onerror=alert(1)>"


def synthetic_dtm():
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    z = 200.0 + 0.01 * x + 0.005 * y
    for row, col in MOUNDS_PX:
        z += 1.2 * np.exp(-((x - col) ** 2 + (y - row) ** 2) / (2 * 3.5**2))
    return z.astype("float32")


def fake_build_dtm(laz_path, out_dtm_tif, tmp_dir, resolution_m, try_smrf, **kwargs):
    profile = {
        "driver": "GTiff", "height": SIZE, "width": SIZE, "count": 1, "dtype": "float32",
        "crs": "EPSG:32615", "transform": from_origin(ORIGIN_X, ORIGIN_Y, 1.0, 1.0), "nodata": -9999.0,
    }
    with rasterio.open(out_dtm_tif, "w", **profile) as dst:
        dst.write(synthetic_dtm(), 1)


def mound_lonlat(row, col):
    to_ll = Transformer.from_crs("EPSG:32615", "EPSG:4326", always_xy=True)
    return to_ll.transform(ORIGIN_X + col + 0.5, ORIGIN_Y - row - 0.5)


@pytest.fixture
def no_pdal(monkeypatch):
    monkeypatch.setattr(pipeline, "build_dtm_from_laz", fake_build_dtm)
    monkeypatch.setattr(pipeline, "check_point_cloud_density", lambda *a, **k: 6.0)
    monkeypatch.setattr(pipeline, "pdal_version", lambda: "pdal (stub)")


def demo_params(**overrides):
    params = Params(pos_relief_threshold_spec="0.35", min_density_spec="0", min_peak_relief_m=0.2)
    for key, value in overrides.items():
        setattr(params, key, value)
    return params


def test_ground_only_3dep_download_skips_smrf(tmp_path, monkeypatch, no_pdal):
    laz = tmp_path / "fake.laz"
    laz.write_bytes(b"stub")
    monkeypatch.setattr(AreaRequest, "fetch", lambda self: (laz, {}))
    seen = {}

    def record(*args, **kwargs):
        seen["try_smrf"] = kwargs["try_smrf"]
        fake_build_dtm(*args, **kwargs)

    monkeypatch.setattr(pipeline, "build_dtm_from_laz", record)
    area = AreaRequest(BBox(-91.2, 43.0, -91.1, 43.1), cache_dir=tmp_path)
    pipeline.run_pipeline(
        params=demo_params(terrain_views=False, html_report=False), input_path=None,
        runs_dir=tmp_path / "runs", run_name="x", try_smrf=True, area=area,
    )
    assert seen["try_smrf"] is False


def test_pipeline_on_3dep_area_writes_every_output(tmp_path, monkeypatch, no_pdal):
    laz = tmp_path / "fake.laz"
    laz.write_bytes(b"stub")
    source = {"provider": "test", "dataset": "IA_Test_2019"}
    monkeypatch.setattr(AreaRequest, "fetch", lambda self: (laz, source))

    lon, lat = mound_lonlat(*MOUNDS_PX[0])
    sites = tmp_path / "sites.csv"
    sites.write_text(f"name,lat,lon\n{EVIL_NAME},{lat},{lon}\nnowhere,{lat + 0.01},{lon}\n", encoding="utf-8")

    area = AreaRequest(BBox(-91.2, 43.0, -91.1, 43.1), cache_dir=tmp_path / "cache")
    out = pipeline.run_pipeline(
        params=demo_params(), input_path=None, runs_dir=tmp_path / "runs", run_name="synthetic",
        validate_against=str(sites), area=area,
    )

    run_params = json.loads((out / "run_params.json").read_text())
    assert run_params["source"] == source
    assert run_params["input_path"] == str(laz)
    assert {p.stem for p in (out / "views").glob("*.tif")} >= {"sky_view_factor", "openness_positive"}

    found = run_params["candidate_accounting"]["kept_candidates"]
    assert found >= 4
    con = sqlite3.connect(out / "candidates.gpkg")
    try:
        assert con.execute('SELECT COUNT(*) FROM "candidates"').fetchone()[0] == found
        assert con.execute('SELECT COUNT(*) FROM "candidate_footprints"').fetchone()[0] == found
    finally:
        con.close()
    qgs = (out / "synthetic.qgs").read_text()
    assert "./views/sky_view_factor.tif" in qgs and "./candidates.gpkg|layername=candidates" in qgs

    validation = json.loads((out / "validation_results.json").read_text())
    assert validation["hits"] == 1 and "chance_hit_rate" in validation

    report = (out / "report.html").read_text()
    assert EVIL_NAME not in report and "<img src=x" not in report
    assert "&lt;img src=x onerror=alert(1)&gt;" in report  # escaped in the validation table


def test_default_detector_outlines_every_mound(tmp_path, no_pdal):
    laz = tmp_path / "tile.laz"
    laz.write_bytes(b"stub")
    out = pipeline.run_pipeline(
        params=Params(terrain_views=False), input_path=laz, runs_dir=tmp_path / "runs", run_name="prom",
    )
    rows = list(csv.DictReader((out / "candidates.csv").open()))
    assert len(rows) == len(MOUNDS_PX)
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32615", always_xy=True)
    for r in rows:
        x, y = to_utm.transform(float(r["lon"]), float(r["lat"]))
        col, row = x - ORIGIN_X - 0.5, ORIGIN_Y - y - 0.5
        assert min(np.hypot(row - mr, col - mc) for mr, mc in MOUNDS_PX) < 1.0
        assert 0.9 < float(r["prominence_m"]) <= 1.2 and r["detected_by"] == "summit"
        height = float(r["relief_m"])
        assert height == pytest.approx(max(float(r["prominence_m"]), float(r["dome_m"])), abs=1e-3)
        assert 0.5 < float(r["regularity"]) <= 1.0  # round planted mounds
        assert float(r["through_ridge"]) < 0.3  # isolated round mounds: no ridge runs on through them
        assert float(r["flank_slope"]) < 0.4  # gentle flanks: not lowered as a steep knoll
        assert 0.0 < float(r["likeness"]) < 1.0
        expected = ridge_demoted(height, float(r["through_ridge"])) * float(r["likeness"])
        assert float(r["score"]) == pytest.approx(expected, abs=1e-3)  # height × likeness (no --rank-by-shape)
    scores = [float(r["score"]) for r in rows]
    assert scores == sorted(scores, reverse=True) and [int(r["cand_id"]) for r in rows] == list(range(1, len(rows) + 1))
    feats = json.loads((out / "likeness_features.json").read_text())  # for re-ranking from verdicts
    by_id = {c["cand_id"]: c for c in feats["candidates"]}
    assert sorted(by_id) == [int(r["cand_id"]) for r in rows] and "closed03" in feats["features"]
    for r in rows:
        c = by_id[int(r["cand_id"])]
        assert c["likeness"] == pytest.approx(float(r["likeness"]), abs=1e-4) and len(c["x"]) == len(feats["features"])
        assert c["rank_height_m"] * c["likeness"] == pytest.approx(float(r["score"]), abs=1e-3)

    regions = json.loads((out / "candidate_regions.geojson").read_text())["features"]
    ring = regions[0]["geometry"]["coordinates"][0]
    assert len(ring) > 10 and ring[0] == ring[-1]  # a traced contour, not a bounding box
    assert json.loads((out / "run_params.json").read_text())["params"]["detector"] == "prominence"
    report = (out / "report.html").read_text()
    assert "<b>Height (m)</b>" in report and "regularity" in report and "consensus_support<sup>" not in report


def test_lrm_detector_without_views_or_html(tmp_path, no_pdal):
    laz = tmp_path / "tile.laz"
    laz.write_bytes(b"stub")
    out = pipeline.run_pipeline(
        params=demo_params(detector="lrm", terrain_views=False, html_report=False, detect_depressions=True),
        input_path=laz, runs_dir=tmp_path / "runs", run_name="plain",
    )
    assert not (out / "views").exists() and not (out / "report.html").exists()
    assert (out / "candidates.gpkg").exists() and (out / "report.md").exists()
    assert "views/" not in (out / "plain.qgs").read_text()  # only the layers the run has
    run_params = json.loads((out / "run_params.json").read_text())
    assert run_params["source"] is None and run_params["params"]["detector"] == "lrm"
    assert run_params["candidate_accounting"]["kept_candidates"] >= 4
    assert "pos_relief_threshold" in (out / "report.md").read_text()


def test_pipeline_needs_exactly_one_source(tmp_path):
    with pytest.raises(ValueError):
        pipeline.run_pipeline(params=Params(), input_path=None, runs_dir=tmp_path, run_name="x")


def test_a_cairn_on_a_hill_is_reported_where_the_cairn_is(tmp_path, monkeypatch, no_pdal):
    """The candidate for a hill whose summit carries a cairn sits on the cairn, not in the middle of the hill."""
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    hill = 6.0 * np.exp(-((x - 120) ** 2 + (y - 120) ** 2) / (2 * 45.0**2))  # broad and lopsided:
    hill += 3.0 * np.exp(-((x - 90) ** 2 + (y - 120) ** 2) / (2 * 30.0**2))  # its top is west of its middle
    z = 200.0 + hill
    top = np.unravel_index(np.argmax(z), z.shape)
    z += 1.0 * np.exp(-((x - top[1]) ** 2 + (y - top[0]) ** 2) / (2 * 3.0**2))  # a cairn on the summit

    def build(laz_path, out_dtm_tif, tmp_dir, resolution_m, try_smrf, **kwargs):
        with rasterio.open(out_dtm_tif, "w", driver="GTiff", height=SIZE, width=SIZE, count=1, dtype="float32",
                           crs="EPSG:32615", transform=from_origin(ORIGIN_X, ORIGIN_Y, 1.0, 1.0), nodata=-9999.0) as dst:
            dst.write(z.astype("float32"), 1)

    monkeypatch.setattr(pipeline, "build_dtm_from_laz", build)
    laz = tmp_path / "hill.laz"
    laz.write_bytes(b"stub")
    out = pipeline.run_pipeline(params=Params(terrain_views=False, html_report=False), input_path=laz,
                                runs_dir=tmp_path / "runs", run_name="hill")
    best = max(csv.DictReader((out / "candidates.csv").open()), key=lambda r: float(r["score"]))
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32615", always_xy=True)
    cx, cy = to_utm.transform(float(best["lon"]), float(best["lat"]))
    col, row = cx - ORIGIN_X - 0.5, ORIGIN_Y - cy - 0.5
    assert float(best["prominence_m"]) > 5  # the hill's summit, with the cairn on it
    assert np.hypot(row - top[0], col - top[1]) < 2.0  # placed on the cairn
