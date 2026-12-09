"""Tiled surveys: tile planning, and a stubbed end-to-end survey with mounds on tile seams."""
import csv
import json
import math

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from mayascan import survey
from mayascan.params import Params
from mayascan.threedep import AreaRequest, BBox

BOX = BBox(-91.20, 43.090, -91.19, 43.096)  # about 0.8 × 0.7 km, UTM zone 15


def test_tiles_partition_the_survey_grid():
    plan = survey.plan_survey(BOX, res_m=1.0, tile_m=300.0, overlap_m=200.0)
    assert plan.epsg == 32615
    cores = [t.core for t in plan.tiles]
    assert sum((c[2] - c[0]) * (c[3] - c[1]) for c in cores) == pytest.approx(plan.width * plan.height)
    # Every grid cell center lies in exactly one core.
    rng = np.random.default_rng(0)
    for x, y in zip(rng.uniform(plan.area[0], plan.area[2], 500), rng.uniform(plan.area[1], plan.area[3], 500)):
        assert sum(survey.in_rect(x, y, c) for c in cores) == 1
    first = plan.tiles[0]
    assert first.name == "r00c00" and first.core[3] == plan.area[3]  # row 0 is the northern edge
    assert first.extent == (first.core[0] - 200, first.core[1] - 200, first.core[2] + 200, first.core[3] + 200)
    # The download box, whose edges curve in UTM, covers the whole extent.
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32615", always_xy=True)
    b = first.bbox
    lons, lats = survey._ring((b.min_lon, b.min_lat, b.max_lon, b.max_lat), n=64)
    download = Polygon(zip(*to_utm.transform(lons, lats)))
    assert download.contains(box(*first.extent))


def test_plan_rejects_bad_tiles():
    with pytest.raises(ValueError):
        survey.plan_survey(BOX, tile_m=0)


@pytest.fixture
def mounds_on_seams():
    plan = survey.plan_survey(BOX, res_m=1.0, tile_m=300.0, overlap_m=200.0)
    seam_x = plan.tiles[0].core[2]  # boundary between the first two columns
    seam_y = plan.tiles[0].core[1]  # boundary between the first two rows
    x0, y1 = plan.area[0], plan.area[3]
    return plan, [
        (seam_x, y1 - 120.0),           # on a vertical seam
        (x0 + 150.0, seam_y),           # on a horizontal seam
        (seam_x + 0.5, seam_y - 0.5),   # at a tile corner
        (x0 + 420.0, y1 - 420.0),       # inside a tile
    ]


def ground(x, y, mounds):
    z = 150.0 + 0.004 * (x - 640000.0) - 0.003 * (y - 4770000.0)
    for mx, my in mounds:
        z += 1.0 * np.exp(-((x - mx) ** 2 + (y - my) ** 2) / (2 * 4.0**2))
    return z.astype("float32")


def test_survey_finds_each_seam_mound_once_and_mosaics_the_rasters(tmp_path, monkeypatch, mounds_on_seams):
    plan, mounds = mounds_on_seams
    fetched = []

    def fake_fetch(self):
        assert self.epsg == 32615 and self.prefer == "TEST_2020"
        fetched.append(self.bbox)
        return tmp_path / "stub.laz", {"dataset": "TEST_2020"}

    def fake_build_dtm(laz_path, out_dtm_tif, tmp_dir, resolution_m, try_smrf, bounds=None, **kwargs):
        x0, y0, x1, y1 = bounds
        w, h = int(round(x1 - x0)), int(round(y1 - y0))
        xs = x0 + 0.5 + np.arange(w)
        ys = y1 - 0.5 - np.arange(h)
        z = ground(xs[None, :], ys[:, None], mounds)
        profile = {"driver": "GTiff", "height": h, "width": w, "count": 1, "dtype": "float32",
                   "crs": "EPSG:32615", "transform": from_origin(x0, y1, 1.0, 1.0), "nodata": -9999.0}
        with rasterio.open(out_dtm_tif, "w", **profile) as dst:
            dst.write(z, 1)

    monkeypatch.setattr(AreaRequest, "fetch", fake_fetch)
    monkeypatch.setattr(survey, "build_dtm_from_laz", fake_build_dtm)
    monkeypatch.setattr(survey, "check_point_cloud_density", lambda *a, **k: 3.0)
    monkeypatch.setattr(survey, "pdal_version", lambda: "pdal (stub)")

    out = survey.run_survey(
        params=Params(view_radius_m=5.0), bbox=BOX, runs_dir=tmp_path / "runs", run_name="seams",
        dataset="TEST_2020", tile_m=300.0, overlap_m=200.0, cutout_top_n=2,
    )
    assert len(fetched) == len(plan.tiles)

    rows = list(csv.DictReader((out / "candidates.csv").open()))
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32615", always_xy=True)
    pts = [to_utm.transform(float(r["lon"]), float(r["lat"])) for r in rows]
    for mx, my in mounds:
        near = [p for p in pts if math.hypot(p[0] - mx, p[1] - my) < 3.0]
        assert len(near) == 1, (mx, my, near)
    assert len(rows) == len(mounds)
    assert [int(r["cand_id"]) for r in rows] == list(range(1, len(rows) + 1))

    with rasterio.open(out / "dtm.vrt") as vrt:
        assert (vrt.width, vrt.height) == (plan.width, plan.height)
        assert vrt.crs.to_epsg() == 32615
        dtm = vrt.read(1)
        cx, cy = plan.area[0] + 0.5 + 333, plan.area[3] - 0.5 - 222
        assert dtm[222, 333] == pytest.approx(float(ground(np.array(cx), np.array(cy), mounds)), abs=1e-3)
    assert {p.stem for p in (out / "views").glob("*.vrt")} >= {"hillshade", "sky_view_factor"}
    with rasterio.open(out / "views" / "hillshade.vrt") as v:
        assert np.isfinite(v.read(1)).all()

    meta = json.loads((out / "run_params.json").read_text())
    assert meta["kind"] == "survey" and meta["candidate_count"] == len(mounds)
    assert {t["status"] for t in meta["tiles"]} == {"ok"}
    report = (out / "report.html").read_text()
    assert "html/img/" in report  # cutouts read from the mosaics


def test_survey_skips_tiles_without_data(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(self):
        calls.append(self.bbox)
        raise RuntimeError("No points found")

    monkeypatch.setattr(AreaRequest, "fetch", fake_fetch)
    monkeypatch.setattr(survey, "pdal_version", lambda: "pdal (stub)")
    with pytest.raises(RuntimeError, match="No tile"):
        survey.run_survey(Params(), BOX, tmp_path / "runs", "empty", dataset="TEST", tile_m=400.0)
    assert len(calls) == len(survey.plan_survey(BOX, tile_m=400.0).tiles)


def test_survey_needs_the_prominence_detector(tmp_path):
    with pytest.raises(ValueError):
        survey.run_survey(Params(detector="lrm"), BOX, tmp_path, "x", dataset="TEST")
