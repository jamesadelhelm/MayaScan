"""Tiled surveys of 3DEP boxes and of folders of LAS/LAZ files: planning, and stubbed end-to-end runs."""
import csv
import json
import math

import numpy as np
import pytest
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from mayascan import survey
from mayascan.params import Params
from mayascan.pointcloud import CloudHeader, metric_target, needs_conversion, z_to_metres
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


# --- Folder surveys -----------------------------------------------------------------------------

def _header(path, extent, crs, count=5, vertical=None):
    to_wkt = lambda c: None if c is None else CRS.from_user_input(c).to_wkt()  # noqa: E731
    return CloudHeader(path, extent, to_wkt(crs), to_wkt(vertical), count)


def test_scan_keeps_metric_files_and_converts_the_rest(tmp_path, monkeypatch):
    headers = {}
    monkeypatch.setattr(survey, "read_header", lambda p: headers[p.name])
    a, b = tmp_path / "a.laz", tmp_path / "b.laz"

    headers.update({"a.laz": _header(a, (640000, 4770000, 640100, 4770100), 32615),
                    "b.laz": _header(b, (640100, 4770000, 640200, 4770100), 32615, count=0)})
    scan = survey.scan_point_clouds([a, b])
    assert [f.path.name for f in scan.files] == ["a.laz"]  # the empty file is left out
    assert scan.crs.to_epsg() == 32615 and not scan.reproject and scan.notes == []

    # Iowa North in US survey feet, heights in NAVD88 feet: reprojected to UTM 15N, heights scaled.
    headers["b.laz"] = _header(b, (5539018.0, 3870000.0, 5541283.0, 3872000.0), 3417, vertical=6360)
    scan = survey.scan_point_clouds([a, b])
    assert scan.reproject and scan.crs.to_epsg() == 32615
    assert any("heights × 0.3048006096" in n and "NAVD88" in n for n in scan.notes)
    east = scan.files[1].extent
    assert 647000 < east[0] < east[2] < 649500 and 4771500 < east[1] < east[3] < 4773500  # near Effigy Mounds

    headers["b.laz"] = _header(b, (240000, 4770000, 240100, 4770100), 32616)  # just across the zone line
    scan = survey.scan_point_clouds([a, b])
    assert scan.reproject and scan.crs.to_epsg() in (32615, 32616)  # one grid, in the zone of the data's center

    headers["b.laz"] = _header(b, (640100, 4770000, 640200, 4770100), None)
    with pytest.raises(ValueError, match="no coordinate system"):
        survey.scan_point_clouds([a, b])
    with pytest.raises(ValueError, match="No .las"):
        survey.scan_point_clouds([])


def test_heights_follow_the_vertical_crs_or_the_horizontal_unit(tmp_path):
    p = tmp_path / "x.laz"
    assert z_to_metres(_header(p, (0, 0, 1, 1), 32615))[0] == 1.0
    assert z_to_metres(_header(p, (0, 0, 1, 1), 3417))[0] == pytest.approx(1200 / 3937)  # US survey foot
    assert z_to_metres(_header(p, (0, 0, 1, 1), 32615, vertical=6360))[0] == pytest.approx(1200 / 3937)
    assert z_to_metres(_header(p, (0, 0, 1, 1), 2236, vertical=5703))[0] == 1.0  # feet plan, metre heights
    assert z_to_metres(_header(p, (-91.2, 43.1, -91.1, 43.2), 4326))[0] == 1.0
    assert not needs_conversion(_header(p, (0, 0, 1, 1), 32615))
    assert needs_conversion(_header(p, (0, 0, 1, 1), 32615, vertical=6360))  # metre plan, heights in feet
    assert needs_conversion(_header(p, (-91.2, 43.1, -91.1, 43.2), 4326))
    assert metric_target([_header(p, (-91.2, 43.1, -91.1, 43.2), 4326)]).to_epsg() == 32615


def test_folder_survey_crops_only_overlapping_files_and_skips_gaps(tmp_path, monkeypatch):
    folder = tmp_path / "delivery"
    (folder / "sub").mkdir(parents=True)
    extents = {  # two adjacent files, then a gap, then a third
        "west.laz": (640000.0, 4770000.0, 640300.0, 4770300.0),
        "EAST.LAZ": (640300.0, 4770000.0, 640600.0, 4770300.0),
        "sub/far.las": (642000.0, 4770000.0, 642300.0, 4770300.0),
    }
    for name in extents:
        (folder / name).write_bytes(b"")
    (folder / "notes.txt").write_text("not a point cloud")
    mounds = [(640300.0, 4770150.0), (640150.0, 4770100.0), (642150.0, 4770150.0)]  # the first on the file seam

    def header(path):
        return _header(path, extents[str(path.relative_to(folder))], 32615, count=1000)

    crops = []

    def fake_crop(headers, out_path, target=None, rect=None):
        assert target is None  # metric files are cropped, not reprojected
        crops.append(({str(h.path.relative_to(folder)) for h in headers}, rect))
        return 1000

    def fake_build_dtm(laz_path, out_dtm_tif, tmp_dir, resolution_m, try_smrf, bounds=None, **kwargs):
        x0, y0, x1, y1 = bounds
        w, h = int(round(x1 - x0)), int(round(y1 - y0))
        xs, ys = np.meshgrid(x0 + 0.5 + np.arange(w), y1 - 0.5 - np.arange(h))
        z = ground(xs, ys, mounds)
        covered = np.zeros(z.shape, bool)
        for ex in extents.values():
            covered |= (xs >= ex[0]) & (xs < ex[2]) & (ys >= ex[1]) & (ys < ex[3])
        z[~covered] = -9999.0
        profile = {"driver": "GTiff", "height": h, "width": w, "count": 1, "dtype": "float32",
                   "crs": "EPSG:32615", "transform": from_origin(x0, y1, 1.0, 1.0), "nodata": -9999.0}
        with rasterio.open(out_dtm_tif, "w", **profile) as dst:
            dst.write(z, 1)

    monkeypatch.setattr(survey, "read_header", header)
    monkeypatch.setattr(survey, "write_metric_points", fake_crop)
    monkeypatch.setattr(survey, "build_dtm_from_laz", fake_build_dtm)
    monkeypatch.setattr(survey, "check_point_cloud_density", lambda *a, **k: 8.0)
    monkeypatch.setattr(survey, "pdal_version", lambda: "pdal (stub)")

    out = survey.run_folder_survey(
        Params(view_radius_m=5.0, html_report=False), folder, tmp_path / "runs", "folder",
        tile_m=300.0, overlap_m=100.0,
    )
    meta = json.loads((out / "run_params.json").read_text())
    assert meta["crs"] == "EPSG:32615" and len(meta["input_files"]) == 3
    tiles = {t["tile"]: t for t in meta["tiles"]}
    assert len(tiles) == 8  # 2300 m wide in 300 m tiles, one row
    for name, t in tiles.items():
        core = t["core"]
        extent = (core[0] - 100, core[1] - 100, core[2] + 100, core[3] + 100)
        wanted = {n for n, ex in extents.items() if survey._overlaps(ex, extent)}
        assert (t["status"] == "ok") == bool(wanted), name
    for used, rect in crops:  # each crop reads exactly the files that reach its tile
        assert used == {n for n, ex in extents.items() if survey._overlaps(ex, rect)}
    assert {"west.laz", "EAST.LAZ"} in [u for u, _ in crops]  # a tile on the file seam reads both

    rows = list(csv.DictReader((out / "candidates.csv").open()))
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32615", always_xy=True)
    pts = [to_utm.transform(float(r["lon"]), float(r["lat"])) for r in rows]
    for mx, my in mounds:
        assert sum(math.hypot(p[0] - mx, p[1] - my) < 3.0 for p in pts) == 1, (mx, my)
    assert len(rows) == len(mounds)
    with rasterio.open(out / "dtm.vrt") as vrt:
        assert vrt.crs.to_epsg() == 32615 and vrt.bounds.left == 640000.0 and vrt.bounds.right == 642300.0


def test_folder_survey_checks_files_before_making_a_run(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No .las"):
        survey.run_folder_survey(Params(), tmp_path / "empty", tmp_path / "runs", "x")
    assert not (tmp_path / "runs").exists()


def test_cli_surveys_an_input_folder(tmp_path, monkeypatch):
    from mayascan import cli

    seen = {}
    monkeypatch.setattr(cli, "run_folder_survey", lambda **kw: seen.update(kw))
    (tmp_path / "tiles").mkdir()
    cli.main(["-i", str(tmp_path / "tiles"), "--name", "f", "--tile-km", "0.5"])
    assert seen["folder"] == (tmp_path / "tiles").resolve() and seen["tile_m"] == 500.0
    one = tmp_path / "one.laz"
    one.write_bytes(b"")
    with pytest.raises(SystemExit):
        cli.main(["-i", str(one), "--name", "f", "--tile-km", "0.5"])


def test_runs_never_overwrite_or_nest_in_the_input(tmp_path, monkeypatch):
    from mayascan.pipeline import InputError, run_pipeline

    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "a.laz").write_bytes(b"keep me")
    with pytest.raises(InputError, match="would contain the input"):
        survey.run_folder_survey(Params(), folder, tmp_path, "data", overwrite=True)
    with pytest.raises(InputError, match="inside the input folder"):
        survey.run_folder_survey(Params(), folder, folder / "runs", "x")
    with pytest.raises(InputError, match="would contain the input"):
        run_pipeline(Params(), folder / "a.laz", tmp_path, "data", overwrite=True)
    assert (folder / "a.laz").read_bytes() == b"keep me"


def test_resume_reuses_finished_tiles_and_failed_tiles_do_not_stop_a_survey(tmp_path, monkeypatch, mounds_on_seams):
    plan, mounds = mounds_on_seams
    fetched = []
    broken = set()

    def fake_fetch(self):
        fetched.append(self.bbox)
        if self.bbox in broken:
            raise ValueError("corrupt tile")  # an unexpected error, not "no data"
        return tmp_path / "stub.laz", {"dataset": "TEST_2020"}

    def fake_build_dtm(laz_path, out_dtm_tif, tmp_dir, resolution_m, try_smrf, bounds=None, **kwargs):
        x0, y0, x1, y1 = bounds
        w, h = int(round(x1 - x0)), int(round(y1 - y0))
        z = ground((x0 + 0.5 + np.arange(w))[None, :], (y1 - 0.5 - np.arange(h))[:, None], mounds)
        profile = {"driver": "GTiff", "height": h, "width": w, "count": 1, "dtype": "float32",
                   "crs": "EPSG:32615", "transform": from_origin(x0, y1, 1.0, 1.0), "nodata": -9999.0}
        with rasterio.open(out_dtm_tif, "w", **profile) as dst:
            dst.write(z, 1)

    monkeypatch.setattr(AreaRequest, "fetch", fake_fetch)
    monkeypatch.setattr(survey, "build_dtm_from_laz", fake_build_dtm)
    monkeypatch.setattr(survey, "check_point_cloud_density", lambda *a, **k: 3.0)
    monkeypatch.setattr(survey, "pdal_version", lambda: "pdal (stub)")
    params = Params(view_radius_m=5.0, html_report=False)

    def run(**kw):
        return survey.run_survey(params=params, bbox=BOX, runs_dir=tmp_path / "runs", run_name="r",
                                 dataset="TEST_2020", tile_m=300.0, overlap_m=200.0, **kw)

    broken.add(plan.tiles[1].bbox)
    out = run()
    meta = json.loads((out / "run_params.json").read_text())
    status = {t["tile"]: t["status"] for t in meta["tiles"]}
    assert status[plan.tiles[1].name] == "failed" and list(status.values()).count("ok") == len(plan.tiles) - 1
    assert "corrupt tile" in (out / "tiles" / plan.tiles[1].name / "process.log").read_text()

    broken.clear()
    fetched.clear()
    out = run(resume=True)  # only the failed tile runs again
    assert fetched == [plan.tiles[1].bbox]
    meta = json.loads((out / "run_params.json").read_text())
    assert {t["status"] for t in meta["tiles"]} == {"ok"} and meta["candidate_count"] == len(mounds)
    first = (out / "candidates.csv").read_text()

    fetched.clear()
    out = run(overwrite=True)  # a fresh run gives the same answer
    assert len(fetched) == len(plan.tiles) and (out / "candidates.csv").read_text() == first

    fetched.clear()
    params = Params(view_radius_m=5.0, html_report=False, mound_min_prominence_m=0.4)
    run(resume=True)  # other settings: nothing is reused
    assert len(fetched) == len(plan.tiles)


def test_cli_rejects_survey_options_outside_surveys(tmp_path):
    from mayascan import cli

    one = tmp_path / "one.laz"
    one.write_bytes(b"")
    for args in (["-i", str(one), "--jobs", "2"], ["-i", str(one), "--resume"],
                 ["--bbox", "-91.188,43.090,-91.179,43.096", "--resume"],
                 ["-i", str(tmp_path), "--resume", "--overwrite"]):
        with pytest.raises(SystemExit):
            cli.main([*args, "--name", "x", "--runs-dir", str(tmp_path / "runs")])
