"""End-to-end runs through the real CLI. Requires PDAL."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("pdal") is None, reason="PDAL CLI not installed"),
]


def run_scan(runs_dir, *args):
    return subprocess.run(
        [sys.executable, str(REPO / "maya_scan.py"), "--runs-dir", str(runs_dir), "--overwrite", *args],
        capture_output=True, text=True, cwd=REPO, check=True, timeout=600,
    )


def test_synthetic_tile_recall_and_precision(tmp_path):
    subprocess.run(
        [sys.executable, "benchmarks/make_synthetic_lidar.py"], cwd=REPO, check=True, capture_output=True
    )
    run_scan(
        tmp_path, "-i", "data/lidar/synthetic_mounds.las", "--name", "synth", "--try-smrf", "--no-html",
        "--validate-against", "data/synthetic_mounds_truth.csv", "--validate-match-radius-m", "8",
    )
    res = json.loads((tmp_path / "synth" / "validation_results.json").read_text())

    # Regression floor at the currently measured 13/15; raise it when recall improves.
    assert res["hits"] >= 13
    # The default detector keeps elongated features, since linear and effigy mounds
    # are real targets, so the two planted ridges may appear; nothing else may.
    assert res["total_candidates"] <= res["hits"] + 2, "noise was reported as candidates"
    assert res["chance_hit_rate"] < 0.02
    assert max(s["dist_m"] for s in res["per_site"] if s["hit"]) < 1.0



def test_folder_survey_of_split_files_matches_the_whole_file(tmp_path):
    import csv

    subprocess.run(
        [sys.executable, "benchmarks/make_synthetic_lidar.py"], cwd=REPO, check=True, capture_output=True
    )
    src = REPO / "data" / "lidar" / "synthetic_mounds.las"  # a 500 m tile, 282000-282500 E, 1880500-1881000 N
    parts, whole = tmp_path / "parts", tmp_path / "whole"
    parts.mkdir()
    whole.mkdir()
    shutil.copy(src, whole / src.name)
    for name, (x0, y0) in {"sw": (282000, 1880500), "se": (282250, 1880500),
                           "nw": (282000, 1880750), "ne": (282250, 1880750)}.items():
        subprocess.run(
            ["pdal", "translate", str(src), str(parts / f"{name}.laz"), "crop",
             f"--filters.crop.bounds=([{x0},{x0 + 250}],[{y0},{y0 + 250}])"],
            check=True, capture_output=True,
        )
    runs = tmp_path / "runs"
    run_scan(runs, "-i", str(parts), "--name", "parts", "--try-smrf", "--no-html", "--tile-km", "0.25", "--jobs", "2")
    run_scan(runs, "-i", str(whole), "--name", "whole", "--try-smrf", "--no-html", "--tile-km", "1")

    def candidates(name):
        rows = csv.DictReader((runs / name / "candidates.csv").open())
        return sorted((round(float(r["lon"]), 7), round(float(r["lat"]), 7), r["score"]) for r in rows)

    split, one = candidates("parts"), candidates("whole")
    assert len(one) >= 13 and split == one  # four files in four tiles, two at a time, find what one tile finds
    meta = json.loads((runs / "parts" / "run_params.json").read_text())
    assert len(meta["input_files"]) == 4 and {t["status"] for t in meta["tiles"]} == {"ok"}
    assert (runs / "parts" / "dtm.vrt").exists()


def _to_iowa_feet(src, dst, bounds=None):
    """Write the points of ``src`` (UTM 15N, metres) in Iowa North State Plane with NAVD88 heights, all in US feet."""
    stages = [{"type": "readers.las", "filename": str(src)}]
    if bounds:
        stages.append({"type": "filters.crop", "bounds": bounds})
    stages += [
        {"type": "filters.reprojection", "out_srs": "EPSG:3417"},
        {"type": "filters.assign", "value": "Z = Z * 3937 / 1200"},
        {"type": "writers.las", "filename": str(dst), "a_srs": "EPSG:3417+6360",
         "scale_x": 0.01, "scale_y": 0.01, "scale_z": 0.01, "offset_x": 5540000, "offset_y": 3870000, "offset_z": 0},
    ]
    spec = dst.with_suffix(".json")
    spec.write_text(json.dumps({"pipeline": stages}))
    subprocess.run(["pdal", "pipeline", str(spec)], check=True, capture_output=True)
    spec.unlink()


def _candidate_points(run_dir):
    import csv

    from pyproj import Transformer

    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32615", always_xy=True)
    rows = csv.DictReader((run_dir / "candidates.csv").open())
    return sorted((*to_utm.transform(float(r["lon"]), float(r["lat"])), float(r["score"])) for r in rows)


def _same_candidates(a, b, tol_m=0.05):
    assert len(a) == len(b) > 5
    for x, y, score in a:
        assert any(abs(x - u) < tol_m and abs(y - v) < tol_m and abs(score - s) < 0.011 for u, v, s in b)


def test_files_in_feet_give_the_same_candidates_as_metres(tmp_path):
    sample = REPO / "data" / "lidar" / "sample.laz"  # UTM 15N, 647560-648250 E
    runs = tmp_path / "runs"
    feet = tmp_path / "sample_ft.laz"
    _to_iowa_feet(sample, feet)
    run_scan(runs, "-i", str(sample), "--name", "metres", "--no-html")
    run_scan(runs, "-i", str(feet), "--name", "feet", "--no-html")
    _same_candidates(_candidate_points(runs / "metres"), _candidate_points(runs / "feet"))
    source = json.loads((runs / "feet" / "run_params.json").read_text())["source"]
    assert source["crs"] == "NAD83 / Iowa North (ftUS)" and abs(source["z_to_metres"] - 1200 / 3937) < 1e-12

    # A folder mixing a metre file and a feet file is surveyed as one area.
    metric, mixed = tmp_path / "metric", tmp_path / "mixed"
    metric.mkdir()
    mixed.mkdir()
    shutil.copy(sample, metric / sample.name)
    subprocess.run(["pdal", "translate", str(sample), str(mixed / "west.laz"), "crop",
                    "--filters.crop.bounds=([647500,647905],[4772000,4773500])"], check=True, capture_output=True)
    _to_iowa_feet(sample, mixed / "east_ft.las", "([647905,648300],[4772000,4773500])")
    run_scan(runs, "-i", str(metric), "--name", "metric_folder", "--no-html", "--tile-km", "1")
    run_scan(runs, "-i", str(mixed), "--name", "mixed_folder", "--no-html", "--tile-km", "1")
    _same_candidates(_candidate_points(runs / "metric_folder"), _candidate_points(runs / "mixed_folder"))
    meta = json.loads((runs / "mixed_folder" / "run_params.json").read_text())
    assert any("Reprojecting" in n for n in meta["conversions"])


def test_sparse_ground_gives_a_dtm_without_gaps(tmp_path):
    """Thinned to about 0.4 points per m², a 1 m DTM has (nearly) only the voids of the full data."""
    import rasterio

    from mayascan.pointcloud import build_dtm_from_laz

    empty = {}
    for step in (1, 8):
        laz = tmp_path / f"every_{step}.laz"
        spec = tmp_path / "thin.json"
        spec.write_text(json.dumps({"pipeline": [str(REPO / "data" / "lidar" / "sample.laz"),
                                                 {"type": "filters.decimation", "step": step}, str(laz)]}))
        subprocess.run(["pdal", "pipeline", str(spec)], check=True, capture_output=True)
        build_dtm_from_laz(laz, tmp_path / f"dtm_{step}.tif", tmp_path / "tmp", resolution_m=1.0, try_smrf=False)
        with rasterio.open(tmp_path / f"dtm_{step}.tif") as src:
            empty[step] = (src.read(1) == src.nodata).mean()
    assert empty[8] < empty[1] + 0.005  # unfilled, an eighth of the points leaves several percent more empty
    assert not (tmp_path / "tmp" / "dtm_wide.tif").exists()


def test_a_classified_file_is_gridded_from_its_ground_class(tmp_path):
    """Roof points (class 6) with no ground under them must not become a 10 m block in the DTM."""
    import numpy as np
    import rasterio

    from mayascan.pointcloud import build_dtm_from_laz

    roofed = tmp_path / "roofed.laz"
    spec = tmp_path / "roof.json"
    block = "X > 647800 && X < 647840 && Y > 4772700 && Y < 4772740"
    spec.write_text(json.dumps({"pipeline": [
        str(REPO / "data" / "lidar" / "sample.laz"),
        {"type": "filters.assign", "value": [f"Classification = 6 WHERE {block}", "Z = Z + 10 WHERE Classification == 6"]},
        str(roofed)]}))
    subprocess.run(["pdal", "pipeline", str(spec)], check=True, capture_output=True)
    build_dtm_from_laz(roofed, tmp_path / "dtm.tif", tmp_path / "tmp", resolution_m=1.0, try_smrf=False)
    with rasterio.open(tmp_path / "dtm.tif") as src:
        dtm = src.read(1, masked=True)
        rows, cols = rasterio.transform.rowcol(src.transform, [647810, 647830], [4772730, 4772710])
    inside = dtm[min(rows):max(rows) + 1, min(cols):max(cols) + 1]
    assert inside.mask.all()  # no ground there: a void, not a roof
    assert np.isfinite(dtm.compressed()).all() and dtm.count() > 0.8 * dtm.size


def test_a_survey_gives_exactly_the_candidates_of_one_run(tmp_path):
    import csv

    sample = REPO / "data" / "lidar" / "sample.laz"
    folder, runs = tmp_path / "in", tmp_path / "runs"
    folder.mkdir()
    shutil.copy(sample, folder / sample.name)
    run_scan(runs, "-i", str(sample), "--name", "single", "--no-html")
    run_scan(runs, "-i", str(folder), "--name", "tiled", "--no-html", "--tile-km", "0.3", "--jobs", "2")

    def rows(name):
        keep = ("lon", "lat", "score", "prominence_m", "dome_m", "detected_by", "area_m2")
        return sorted(tuple(r[k] for k in keep) for r in csv.DictReader((runs / name / "candidates.csv").open()))

    single, tiled = rows("single"), rows("tiled")
    assert len(single) > 20 and single == tiled  # six tiles with seams through the data, same answer

def test_sample_tile_writes_all_outputs(tmp_path):
    run_scan(
        tmp_path, "-i", "data/lidar/sample.laz", "--name", "demo",
        "--pos-thresh", "0.35", "--min-peak", "0.2", "--min-density", "0",
    )
    out = tmp_path / "demo"
    for name in (
        "dtm.tif", "lrm.tif", "tpi.tif", "mound_density.tif", "candidates.csv", "candidates.geojson",
        "candidate_regions.geojson", "candidates.kml", "report.html", "report.md", "run_params.json",
        "point_density.tif",
    ):
        assert (out / name).stat().st_size > 0, name
    import csv

    rows = list(csv.DictReader((out / "candidates.csv").open()))
    assert rows and all(1.0 < float(r["point_density"]) < 10.0 for r in rows)  # the sample has about 3 ground points per m²
    params = json.loads((out / "run_params.json").read_text())
    assert params["suspected_height_normalized"] is False
    assert params["candidate_accounting"]["kept_candidates"] > 0


def test_app_first_run_produces_candidates(tmp_path):
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(REPO / "app.py"), default_timeout=300).run()
    next(t for t in app.text_input if t.label == "Runs directory").set_value(str(tmp_path))
    app.run()
    next(b for b in app.button if b.label == "▶ Run MayaScan").click().run()

    assert not app.exception
    assert not app.error
    (csv_path,) = tmp_path.glob("*/candidates.csv")
    assert len(csv_path.read_text().splitlines()) > 5
