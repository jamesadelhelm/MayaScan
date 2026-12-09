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
    run_scan(runs, "-i", str(parts), "--name", "parts", "--try-smrf", "--no-html", "--tile-km", "0.25")
    run_scan(runs, "-i", str(whole), "--name", "whole", "--try-smrf", "--no-html", "--tile-km", "1")

    def candidates(name):
        rows = csv.DictReader((runs / name / "candidates.csv").open())
        return sorted((round(float(r["lon"]), 7), round(float(r["lat"]), 7), r["score"]) for r in rows)

    split, one = candidates("parts"), candidates("whole")
    assert len(one) >= 13 and split == one  # four files in four tiles find what one file in one tile finds
    meta = json.loads((runs / "parts" / "run_params.json").read_text())
    assert len(meta["input_files"]) == 4 and {t["status"] for t in meta["tiles"]} == {"ok"}
    assert (runs / "parts" / "dtm.vrt").exists()

def test_sample_tile_writes_all_outputs(tmp_path):
    run_scan(
        tmp_path, "-i", "data/lidar/sample.laz", "--name", "demo",
        "--pos-thresh", "0.35", "--min-peak", "0.2", "--min-density", "0",
    )
    out = tmp_path / "demo"
    for name in (
        "dtm.tif", "lrm.tif", "tpi.tif", "mound_density.tif", "candidates.csv", "candidates.geojson",
        "candidate_regions.geojson", "candidates.kml", "report.html", "report.md", "run_params.json",
    ):
        assert (out / name).stat().st_size > 0, name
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
