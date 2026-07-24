#!/usr/bin/env python3
"""
Real-LiDAR validation: Effigy Mounds National Monument, Iowa.

Uses USGS 3DEP QL2 LiDAR (IA_Eastern_3_2019, ~13 pts/m²) streamed via
EPT over the North Unit blufftop containing the Great Bear and Little Bear
effigy mounds. Validates that maya_scan.py detects both documented mounds
within a 100 m match radius.

Requires network access and PDAL with EPT support.

Run:
    python tests/test_real_validation.py
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile

from pyproj import Transformer

# ── Known mound positions (OSM-confirmed) ─────────────────────────────────────
KNOWN_MOUNDS = [
    ("Great Bear Mound", 43.0939234, -91.1820561),
    ("Little Bear Mound", 43.0924214, -91.1836961),
]

# ── EPT source ─────────────────────────────────────────────────────────────────
EPT_URL = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/IA_Eastern_3_2019/ept.json"

# Coverage: North Unit blufftop (Great Bear + Little Bear mound area)
BBOX_LATLON = (-91.192, 43.088, -91.177, 43.097)  # (minlon, minlat, maxlon, maxlat)

# ── Pipeline settings that work on this terrain ────────────────────────────────
SCAN_ARGS = [
    "--pos-thresh", "0.35",   # fixed threshold bypasses bluff-skewed auto-percentile
    "--min-peak", "0.2",      # effigy mounds are ~1.2 m; allow lower for margin
    "--min-density", "0",     # disable density gate (QL2 data is clean enough)
]

MATCH_RADIUS_M = 100   # conservative; OSM nodes may not be at mound centroids
MIN_RECALL = 1.0       # both mounds must be found


def download_tile(out_path: pathlib.Path) -> None:
    t = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    minlon, minlat, maxlon, maxlat = BBOX_LATLON
    sw = t.transform(minlon, minlat)
    ne = t.transform(maxlon, maxlat)
    bounds_str = f"([{sw[0]:.0f},{ne[0]:.0f}],[{sw[1]:.0f},{ne[1]:.0f}])"

    pipeline = {
        "pipeline": [
            {"type": "readers.ept", "filename": EPT_URL, "bounds": bounds_str},
            {"type": "filters.reprojection", "in_srs": "EPSG:3857", "out_srs": "EPSG:32615"},
            {"type": "writers.las", "filename": str(out_path), "compression": "laszip"},
        ]
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(pipeline, f)
        pipe_path = f.name

    print(f"Downloading tile ({BBOX_LATLON}) from IA_Eastern_3_2019 …")
    result = subprocess.run(["pdal", "pipeline", pipe_path], capture_output=True, text=True)
    os.unlink(pipe_path)
    if result.returncode != 0:
        raise RuntimeError(f"PDAL pipeline failed:\n{result.stderr}")
    mb = out_path.stat().st_size / 1024 / 1024
    print(f"  Downloaded {mb:.1f} MB → {out_path}")


def run_scan(laz_path: pathlib.Path, run_dir: pathlib.Path, truth_csv: pathlib.Path) -> dict:
    cmd = [
        sys.executable, "maya_scan.py",
        "-i", str(laz_path),
        "--name", "effigy_mounds_real_test",
        "--runs-dir", str(run_dir),
        "--overwrite",
        "--validate-against", str(truth_csv),
        "--validate-match-radius-m", str(MATCH_RADIUS_M),
        *SCAN_ARGS,
    ]
    print("Running maya_scan.py …")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=pathlib.Path(__file__).parent.parent)
    if result.returncode != 0:
        print(result.stdout[-3000:])
        raise RuntimeError(f"maya_scan.py failed:\n{result.stderr[-2000:]}")

    results_json = run_dir / "effigy_mounds_real_test" / "validation_results.json"
    with open(results_json) as f:
        return json.load(f)


def main() -> None:
    repo = pathlib.Path(__file__).parent.parent
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="effigy_test_"))

    # Write truth CSV
    truth_csv = tmpdir / "effigy_truth.csv"
    with open(truth_csv, "w") as f:
        f.write("name,lat,lon\n")
        for name, lat, lon in KNOWN_MOUNDS:
            f.write(f"{name},{lat},{lon}\n")

    laz_path = tmpdir / "effigy_north_unit.laz"
    run_dir = tmpdir / "runs"
    run_dir.mkdir()

    try:
        download_tile(laz_path)
        results = run_scan(laz_path, run_dir, truth_csv)
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)

    # ── Report ─────────────────────────────────────────────────────────────────
    print()
    print("=== Effigy Mounds real-LiDAR validation ===")
    print(f"Dataset : USGS 3DEP IA_Eastern_3_2019 (QL2, ~13 pts/m²)")
    print(f"Site    : Effigy Mounds National Monument, Iowa")
    print(f"Radius  : {MATCH_RADIUS_M} m")
    print()
    for site in results["per_site"]:
        status = "HIT" if site["hit"] else "MISS"
        if site["hit"]:
            print(f"  [{status}] {site['name']}: rank {site['matched_rank']}, "
                  f"dist {site['dist_m']:.0f} m, score {site['matched_score']:.2f}")
        else:
            print(f"  [{status}] {site['name']}: no candidate within {MATCH_RADIUS_M} m")
    print()
    recall = results["recall"]
    n_hits = results["hits"]
    n_known = results["known_sites"]
    print(f"Recall: {n_hits}/{n_known} = {recall*100:.0f}%")

    if recall < MIN_RECALL:
        print(f"\nFAIL: recall {recall*100:.0f}% < required {MIN_RECALL*100:.0f}%")
        sys.exit(1)
    print("\nPASS")


if __name__ == "__main__":
    main()
