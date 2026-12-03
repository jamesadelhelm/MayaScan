#!/usr/bin/env python3
"""
Real-terrain benchmark: Effigy Mounds National Monument, Iowa.

Streams USGS 3DEP LiDAR (IA_Eastern_3_2019, ~13 pts/m²) and scores the pipeline
against two mound positions from OpenStreetMap at several match radii. Each
recall figure is printed next to its chance baseline: the fraction of the tile
that lies within that radius of any candidate.

This is a benchmark, not a pass/fail test. Requires network access and PDAL
with EPT support.

Run:
    python benchmarks/effigy_mounds.py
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

MATCH_RADII_M = (25, 50, 100)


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


def run_scan(laz_path: pathlib.Path, run_dir: pathlib.Path, truth_csv: pathlib.Path, radius_m: int) -> dict:
    name = f"effigy_r{radius_m}"
    cmd = [
        sys.executable, "maya_scan.py",
        "-i", str(laz_path),
        "--name", name,
        "--runs-dir", str(run_dir),
        "--overwrite", "--no-html",
        "--validate-against", str(truth_csv),
        "--validate-match-radius-m", str(radius_m),
        *SCAN_ARGS,
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, cwd=pathlib.Path(__file__).parent.parent, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"maya_scan.py failed:\n{result.stderr[-2000:]}")
    return json.loads((run_dir / name / "validation_results.json").read_text())


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="effigy_") as tmp:
        tmpdir = pathlib.Path(tmp)
        truth_csv = tmpdir / "truth.csv"
        truth_csv.write_text(
            "name,lat,lon\n" + "".join(f"{n},{lat},{lon}\n" for n, lat, lon in KNOWN_MOUNDS)
        )
        laz_path = tmpdir / "effigy_north_unit.laz"
        download_tile(laz_path)

        results = [(r, run_scan(laz_path, tmpdir / "runs", truth_csv, r)) for r in MATCH_RADII_M]

    print()
    print("| Match radius | Recall | Chance baseline | Candidates |")
    print("|---|---|---|---|")
    for radius, res in results:
        print(
            f"| {radius} m | {res['hits']}/{res['known_sites']} "
            f"| {res['chance_hit_rate']:.1%} | {res['total_candidates']} |"
        )
    print()
    for site in results[0][1]["per_site"]:
        print(f"{site['name']}: nearest candidate {site['dist_m']} m away")


if __name__ == "__main__":
    main()
