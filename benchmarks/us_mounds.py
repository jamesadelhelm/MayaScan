#!/usr/bin/env python3
"""
Real-terrain benchmark: mapped mounds at 27 US sites.

For each site in benchmarks/us_mounds_truth.geojson, downloads USGS 3DEP ground
points for the site's box, builds the 1 m DTM the pipeline uses, runs each
detector through the pipeline's own code, and scores candidates against the
mapped mounds. Everything downloaded is cached, so reruns are fast.

Scoring:
- A mapped outline counts as found if a candidate lies within its equivalent
  radius plus 10 m of its center; a point marker, within 25 m (markers are
  placed by hand and often sit beside the mound).
- Mounds within 30 m of the box edge or on nodata are skipped.
- Recall is measured at fixed candidate budgets (the top 10, 25 and 50
  candidates per km²) so detectors that report different numbers of
  candidates are compared fairly, and at each detector's default output.
- Every recall comes with its chance baseline: the recall expected if the
  same candidates were placed at random, i.e. the average share of valid
  terrain within each mound's match radius of a candidate.
- The 95% interval for recall at 25 per km² resamples sites.

The "tune" sites were used to design the prominence detector; the "test"
sites were not looked at until its design was fixed. Mapped mounds that have
been plowed flat or are mislocated count as misses for every detector, and
real mounds that are not mapped count against them as false positives.

Run (needs network access and PDAL):
    python benchmarks/us_mounds.py
    python benchmarks/us_mounds.py --split test --per-site
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mayascan import pipeline  # noqa: E402
from mayascan.params import Params  # noqa: E402
from mayascan.pointcloud import build_dtm_from_laz  # noqa: E402
from mayascan.threedep import AreaRequest, BBox, default_cache_dir  # noqa: E402

TRUTH = Path(__file__).with_name("us_mounds_truth.geojson")
BUDGETS = (10, 25, 50)
EDGE_M = 30.0
POINT_RADIUS_M = 25.0
OUTLINE_PAD_M = 10.0


def site_dtm(site: dict, cache_dir: Path) -> Path:
    out = cache_dir / "benchmark" / f"{site['id']}_dtm.tif"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        laz, _ = AreaRequest(BBox.parse(site["bbox"]), cache_dir=cache_dir).fetch()
        with tempfile.TemporaryDirectory() as tmp:
            build_dtm_from_laz(laz, out, Path(tmp), resolution_m=1.0, try_smrf=False)
    return out


def truth_in_pixels(features: list[dict], terrain: pipeline.Terrain) -> list[dict]:
    to_dtm = Transformer.from_crs("EPSG:4326", terrain.profile["crs"], always_xy=True)
    inv = ~terrain.transform
    h, w = terrain.dtm.shape
    edge = EDGE_M / terrain.res_m
    out = []
    for f in features:
        p = f["properties"]
        col, row = inv * to_dtm.transform(p["label_lon"], p["label_lat"])
        col, row = col - 0.5, row - 0.5  # pixel-center coordinates, like candidates
        if not (edge <= col < w - edge and edge <= row < h - edge):
            continue
        if not np.isfinite(terrain.dtm[int(round(row)), int(round(col))]):
            continue
        radius = math.sqrt(p["area_m2"] / math.pi) + OUTLINE_PAD_M if p["area_m2"] else POINT_RADIUS_M
        out.append({"name": p["name"] or p["osm_id"], "row": row, "col": col, "r_px": radius / terrain.res_m})
    return out


def score(cands: list[tuple[float, float]], truth: list[dict], valid: np.ndarray) -> tuple[int, float]:
    """(mounds found, expected number found by chance) for candidates given as (row, col)."""
    if not cands or not truth:
        return 0, 0.0
    away = np.ones(valid.shape, bool)
    for r, c in cands:
        away[min(valid.shape[0] - 1, max(0, round(r))), min(valid.shape[1] - 1, max(0, round(c)))] = False
    dist = distance_transform_edt(away)
    n_valid = valid.sum()
    hits, chance = 0, 0.0
    pts = np.array(cands)
    for t in truth:
        hits += bool(np.hypot(pts[:, 0] - t["row"], pts[:, 1] - t["col"]).min() <= t["r_px"])
        chance += np.count_nonzero((dist <= t["r_px"]) & valid) / n_valid
    return hits, chance


def _prominence(params: Params, terrain, out_dir, to_ll):
    p = replace(params, mound_min_prominence_m=0.05)  # rank deep, then cut for the default output
    cands = pipeline._find_mounds_by_prominence(terrain, out_dir, to_ll, p).candidates
    return cands, [c for c in cands if c.relief_m >= params.mound_min_prominence_m]  # cut on height, rank by score


def detectors(params: Params) -> dict:
    def prominence(terrain, out_dir, crs, to_ll):
        return _prominence(params, terrain, out_dir, to_ll)

    def prominence_only(terrain, out_dir, crs, to_ll):  # without the dome fit, for comparison
        return _prominence(replace(params, mound_dome_fit=0.0), terrain, out_dir, to_ll)

    def prominence_shape(terrain, out_dir, crs, to_ll):  # ranked by height × footprint regularity
        return _prominence(replace(params, mound_shape_ranking=True), terrain, out_dir, to_ll)

    def prominence_rough(terrain, out_dir, crs, to_ll):  # with the rough-ground filter (--mound-min-retention 0.3)
        return _prominence(replace(params, mound_min_retention=0.3), terrain, out_dir, to_ll)

    def lrm(terrain, out_dir, crs, to_ll):
        cands = pipeline._find_mounds_by_lrm(terrain, out_dir, crs, to_ll, replace(params, detector="lrm")).candidates
        return cands, cands

    return {"prominence": prominence, "prominence-only": prominence_only, "prominence-shape": prominence_shape,
            "prominence-rough": prominence_rough, "lrm": lrm}


def run_site(site: dict, features: list[dict], names: list[str], cache_dir: Path) -> dict:
    params = Params(terrain_views=False, html_report=False)
    with tempfile.TemporaryDirectory() as tmp:
        terrain = pipeline._build_terrain(site_dtm(site, cache_dir), Path(tmp), params)
        crs = CRS.from_user_input(terrain.profile["crs"])
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        truth = truth_in_pixels(features, terrain)
        valid = np.isfinite(terrain.dtm)
        area_km2 = valid.sum() * terrain.res_m ** 2 / 1e6
        result = {"site": site["id"], "split": site["split"], "mounds": len(truth), "area_km2": round(area_km2, 3)}
        for name in names:
            ranked, default = detectors(params)[name](terrain, Path(tmp), crs, to_ll)
            ranked = sorted(ranked, key=lambda c: c.score, reverse=True)
            row = {}
            for b in BUDGETS:
                top = ranked[: max(1, round(b * area_km2))]
                row[str(b)] = score([(c.px_y, c.px_x) for c in top], truth, valid)
            row["default"] = score([(c.px_y, c.px_x) for c in default], truth, valid)
            row["default_count"] = len(default)
            result[name] = row
    return result


def summarize(results: list[dict], name: str, key: str) -> tuple[int, int, float]:
    hits = sum(r[name][key][0] for r in results)
    chance = sum(r[name][key][1] for r in results)
    return hits, sum(r["mounds"] for r in results), chance


def bootstrap(results: list[dict], name: str, key: str = "25", reps: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    vals = []
    for _ in range(reps):
        sample = [rng.choice(results) for _ in results]
        n = sum(r["mounds"] for r in sample)
        vals.append(sum(r[name][key][0] for r in sample) / n if n else 0.0)
    vals.sort()
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]


def table(results: list[dict], names: list[str], label: str) -> str:
    n = sum(r["mounds"] for r in results)
    lines = [
        f"### {label}: {len(results)} sites, {n} mapped mounds, {sum(r['area_km2'] for r in results):.1f} km²",
        "",
        "| Detector | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output | 95% CI at 25 / km² |",
        "|---|---|---|---|---|---|",
    ]
    for name in names:
        cells = []
        for key in (*map(str, BUDGETS), "default"):
            hits, total, chance = summarize(results, name, key)
            cells.append(f"{hits}/{total} = {hits / total:.0%} (chance {chance / total:.0%})")
        count = sum(r[name]["default_count"] for r in results)
        cells[-1] += f", {count} candidates"
        lo, hi = bootstrap(results, name)
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {lo:.0%}–{hi:.0%} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("tune", "test", "all"), default="all")
    ap.add_argument("--detectors", default="prominence,lrm")
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    ap.add_argument("--per-site", action="store_true", help="Also print one row per site")
    ap.add_argument("--json", type=Path, help="Write per-site results here")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.WARNING)

    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    names = [d.strip() for d in args.detectors.split(",") if d.strip()]
    sites = [s for s in truth["sites"] if args.split in ("all", s["split"])]
    results = []
    for s in sites:
        feats = [f for f in truth["features"] if f["properties"]["site"] == s["id"]]
        try:
            r = run_site(s, feats, names, args.cache_dir)
        except Exception as exc:  # report and continue: one bad download should not stop the run
            print(f"{s['id']}: skipped ({exc})", file=sys.stderr)
            continue
        results.append(r)
        found = ", ".join(f"{n} {r[n]['25'][0]}/{r['mounds']}" for n in names)
        print(f"{s['id']:<28} {s['split']:<4} at 25/km²: {found}", file=sys.stderr, flush=True)

    print()
    for split in ("tune", "test"):
        subset = [r for r in results if r["split"] == split]
        if subset:
            print(table(subset, names, "Tuning sites" if split == "tune" else "Held-out test sites"))
            print()
    if args.per_site:
        print("| Site | Split | Mounds | " + " | ".join(f"{n} @25/km²" for n in names) + " |")
        print("|---|---|---|" + "---|" * len(names))
        for r in results:
            print(f"| {r['site']} | {r['split']} | {r['mounds']} | " + " | ".join(str(r[n]["25"][0]) for n in names) + " |")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
