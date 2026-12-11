#!/usr/bin/env python3
"""
Real-terrain benchmark: mapped mounds at US sites (27 tune and test sites, 87 fresh).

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
sites were not looked at until its design was fixed. The "fresh" sites (every
other mound mapped in OpenStreetMap with 3DEP coverage, mostly single mounds)
were added after release 0.4.0 and first scored with it. Mapped mounds that have
been plowed flat or are mislocated count as misses for every detector, and
real mounds that are not mapped count against them as false positives.

Run (needs network access and PDAL):
    python benchmarks/us_mounds.py
    python benchmarks/us_mounds.py --split test --per-site
"""
from __future__ import annotations

import argparse
import copy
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


# Modern features no candidate should be: drivable roads, railways (also disused: their beds stay),
# buildings and mapped embankments. Footpaths and tracks are left out: park trails run beside mounds.
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_QUERY = """[out:json][timeout:90];
(way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|living_street|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link|road)$"]({b});
 way["railway"~"^(rail|abandoned|disused|light_rail|narrow_gauge|preserved)$"]({b});
 way["building"]({b}); way["man_made"~"^(embankment|dyke)$"]({b}); way["embankment"="yes"]({b}); way["dike"]({b}););
out geom;"""
LINE_BUFFER_M = 6.0  # half a two-lane road with its shoulders, or a rail bed
BUILDING_BUFFER_M = 2.0


def site_infrastructure(site: dict, cache_dir: Path) -> list[dict] | None:
    """OpenStreetMap ways (roads, railways, buildings, embankments) in the site box, cached; None if unavailable."""
    out = cache_dir / "osm" / f"{site['id']}.json"
    if not out.exists():
        import ssl
        import urllib.parse
        import urllib.request

        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        w, s, e, n = site["bbox"].split(",")
        body = urllib.parse.urlencode({"data": OVERPASS_QUERY.replace("{b}", f"{s},{w},{n},{e}")}).encode()
        req = urllib.request.Request(OVERPASS_URL, data=body, headers={"User-Agent": "mayascan-benchmark"})
        try:
            data = urllib.request.urlopen(req, context=ctx, timeout=180).read()
            json.loads(data)
        except Exception as exc:  # the junk count is optional; recall does not need it
            print(f"{site['id']}: no OSM infrastructure ({exc})", file=sys.stderr)
            return None
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return json.loads(out.read_text(encoding="utf-8"))["elements"]


def infrastructure_mask(ways: list[dict], terrain: pipeline.Terrain) -> np.ndarray:
    """Cells within LINE_BUFFER_M of a road, railway or embankment line, or BUILDING_BUFFER_M of a building."""
    from rasterio.features import rasterize
    from shapely.geometry import LineString, Polygon

    to_dtm = Transformer.from_crs("EPSG:4326", terrain.profile["crs"], always_xy=True)
    shapes = []
    for w in ways:
        pts = [to_dtm.transform(p["lon"], p["lat"]) for p in w.get("geometry", []) if p]
        if len(pts) < 2:
            continue
        if "building" in w.get("tags", {}) and len(pts) >= 4 and pts[0] == pts[-1]:
            shapes.append(Polygon(pts).buffer(BUILDING_BUFFER_M))
        else:
            shapes.append(LineString(pts).buffer(LINE_BUFFER_M))
    if not shapes:
        return np.zeros(terrain.dtm.shape, bool)
    return rasterize(((g, 1) for g in shapes), out_shape=terrain.dtm.shape, transform=terrain.transform,
                     fill=0, dtype="uint8").astype(bool)


def on_infrastructure(cands: list[tuple[float, float]], mask: np.ndarray) -> int:
    h, w = mask.shape
    return sum(bool(mask[min(h - 1, max(0, round(r))), min(w - 1, max(0, round(c)))]) for r, c in cands)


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


def footprint_cover(cands: list, shape: tuple[int, int], pad_px: float) -> np.ndarray:
    """Cells inside any candidate's half-height footprint, grown by pad_px (a dot of pad_px without one)."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine
    from shapely.geometry import Point, Polygon

    shapes = []
    for c in cands:
        ring = getattr(c, "footprint_rc", None)
        poly = Polygon([(col + 0.5, row + 0.5) for row, col in ring]) if ring and len(ring) >= 4 else None
        if poly is None or not poly.is_valid or poly.area <= 0:
            poly = Point(c.px_x + 0.5, c.px_y + 0.5).buffer(0.5)
        shapes.append(poly)
    if not shapes:
        return np.zeros(shape, bool)
    inside = rasterize(((g, 1) for g in shapes), out_shape=shape, transform=Affine.identity(), fill=0,
                       dtype="uint8", all_touched=True).astype(bool)
    return distance_transform_edt(~inside) <= pad_px


def score_footprints(cands: list, truth: list[dict], valid: np.ndarray, pad_px: float) -> tuple[int, float]:
    """Like score(), but a mound also counts as found when it lies inside a candidate's footprint plus pad_px.

    Large mounds are often marked off their summit, and a long mound may carry several markers; the
    candidate's outline covers them even when its peak is far away. Chance is scored the same way:
    the share of valid terrain within the match radius of a candidate or inside a padded footprint.
    """
    if not cands or not truth:
        return 0, 0.0
    cover = footprint_cover(cands, valid.shape, pad_px)
    away = np.ones(valid.shape, bool)
    for c in cands:
        away[min(valid.shape[0] - 1, max(0, round(c.px_y))), min(valid.shape[1] - 1, max(0, round(c.px_x)))] = False
    dist = distance_transform_edt(away)
    n_valid = valid.sum()
    pts = np.array([(c.px_y, c.px_x) for c in cands])
    h, w = valid.shape
    hits, chance = 0, 0.0
    for t in truth:
        r, col = min(h - 1, max(0, round(t["row"]))), min(w - 1, max(0, round(t["col"])))
        hits += bool(np.hypot(pts[:, 0] - t["row"], pts[:, 1] - t["col"]).min() <= t["r_px"] or cover[r, col])
        chance += np.count_nonzero(((dist <= t["r_px"]) | cover) & valid) / n_valid
    return hits, chance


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


_DETECTED: list = []  # [(terrain, settings, candidates)] for the current site, so ranking variants reuse it


def _prominence(params: Params, terrain, out_dir, to_ll):
    p = replace(params, mound_min_prominence_m=0.05)  # rank deep, then cut for the default output
    hit = [c for t, s, c in _DETECTED if t is terrain and s == repr(p)]  # holding terrain keeps its id from reuse
    if not hit:
        if _DETECTED and _DETECTED[0][0] is not terrain:
            _DETECTED.clear()  # one site at a time
        hit = [pipeline._find_mounds_by_prominence(terrain, out_dir, to_ll, p).candidates]
        _DETECTED.append((terrain, repr(p), hit[0]))
    cands = copy.deepcopy(hit[0])
    return cands, [c for c in cands if c.relief_m >= params.mound_min_prominence_m]  # cut on height, rank by score


def detectors(params: Params) -> dict:
    def prominence(terrain, out_dir, crs, to_ll):
        return _prominence(params, terrain, out_dir, to_ll)

    def prominence_only(terrain, out_dir, crs, to_ll):  # summits only: without the dome and ridge fits
        return _prominence(replace(params, mound_dome_fit=0.0, mound_linear_fit=0.0), terrain, out_dir, to_ll)

    def prominence_nolinear(terrain, out_dir, crs, to_ll):  # without the ridge fit for linear mounds
        return _prominence(replace(params, mound_linear_fit=0.0), terrain, out_dir, to_ll)

    def prominence_shape(terrain, out_dir, crs, to_ll):  # ranked by height × footprint regularity
        return _prominence(replace(params, mound_shape_ranking=True), terrain, out_dir, to_ll)

    def prominence_rough(terrain, out_dir, crs, to_ll):  # with the rough-ground filter (--mound-min-retention 0.3)
        return _prominence(replace(params, mound_min_retention=0.3), terrain, out_dir, to_ll)

    def prominence_height(terrain, out_dir, crs, to_ll):  # ranked by height alone (the default before 0.4)
        return _prominence(replace(params, mound_ridge_demotion=False, mound_steep_demotion=False,
                                           mound_likeness_ranking=False), terrain, out_dir, to_ll)

    def lrm(terrain, out_dir, crs, to_ll):
        cands = pipeline._find_mounds_by_lrm(terrain, out_dir, crs, to_ll, replace(params, detector="lrm")).candidates
        return cands, cands

    return {"prominence": prominence, "prominence-only": prominence_only, "prominence-nolinear": prominence_nolinear,
            "prominence-shape": prominence_shape,
            "prominence-rough": prominence_rough, "prominence-height": prominence_height, "lrm": lrm}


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
        ways = site_infrastructure(site, cache_dir)
        mask = infrastructure_mask(ways, terrain) & valid if ways is not None else None
        if mask is not None:
            result["infra_share"] = float(mask.sum() / max(1, valid.sum()))  # where random candidates would land
            result["mounds_on_infra"] = on_infrastructure([(t["row"], t["col"]) for t in truth], mask)
        for name in names:
            ranked, default = detectors(params)[name](terrain, Path(tmp), crs, to_ll)
            ranked = sorted(ranked, key=lambda c: c.score, reverse=True)
            row = {}
            for b in BUDGETS:
                top = ranked[: max(1, round(b * area_km2))]
                row[str(b)] = score([(c.px_y, c.px_x) for c in top], truth, valid)
                row[f"fp_{b}"] = score_footprints(top, truth, valid, OUTLINE_PAD_M / terrain.res_m)
                if mask is not None:
                    row[f"infra_{b}"] = (on_infrastructure([(c.px_y, c.px_x) for c in top], mask), len(top))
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
    lines += [
        "",
        "Counting a mound as found also when it lies inside a candidate's footprint plus "
        f"{OUTLINE_PAD_M:g} m (markers off large mounds, several markers on one long mound), with chance scored the same way:",
        "",
        "| Detector | Top 10 / km² | Top 25 / km² | Top 50 / km² |",
        "|---|---|---|---|",
    ]
    for name in names:
        cells = []
        for b in BUDGETS:
            hits, total, chance = summarize(results, name, f"fp_{b}")
            cells.append(f"{hits}/{total} = {hits / total:.0%} (chance {chance / total:.0%})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    with_osm = [r for r in results if "infra_share" in r]
    if with_osm:
        on = sum(r["mounds_on_infra"] for r in with_osm)
        lines += [
            "",
            f"Top candidates on a mapped road, railway, embankment or building (OpenStreetMap, {len(with_osm)} sites; "
            f"{on} of the mapped mounds lie there too):",
            "",
            "| Detector | Top 10 / km² | Top 25 / km² | Top 50 / km² |",
            "|---|---|---|---|",
        ]
        for name in names:
            cells = []
            for b in BUDGETS:
                k = sum(r[name][f"infra_{b}"][0] for r in with_osm)
                n_c = sum(r[name][f"infra_{b}"][1] for r in with_osm)
                rand = sum(r["infra_share"] * r[name][f"infra_{b}"][1] for r in with_osm)
                cells.append(f"{k}/{n_c} = {k / max(1, n_c):.0%} (random {rand / max(1, n_c):.0%})")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("tune", "test", "fresh", "all"), default="all")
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
        print(f"{s['id']:<28} {s['split']:<5} at 25/km²: {found}", file=sys.stderr, flush=True)

    print()
    labels = {"tune": "Tuning sites", "test": "Held-out test sites", "fresh": "Fresh held-out sites"}
    for split, label in labels.items():
        subset = [r for r in results if r["split"] == split]
        if subset:
            print(table(subset, names, label))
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
