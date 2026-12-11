#!/usr/bin/env python3
"""
Barrow benchmark in the Netherlands: protected barrows on the national LiDAR terrain model (AHN).

A second, independent check of the mound detector, in another country and with an official
answer key instead of OpenStreetMap:

- Answer key: national archaeological monuments (rijksmonumenten) whose register description is one
  barrow ("Terrein waarin een grafheuvel", "Grafheuvel met 10 meterzone", ...), from the Cultural
  Heritage Agency's (RCE) open linked data. Their polygons are the protected ground, usually the
  barrow and a zone around it (median 1,060 m²), so a barrow is scored at the polygon's centre with
  the US benchmark's rule for outlines: found if a candidate lies within the polygon's equivalent
  radius plus 10 m. Monuments with several barrows ("Terrein waarin 3 grafheuvels") are not scored,
  because the register does not place each barrow.
- Sites: the single barrows, grouped as the US sites are (within 800 m of each other), each group's
  box padded by 200 m, split alternately into tuning and test sites.
- Terrain: AHN's 0.5 m DTM from PDOK's WCS, averaged to 1 m by MayaScan's raster input. AHN grids
  ground points without interpolating, so it is close to the DTM MayaScan builds from points.
- Scoring, budgets and chance are the US benchmark's (benchmarks/us_mounds.py).

Barrows that are not national monuments are not in the key, so real barrows found outside it count
against the detector. As a lower bound on precision, the run also counts the top candidates that lie
on any barrow monument (within 10 m of its polygon), those with several barrows included, against
the share of the ground such monuments cover. Protected barrows are mostly on heath and
in woodland, often restored, so they are on average better preserved than barrows in farmland.

Run (needs network access; data are cached in ~/.cache/mayascan/nl):
    python benchmarks/nl_barrows.py --split tune

Answer key: Rijksdienst voor het Cultureel Erfgoed, Rijksmonumentenregister (CC0). Terrain: Actueel
Hoogtebestand Nederland (AHN), via PDOK (CC0).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import us_mounds as um  # noqa: E402

from mayascan import pipeline  # noqa: E402
from mayascan.dtm_input import fill_small_gaps, scan_rasters, write_dtm  # noqa: E402
from mayascan.params import Params  # noqa: E402
from mayascan.threedep import default_cache_dir  # noqa: E402

SPARQL = "https://api.linkeddata.cultureelerfgoed.nl/datasets/rce/cho/services/cho/sparql"
WCS = "https://service.pdok.nl/rws/ahn/wcs/v1_0"
UA = {"User-Agent": "mayascan-benchmark"}
QUERY = """PREFIX ceo: <https://linkeddata.cultureelerfgoed.nl/def/ceo#>
SELECT DISTINCT ?num ?oms ?wkt WHERE {
  ?m ceo:rijksmonumentnummer ?num ; ceo:heeftOmschrijving/ceo:omschrijving ?oms ; ceo:heeftGeometrie/ceo:asWKT-RD ?wkt .
  FILTER(CONTAINS(LCASE(?oms), "grafheuvel"))
}"""
ONE_BARROW = re.compile(r"^\s*(terrein waarin (een |één )?grafheuvel\b(?!s)|grafheuvel\b(?!s))", re.I)
LINK_M = 800.0
PAD_M = 200.0
PIECE_M = 1000
MONUMENT_PAD_M = 10.0


def _post(url: str, data: dict, accept: str, timeout: float = 300.0) -> bytes:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(),
                                 headers={**UA, "Accept": accept, "Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _register_rows(cache: Path) -> list[dict]:
    out = cache / "register_barrows.json"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = json.loads(_post(SPARQL, {"query": QUERY}, "application/sparql-results+json"))["results"]["bindings"]
        out.write_text(json.dumps(rows), encoding="utf-8")
    return json.loads(out.read_text(encoding="utf-8"))


def register_barrows(cache: Path) -> list[dict]:
    """Single-barrow national monuments: number, description and polygon (RD New, EPSG:28992)."""
    from shapely import wkt

    barrows = {}
    for r in _register_rows(cache):
        oms, geom = r["oms"]["value"], r["wkt"]["value"]
        if not ONE_BARROW.match(oms) or not geom.upper().startswith(("POLYGON", "MULTIPOLYGON")):
            continue
        g = wkt.loads(geom)
        c = g.centroid
        barrows.setdefault(r["num"]["value"], {"num": r["num"]["value"], "description": oms.strip()[:120],
                                               "x": c.x, "y": c.y, "area_m2": g.area})
    return sorted(barrows.values(), key=lambda b: int(b["num"]))


def barrow_monuments(cache: Path) -> list:
    """Polygons of every national monument whose description names a barrow, several-barrow monuments included."""
    from shapely import wkt

    return [wkt.loads(r["wkt"]["value"]) for r in _register_rows(cache)
            if r["wkt"]["value"].upper().startswith(("POLYGON", "MULTIPOLYGON"))]


def monument_mask(monuments: list, terrain: pipeline.Terrain) -> np.ndarray:
    """Cells within MONUMENT_PAD_M of a barrow monument's polygon."""
    from rasterio.features import rasterize
    from shapely.geometry import box

    h, w = terrain.dtm.shape
    t = terrain.transform
    frame = box(t.c, t.f + h * t.e, t.c + w * t.a, t.f).buffer(MONUMENT_PAD_M)
    shapes = [g.buffer(MONUMENT_PAD_M) for g in monuments if g.intersects(frame)]
    if not shapes:
        return np.zeros((h, w), bool)
    return rasterize(((g, 1) for g in shapes), out_shape=(h, w), transform=t, fill=0, dtype="uint8").astype(bool)


def group_sites(barrows: list[dict], prefix: str = "rm-") -> list[dict]:
    """Barrows within LINK_M of each other form a site: its box, padded by PAD_M, alternately tune or test."""
    parent = list(range(len(barrows)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(barrows):
        for j in range(i + 1, len(barrows)):
            if math.hypot(a["x"] - barrows[j]["x"], a["y"] - barrows[j]["y"]) < LINK_M:
                parent[root(i)] = root(j)
    groups: dict[int, list[dict]] = {}
    for i, b in enumerate(barrows):
        groups.setdefault(root(i), []).append(b)
    sites = []
    for n, g in enumerate(sorted(groups.values(), key=lambda g: int(g[0]["num"]))):
        xs, ys = [b["x"] for b in g], [b["y"] for b in g]
        box = (math.floor(min(xs) - PAD_M), math.floor(min(ys) - PAD_M), math.ceil(max(xs) + PAD_M), math.ceil(max(ys) + PAD_M))
        sites.append({"id": f"{prefix}{g[0]['num']}", "split": ("tune", "test")[n % 2], "box": box, "barrows": g})
    return sites


def _ahn(x0: int, y0: int, x1: int, y1: int) -> bytes:
    query = urllib.parse.urlencode({"service": "WCS", "version": "2.0.1", "request": "GetCoverage",
                                    "CoverageId": "dtm_05m", "format": "image/tiff"})
    query += f"&subset=x({x0},{x1})&subset=y({y0},{y1})"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{WCS}?{query}", headers=UA), timeout=300) as resp:
                data = resp.read()
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(30 * (attempt + 1))
    if data[:4] not in (b"II*\x00", b"MM\x00*"):
        raise RuntimeError(f"WCS returned no GeoTIFF: {data[:200]!r}")
    return data


def site_dtm(site: dict, cache: Path) -> Path:
    """AHN 0.5 m DTM for the site's box, averaged to MayaScan's 1 m grid."""
    out = cache / "dtm" / f"{site['id']}.tif"
    if out.exists():
        return _gaps_filled(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = site["box"]
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for px in range(x0, x1, PIECE_M):  # the WCS refuses large requests: fetch 1 km pieces
            for py in range(y0, y1, PIECE_M):
                raw = Path(tmp) / f"ahn_{px}_{py}.tif"
                raw.write_bytes(_ahn(px, py, min(px + PIECE_M, x1), min(py + PIECE_M, y1)))
                parts.append(raw)
        scan = scan_rasters(parts, 1.0)
        part = out.with_suffix(".part.tif")
        write_dtm(scan.files, part, scan.crs, scan.res_m, (float(x0), float(y0), float(x1), float(y1)))
        part.rename(out)
    return _gaps_filled(out)


def _gaps_filled(dtm: Path) -> Path:
    """The DTM as MayaScan's raster input now writes it, for DTMs cached before it filled small gaps."""
    import rasterio

    filled = dtm.with_name(dtm.stem + ".filled.tif")
    if filled.exists():
        return filled
    with rasterio.open(dtm) as src:
        z, profile = src.read(1, masked=True).filled(np.nan).astype("float32"), src.profile
    if not fill_small_gaps(z, abs(profile["transform"].a)):
        return dtm
    part = filled.with_suffix(".part.tif")
    with rasterio.open(part, "w", **profile) as dst:
        dst.write(np.where(np.isfinite(z), z, profile["nodata"]).astype("float32"), 1)
    part.rename(filled)
    return filled


def truth_in_pixels(barrows: list[dict], terrain: pipeline.Terrain) -> list[dict]:
    inv = ~terrain.transform
    h, w = terrain.dtm.shape
    edge = um.EDGE_M / terrain.res_m
    out = []
    for b in barrows:
        col, row = inv * (b["x"], b["y"])
        col, row = col - 0.5, row - 0.5
        if not (edge <= col < w - edge and edge <= row < h - edge):
            continue
        if not np.isfinite(terrain.dtm[int(round(row)), int(round(col))]):
            continue
        radius = math.sqrt(b["area_m2"] / math.pi) + um.OUTLINE_PAD_M
        out.append({"name": b["num"], "row": row, "col": col, "r_px": radius / terrain.res_m})
    return out


def run_site(site: dict, names: list[str], cache: Path, monuments: list | None = None, dtm: Path | None = None) -> dict:
    params = Params(terrain_views=False, html_report=False)
    with tempfile.TemporaryDirectory() as tmp:
        terrain = pipeline._build_terrain(dtm or site_dtm(site, cache), Path(tmp), params)
        crs = CRS.from_user_input(terrain.profile["crs"])
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        truth = truth_in_pixels(site["barrows"], terrain)
        valid = np.isfinite(terrain.dtm)
        area_km2 = valid.sum() * terrain.res_m ** 2 / 1e6
        result = {"site": site["id"], "split": site["split"], "mounds": len(truth), "area_km2": round(area_km2, 3)}
        mask = monument_mask(monuments, terrain) & valid if monuments is not None else None
        if mask is not None:
            result["monument_share"] = float(mask.sum() / max(1, valid.sum()))  # where random candidates would land
        for name in names:
            ranked, default = um.detectors(params)[name](terrain, Path(tmp), crs, to_ll)
            ranked = sorted(ranked, key=lambda c: c.score, reverse=True)
            row = {}
            for b in um.BUDGETS:
                top = ranked[: max(1, round(b * area_km2))]
                row[str(b)] = um.score([(c.px_y, c.px_x) for c in top], truth, valid)
                row[f"fp_{b}"] = um.score_footprints(top, truth, valid, um.OUTLINE_PAD_M / terrain.res_m)
                if mask is not None:
                    row[f"monument_{b}"] = (um.on_infrastructure([(c.px_y, c.px_x) for c in top], mask), len(top))
            row["default"] = um.score([(c.px_y, c.px_x) for c in default], truth, valid)
            row["default_count"] = len(default)
            result[name] = row
    return result


def monument_table(results: list[dict], names: list[str],
                   kind: str = "monument naming a barrow, several-barrow monuments included") -> str:
    """Top candidates on a barrow monument: a lower bound on precision, against random candidates."""
    lines = [
        f"Top candidates on a monument (within {MONUMENT_PAD_M:g} m of any {kind}): a lower bound on precision, "
        "since mounds outside the register count as misses. Random is the share of the ground such monuments cover.",
        "",
        "| Detector | Top 10 / km² | Top 25 / km² | Top 50 / km² |",
        "|---|---|---|---|",
    ]
    for name in names:
        cells = []
        for b in um.BUDGETS:
            k = sum(r[name][f"monument_{b}"][0] for r in results)
            n = sum(r[name][f"monument_{b}"][1] for r in results)
            rand = sum(r["monument_share"] * r[name][f"monument_{b}"][1] for r in results)
            cells.append(f"{k}/{n} = {k / max(1, n):.0%} (random {rand / max(1, n):.0%})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("tune", "test", "all"), default="all")
    ap.add_argument("--detectors", default="prominence,lrm")
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir() / "nl")
    ap.add_argument("--per-site", action="store_true")
    ap.add_argument("--json", type=Path, help="Write per-site results here")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.WARNING)

    sites = [s for s in group_sites(register_barrows(args.cache_dir)) if args.split in ("all", s["split"])]
    monuments = barrow_monuments(args.cache_dir)
    names = [d.strip() for d in args.detectors.split(",") if d.strip()]
    results = []
    for s in sites:
        try:
            r = run_site(s, names, args.cache_dir, monuments)
        except Exception as exc:  # one bad download should not stop the run
            print(f"{s['id']}: skipped ({exc})", file=sys.stderr, flush=True)
            continue
        if not r["mounds"]:
            print(f"{s['id']}: no barrow on data in the box", file=sys.stderr, flush=True)
            continue
        results.append(r)
        found = ", ".join(f"{n} {r[n]['25'][0]}/{r['mounds']}" for n in names)
        print(f"{s['id']:<12} {s['split']:<5} at 25/km²: {found}", file=sys.stderr, flush=True)

    print()
    for split, label in (("tune", "tuning sites"), ("test", "held-out test sites")):
        subset = [r for r in results if r["split"] == split]
        if subset:
            print(um.table(subset, names, f"Dutch barrows, {label}"))
            print()
            print(monument_table(subset, names))
            print()
    if args.per_site:
        print("| Site | Split | Barrows | " + " | ".join(f"{n} @25/km²" for n in names) + " |")
        print("|---|---|---|" + "---|" * len(names))
        for r in results:
            print(f"| {r['site']} | {r['split']} | {r['mounds']} | " + " | ".join(str(r[n]["25"][0]) for n in names) + " |")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
