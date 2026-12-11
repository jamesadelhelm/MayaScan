#!/usr/bin/env python3
"""
Burial mound benchmark in Norway: Riksantikvaren's register on Kartverket's national 1 m DTM.

A fifth independent check of the mound detector, with an official answer key and open data, and the
only one that can say how recall falls with a mound's height:

- Answer key: every burial mound (gravhaug, art 1702) and burial cairn (gravrøys, art 1703) in
  Riksantikvaren's register of individual monuments (Kulturminner - enkeltminner, Askeladden; open
  data under the Norwegian Licence for Open Government Data, NLOD), about 51,000 in all. Each is
  recorded as its own outline polygon, and most descriptions give its diameter and height ("Rundhaug.
  D 8m, h 0,5m"). Mounds marked not visible in the terrain (synlig = false) are left out of the key.
  A mound is scored at its polygon's centroid, found if a candidate lies within the polygon's
  equivalent radius plus 10 m, as in the Dutch, Scottish and Welsh benchmarks.
- Sites: mounds within 800 m of each other form a group (on a grid, so all 51,000 can be grouped);
  one group in SAMPLE_EVERY (30) is kept, chosen by a hash of its first mound's id, and its box is padded
  by 200 m; groups whose box would exceed 9 km² (chained along a coast or valley) are left out. Every visible registered mound inside a kept box is in its key, so mounds of neighbouring
  groups do not count against the detector. Kept sites alternate between tuning and test.
- Terrain: Kartverket's national 1 m DTM (CC BY 4.0), downloaded by MayaScan's own ``--bbox`` code.
- Scoring, budgets and chance are the US benchmark's. Recall is also given by the height the register
  records (under 0.5 m, 0.5-1 m, 1-2 m, 2 m and over, not recorded). As a lower bound on precision,
  the run counts top candidates within 10 m of any registered burial mound or cairn (visible or not),
  against the share of the ground those cover.

Mounds that are not registered are not in the key and count against the detector.

Run (needs network access; the register is cached in ~/.cache/mayascan/norway):
    python benchmarks/no_gravhauger.py --split tune

Answer key: Riksantikvaren, Kulturminner - Lokaliteter, Enkeltminner og Sikringssoner (Geonorge WFS),
NLOD. Terrain: © Kartverket, Nasjonal høydemodell DTM 1 m, CC BY 4.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl_barrows as nl  # noqa: E402
import us_mounds as um  # noqa: E402

from mayascan import dtm_sources  # noqa: E402
from mayascan.threedep import default_cache_dir  # noqa: E402

RA_WFS = "https://wfs.geonorge.no/skwms1/wfs.kulturminner"
APP = "http://skjema.geonorge.no/SOSI/produktspesifikasjon/LokaliteterEnkeltminnerOgSikringssoner/20210217"
GML = "http://www.opengis.net/gml/3.2"
MOUND_ARTS = {"1702": "gravhaug", "1703": "gravrøys"}
PAGE = 2000
LINK_M = 800.0
PAD_M = 200.0
SAMPLE_EVERY = 30
MAX_BOX_KM2 = 9.0  # groups chained along a coast or valley over a larger box are left out
HEIGHT_BINS = ((0.0, 0.5, "under 0.5 m"), (0.5, 1.0, "0.5-1 m"), (1.0, 2.0, "1-2 m"), (2.0, 99.0, "2 m and over"))

_NUM = r"(\d+(?:[.,]\d+)?)"
_HEIGHT = [
    re.compile(r"\b(?:h|høyde|høgde|høyden|høgda)\b\.?\s*:?\s*(?:over\s+terreng(?:et)?\s*)?(?:er\s*)?"
               r"(?:ca\.?\s*|inntil\s*|opptil\s*)?" + _NUM
               + r"(?:\s*-\s*" + _NUM + r")?\s*(cm|m\b|meter)?", re.I),
    re.compile(_NUM + r"(?:\s*-\s*" + _NUM + r")?\s*(cm|m|meter)\s+(?:høy|høg)\b", re.I),
]


def recorded_height(text: str) -> float | None:
    """The first height a register description gives, in metres ("h 0,5m", "høyde 0,3 - 0,4 m", "1,3 meter høy")."""
    for pattern in _HEIGHT:
        m = pattern.search(text or "")
        if not m:
            continue
        lo = float(m.group(1).replace(",", "."))
        hi = float(m.group(2).replace(",", ".")) if m.group(2) else lo
        value = (lo + hi) / 2
        if (m.group(3) or "").lower() == "cm":
            value /= 100
        if 0 < value <= 15:
            return round(value, 2)
    return None


def _filter() -> str:
    alts = "".join(f"<fes:PropertyIsEqualTo><fes:ValueReference>app:enkeltminneart</fes:ValueReference>"
                   f"<fes:Literal>{art}</fes:Literal></fes:PropertyIsEqualTo>" for art in MOUND_ARTS)
    return f'<fes:Filter xmlns:fes="http://www.opengis.net/fes/2.0" xmlns:app="{APP}"><fes:Or>{alts}</fes:Or></fes:Filter>'


def parse_page(data: bytes) -> list[dict]:
    """Mounds in one WFS page: id, locality, art, visibility, recorded height, centroid and area (UTM 33N)."""
    from shapely.geometry import Polygon

    rows = []
    for f in ET.fromstring(data).iter(f"{{{APP}}}Enkeltminne"):
        def text(tag: str, f=f) -> str:
            e = f.find(f"{{{APP}}}{tag}")
            return (e.text or "").strip() if e is not None else ""
        ring = f.find(f".//{{{APP}}}område//{{{GML}}}exterior//{{{GML}}}posList")
        if ring is None or not ring.text:
            continue  # recorded as a point only: no outline to score against
        v = [float(t) for t in ring.text.split()]
        poly = Polygon(list(zip(v[0::2], v[1::2])))
        if not poly.is_valid or poly.area <= 0:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        c = poly.centroid
        rows.append({"id": text("kulturminneId"), "lok": text("lokalitetId"), "art": MOUND_ARTS.get(text("enkeltminneart"), ""),
                     "visible": text("synlig") == "true", "height_m": recorded_height(text("informasjon")),
                     "x": round(c.x, 2), "y": round(c.y, 2), "area_m2": round(poly.area, 1)})
    return rows


def register_mounds(cache: Path) -> list[dict]:
    """Every registered burial mound and cairn with an outline (cached)."""
    path = cache / "gravhauger.json"
    if not path.exists():
        rows: list[dict] = []
        start = 0
        while True:
            query = urllib.parse.urlencode({
                "service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": "app:Enkeltminne",
                "count": PAGE, "startIndex": start, "srsName": "urn:ogc:def:crs:EPSG::25833",
                "sortBy": "app:kulturminneId", "FILTER": _filter()})
            data = dtm_sources._get(f"{RA_WFS}?{query}")
            page = parse_page(data)
            n = data.count(b"<app:Enkeltminne ")
            rows += page
            print(f"register: {start + n} read", file=sys.stderr, flush=True)
            if n < PAGE:
                break
            start += PAGE
        seen: set = set()
        rows = [r for r in rows if not (r["id"] in seen or seen.add(r["id"]))]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def _groups(mounds: list[dict]) -> list[list[dict]]:
    """Mounds within LINK_M of each other, linked through a grid so every pair need not be compared."""
    parent = list(range(len(mounds)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cells: dict[tuple, list[int]] = {}
    for i, m in enumerate(mounds):
        cells.setdefault((int(m["x"] // LINK_M), int(m["y"] // LINK_M)), []).append(i)
    for (cx, cy), members in cells.items():
        near = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in cells.get((cx + dx, cy + dy), [])]
        for i in members:
            for j in near:
                if j > i and math.hypot(mounds[i]["x"] - mounds[j]["x"], mounds[i]["y"] - mounds[j]["y"]) < LINK_M:
                    parent[root(i)] = root(j)
    groups: dict[int, list[dict]] = {}
    for i, m in enumerate(mounds):
        groups.setdefault(root(i), []).append(m)
    return [sorted(g, key=lambda m: m["id"]) for g in groups.values()]


def kept(group: list[dict]) -> bool:
    """One group in SAMPLE_EVERY, by a hash of its first mound's id (stable as the register grows elsewhere)."""
    return int(hashlib.sha256(group[0]["id"].encode()).hexdigest(), 16) % SAMPLE_EVERY == 0


def sample_sites(mounds: list[dict]) -> list[dict]:
    """The kept groups as sites: a box padded by PAD_M holding every visible registered mound inside it."""
    visible = [m for m in mounds if m["visible"]]
    groups = sorted((g for g in _groups(mounds) if kept(g)), key=lambda g: g[0]["id"])
    sites = []
    for n, g in enumerate(groups):
        xs, ys = [m["x"] for m in g], [m["y"] for m in g]
        box = (math.floor(min(xs) - PAD_M), math.floor(min(ys) - PAD_M), math.ceil(max(xs) + PAD_M), math.ceil(max(ys) + PAD_M))
        if (box[2] - box[0]) * (box[3] - box[1]) > MAX_BOX_KM2 * 1e6:
            continue
        inside = [m for m in visible if box[0] <= m["x"] <= box[2] and box[1] <= m["y"] <= box[3]]
        if not inside:
            continue
        key = [{**m, "num": m["id"]} for m in inside]
        sites.append({"id": "ra-" + g[0]["id"], "split": ("tune", "test")[n % 2], "box": box, "barrows": key})
    return sites


def mound_discs(mounds: list[dict]) -> list:
    """Every registered burial mound and cairn, visible or not, as a disc of its outline's area."""
    from shapely.geometry import Point

    return [Point(m["x"], m["y"]).buffer(max(1.0, math.sqrt(m["area_m2"] / math.pi))) for m in mounds]


def site_dtm(site: dict, cache_dir: Path) -> Path:
    """The site's Kartverket DTM on MayaScan's 1 m grid, through the --bbox download code."""
    rect = tuple(float(v) for v in site["box"])
    files = dtm_sources._fetch_pieces(rect, dtm_sources.NORWAY_PIECE_M, cache_dir / "norway" / "dtm1", "nhm_dtm1",
                                      lambda *b: dtm_sources.norway_piece(*b))
    if not files:
        raise RuntimeError("no DTM")
    fetched = dtm_sources.Fetched(files, dtm_sources.NORWAY_EPSG, rect, {"source": "norway", "bbox": site["id"]})
    return dtm_sources.mosaic(fetched, 1.0, cache_dir)


def height_bin(h: float | None) -> str:
    if h is None:
        return "not recorded"
    return next(label for lo, hi, label in HEIGHT_BINS if lo <= h < hi)


def height_table(results: list[dict], name: str) -> str:
    """Recall at 25 candidates per km² and at the default output, by the height the register records."""
    labels = [b[2] for b in HEIGHT_BINS] + ["not recorded"]
    lines = ["| Recorded height | Mounds | Top 25 / km² | Default output |", "|---|---|---|---|"]
    for label in labels:
        rows = [m for r in results for m in r[name]["by_mound"] if m["bin"] == label]
        if rows:
            n = len(rows)
            f25 = sum(m["found_25"] for m in rows)
            fd = sum(m["found_default"] for m in rows)
            lines.append(f"| {label} | {n} | {f25}/{n} = {100 * f25 / n:.0f}% | {fd}/{n} = {100 * fd / n:.0f}% |")
    return "\n".join(lines)


def run_site(site: dict, names: list[str], cache: Path, discs: list) -> dict:
    """The Dutch benchmark's scoring, plus which mounds were found, for the height table."""
    import tempfile

    import numpy as np
    from pyproj import CRS, Transformer

    from mayascan import pipeline
    from mayascan.params import Params

    params = Params(terrain_views=False, html_report=False)
    heights = {m["id"]: m["height_m"] for m in site["barrows"]}
    with tempfile.TemporaryDirectory() as tmp:
        terrain = pipeline._build_terrain(site_dtm(site, cache), Path(tmp), params)
        crs = CRS.from_user_input(terrain.profile["crs"])
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        truth = nl.truth_in_pixels(site["barrows"], terrain)
        valid = np.isfinite(terrain.dtm)
        area_km2 = valid.sum() * terrain.res_m ** 2 / 1e6
        result = {"site": site["id"], "split": site["split"], "mounds": len(truth), "area_km2": round(area_km2, 3)}
        mask = nl.monument_mask(discs, terrain) & valid
        result["monument_share"] = float(mask.sum() / max(1, valid.sum()))
        for name in names:
            ranked, default = um.detectors(params)[name](terrain, Path(tmp), crs, to_ll)
            ranked = sorted(ranked, key=lambda c: c.score, reverse=True)
            row: dict = {}
            for b in um.BUDGETS:
                top = ranked[: max(1, round(b * area_km2))]
                row[str(b)] = um.score([(c.px_y, c.px_x) for c in top], truth, valid)
                row[f"fp_{b}"] = um.score_footprints(top, truth, valid, um.OUTLINE_PAD_M / terrain.res_m)
                row[f"monument_{b}"] = (um.on_infrastructure([(c.px_y, c.px_x) for c in top], mask), len(top))
            row["default"] = um.score([(c.px_y, c.px_x) for c in default], truth, valid)
            row["default_count"] = len(default)
            top25 = np.array([(c.px_y, c.px_x) for c in ranked[: max(1, round(25 * area_km2))]], float).reshape(-1, 2)
            dflt = np.array([(c.px_y, c.px_x) for c in default], float).reshape(-1, 2)

            def hit(pts, t):
                return bool(len(pts)) and bool((np.hypot(pts[:, 0] - t["row"], pts[:, 1] - t["col"]) <= t["r_px"]).any())

            row["by_mound"] = [{"id": t["name"], "bin": height_bin(heights.get(t["name"])),
                                "found_25": hit(top25, t), "found_default": hit(dflt, t)} for t in truth]
            result[name] = row
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("tune", "test", "all"), default="all")
    ap.add_argument("--detectors", default="prominence,lrm")
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    ap.add_argument("--per-site", action="store_true")
    ap.add_argument("--json", type=Path, help="Write per-site results here")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.WARNING)

    mounds = register_mounds(args.cache_dir / "norway")
    sites = [s for s in sample_sites(mounds) if args.split in ("all", s["split"])]
    discs = mound_discs(mounds)
    names = [d.strip() for d in args.detectors.split(",") if d.strip()]
    results = []
    for s in sites:
        try:
            r = run_site(s, names, args.cache_dir, discs)
        except Exception as exc:  # one bad download should not stop the run
            print(f"{s['id']}: skipped ({exc})", file=sys.stderr, flush=True)
            continue
        if not r["mounds"]:
            print(f"{s['id']}: no mound on data in the box", file=sys.stderr, flush=True)
            continue
        results.append(r)
        found = ", ".join(f"{n} {r[n]['25'][0]}/{r['mounds']}" for n in names)
        print(f"{s['id']:<14} {s['split']:<5} at 25/km²: {found}", file=sys.stderr, flush=True)

    print()
    for split, label in (("tune", "tuning sites"), ("test", "held-out test sites")):
        subset = [r for r in results if r["split"] == split]
        if subset:
            print(um.table(subset, names, f"Norwegian burial mounds, {label}"))
            print()
            print(nl.monument_table(subset, names, "registered burial mound or cairn, visible or not"))
            print()
            for n in names:
                print(f"By recorded height ({n}, {label}):")
                print()
                print(height_table(subset, n))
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
