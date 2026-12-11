#!/usr/bin/env python3
"""
Tumulus spot-check in France: protected tumuli on IGN's LiDAR HD terrain model.

A small, rough check that detection carries over to France's open LiDAR. It is not a benchmark of
the Dutch or Scottish kind, because its answer key is weaker:

- Answer key: buildings protected as historic monuments (Mérimée, Ministère de la Culture, Licence
  Ouverte 2.0) whose designation is a tumulus (or tertre, tombelle) and whose title names one, with
  dolmens and groups ("Sept tumuli", "Tumulus et menhir"...) left out. The register gives a point
  per monument, of unstated precision, and some protected tumuli are levelled or are chambered
  cairns of stone. A tumulus is found if a candidate lies within 25 m of the point (the US
  benchmark's rule for points).
- Sites: tumuli within 800 m of each other form a site, its box padded by 200 m, split alternately
  into tuning and test sites like the other benchmarks. Sites without LiDAR HD yet are skipped.
- Terrain: IGN's LiDAR HD 0.5 m DTM, downloaded by MayaScan's own ``--bbox`` code
  (mayascan/dtm_sources.py) and averaged to 1 m.
- Scoring, budgets and chance are the US benchmark's (benchmarks/us_mounds.py).

Run (needs network access; the register is cached in ~/.cache/mayascan/fr, terrain where --bbox
keeps it):
    python benchmarks/fr_tumuli.py --split tune

Answer key: Ministère de la Culture, base Mérimée (Licence Ouverte 2.0). Terrain: IGN LiDAR HD
(Licence Ouverte 2.0).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl_barrows as nl  # noqa: E402
import us_mounds as um  # noqa: E402

from mayascan import dtm_sources, pipeline  # noqa: E402
from mayascan.params import Params  # noqa: E402
from mayascan.threedep import default_cache_dir  # noqa: E402

MERIMEE = "https://ministere-culture.s3.sbg.io.cloud.ovh.net/POP/merimee.csv"
UA = {"User-Agent": "mayascan-benchmark"}
TUMULUS = re.compile(r"\b(tumulus|tertre|tombelle)\b", re.I)
NOT_ONE = re.compile(
    r"tumuli|tertres|tombelles|\bet\b|\bdeux\b|\btrois\b|quatre|cinq|\bsix\b|sept|huit|neuf|\bdix\b|douze|"
    r"\bdes\b|\bles\b|groupe|n[ée]cropole|ensemble|parcelles|\d", re.I)


def register_rows(cache: Path) -> list[dict]:
    path = cache / "merimee.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(MERIMEE, headers=UA), timeout=600) as resp:
            path.with_suffix(".part").write_bytes(resp.read())
        path.with_suffix(".part").rename(path)
    csv.field_size_limit(10**9)
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="|"))


def is_one_tumulus(designation: str, title: str) -> bool:
    """One tumulus: designated a tumulus (not a dolmen), and the title does not name several things."""
    designations = [d.strip().lower() for d in designation.split(";")]
    if "tumulus" not in designations or "dolmen" in designations:
        return False
    return bool(TUMULUS.search(title)) and not NOT_ONE.search(title)


def single_tumuli(cache: Path) -> list[dict]:
    """The register's single tumuli, in Lambert-93 metres."""
    to93 = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
    out = []
    for r in register_rows(cache):
        coords = r.get("coordonnees_au_format_WGS84", "")
        if not coords or not is_one_tumulus(r["Denomination_de_l_edifice"], r["Titre_editorial_de_la_notice"]):
            continue
        lat, lon = map(float, coords.split(","))
        x, y = to93.transform(lon, lat)
        # nl.group_sites orders by a numeric id: the register reference's digits (PA00078883 -> 78883)
        out.append({"num": re.sub(r"\D", "", r["Reference"]) or "0", "ref": r["Reference"],
                    "title": r["Titre_editorial_de_la_notice"], "x": x, "y": y, "area_m2": 0.0})
    return out


def site_dtm(site: dict, cache_dir: Path) -> Path:
    """The site's LiDAR HD DTM on MayaScan's 1 m grid, through the --bbox download code."""
    rect = tuple(float(v) for v in site["box"])
    files = dtm_sources._fetch_pieces(rect, dtm_sources.FRANCE_PIECE_M, cache_dir / "france" / "lidarhd_mnt",
                                      "lidarhd_mnt05", lambda *b: dtm_sources.france_piece(*b))
    if not files:
        raise RuntimeError("no LiDAR HD data yet")
    fetched = dtm_sources.Fetched(files, dtm_sources.FRANCE_EPSG, rect, {"source": "france", "bbox": site["id"]})
    return dtm_sources.mosaic(fetched, 1.0, cache_dir)


def truth_in_pixels(tumuli: list[dict], terrain: pipeline.Terrain) -> list[dict]:
    points = [{**t, "area_m2": math.pi * (um.POINT_RADIUS_M - um.OUTLINE_PAD_M) ** 2} for t in tumuli]
    return nl.truth_in_pixels(points, terrain)  # radius = POINT_RADIUS_M


def run_site(site: dict, names: list[str], cache_dir: Path) -> dict:
    params = Params(terrain_views=False, html_report=False)
    with tempfile.TemporaryDirectory() as tmp:
        terrain = pipeline._build_terrain(site_dtm(site, cache_dir), Path(tmp), params)
        crs = CRS.from_user_input(terrain.profile["crs"])
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        truth = truth_in_pixels(site["barrows"], terrain)
        valid = np.isfinite(terrain.dtm)
        area_km2 = valid.sum() * terrain.res_m ** 2 / 1e6
        result = {"site": site["id"], "split": site["split"], "mounds": len(truth), "area_km2": round(area_km2, 3),
                  "refs": [t["ref"] for t in site["barrows"]]}
        for name in names:
            ranked, default = um.detectors(params)[name](terrain, Path(tmp), crs, to_ll)
            ranked = sorted(ranked, key=lambda c: c.score, reverse=True)
            row = {}
            for b in um.BUDGETS:
                top = ranked[: max(1, round(b * area_km2))]
                row[str(b)] = um.score([(c.px_y, c.px_x) for c in top], truth, valid)
                row[f"fp_{b}"] = um.score_footprints(top, truth, valid, um.OUTLINE_PAD_M / terrain.res_m)
            row["default"] = um.score([(c.px_y, c.px_x) for c in default], truth, valid)
            row["default_count"] = len(default)
            result[name] = row
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("tune", "test", "all"), default="all")
    ap.add_argument("--detectors", default="prominence")
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    ap.add_argument("--per-site", action="store_true")
    ap.add_argument("--json", type=Path, help="Write per-site results here")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.WARNING)

    sites = [s for s in nl.group_sites(single_tumuli(args.cache_dir / "fr"), prefix="pa-")
             if args.split in ("all", s["split"])]
    names = [d.strip() for d in args.detectors.split(",") if d.strip()]
    results = []
    for s in sites:
        try:
            r = run_site(s, names, args.cache_dir)
        except Exception as exc:  # no LiDAR HD there yet, or a failed download
            print(f"{s['id']}: skipped ({exc})", file=sys.stderr, flush=True)
            continue
        if not r["mounds"]:
            print(f"{s['id']}: no tumulus on data in the box", file=sys.stderr, flush=True)
            continue
        results.append(r)
        found = ", ".join(f"{n} {r[n]['25'][0]}/{r['mounds']}" for n in names)
        print(f"{s['id']:<12} {s['split']:<5} at 25/km²: {found}", file=sys.stderr, flush=True)

    print()
    for split, label in (("tune", "tuning sites"), ("test", "held-out test sites")):
        subset = [r for r in results if r["split"] == split]
        if subset:
            print(um.table(subset, names, f"French tumuli, {label}"))
            print()
    if args.per_site:
        print("| Site | Split | Tumuli | " + " | ".join(f"{n} @25/km²" for n in names) + " |")
        print("|---|---|---|" + "---|" * len(names))
        for r in results:
            print(f"| {r['site']} | {r['split']} | {r['mounds']} | " + " | ".join(str(r[n]["25"][0]) for n in names) + " |")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
