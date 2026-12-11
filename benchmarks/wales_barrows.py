#!/usr/bin/env python3
"""
Barrow and cairn benchmark in Wales: scheduled monuments on the Welsh Government's LiDAR.

A fourth independent check of the mound detector, with an official answer key and open data:

- Answer key: Cadw's scheduled monuments whose site type is a round mound (round barrow, round
  cairn, platform or kerb cairn, cairn, barrow, chambered round cairn or barrow) and whose name
  names one ("Parc Castell Round Barrow", "Round Barrow 100m E of Thornbush", "Esgair Draenllwyn
  Round Cairn I"). Ring cairns (rings of stones around a flat centre), long cairns, cemeteries and
  plural names ("Mynydd Castlebythe Round Barrows", "Two Cairns on Traeth Mawr") are left out. A
  monument is scored at its polygon's centroid, found if a candidate lies within the polygon's
  equivalent radius plus 10 m, as in the Dutch and Scottish benchmarks.
- Sites: grouped as in the other benchmarks (within 800 m of each other), each box padded by
  200 m, alternately assigned to tuning and test.
- Terrain: the Welsh Government's 2020-2023 LiDAR DTM (1 m), downloaded by MayaScan's own
  ``--bbox`` code (mayascan/dtm_sources.py).
- Scoring, budgets and chance are the US benchmark's. As a lower bound on precision, the run also
  counts top candidates within 10 m of any scheduled monument whose site type is a barrow, cairn,
  mound or motte of any kind (each taken as its polygon), against the share of the ground they cover.

Barrows and cairns that are not scheduled are not in the key and count against the detector.

Run (needs network access; the monuments are cached in ~/.cache/mayascan/wales, terrain where
--bbox keeps it):
    python benchmarks/wales_barrows.py --split tune

Answer key: Designated Historic Asset GIS Data, The Welsh Historic Environment Service (Cadw),
received December 2026, licensed under the Open Government Licence v3.0. Terrain: Welsh
Government LiDAR 2020-2023 (DataMapWales), Open Government Licence v3.0.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl_barrows as nl  # noqa: E402
import us_mounds as um  # noqa: E402

from mayascan import dtm_sources  # noqa: E402
from mayascan.threedep import default_cache_dir  # noqa: E402

CADW_WFS = "https://datamap.gov.wales/geoserver/ows"
CADW_LAYER = "inspire-wg:Cadw_SAM"
ROUND_MOUND = re.compile(r"^(round barrow|round cairn|platform cairn|kerb cairn|cairn|barrow|bowl barrow|"
                         r"round barrow cairn|chambered round cairn|chambered round barrow)$", re.I)
ANY_MOUND = re.compile(r"barrow|cairn|mound|tumul|motte", re.I)
NOT_ONE = re.compile(r"barrows|cairns|mounds|tumuli|\band\b|&|cemetery|group|\btwo\b|\bthree\b|\bfour\b|\bfive\b|"
                     r"\bsix\b|\bpair\b", re.I)


def scheduled_monuments(cache: Path) -> list[dict]:
    """Every Cadw scheduled monument: number, name, site type, polygon centroid and area (British National Grid)."""
    path = cache / "cadw_monuments.json"
    if not path.exists():
        from shapely.geometry import shape

        query = urllib.parse.urlencode({"service": "WFS", "version": "2.0.0", "request": "GetFeature",
                                        "typeNames": CADW_LAYER, "srsName": "EPSG:27700",
                                        "outputFormat": "application/json"})
        data = json.loads(dtm_sources._get(f"{CADW_WFS}?{query}"))
        rows = []
        for f in data["features"]:
            if not f.get("geometry"):
                continue
            g = shape(f["geometry"])
            p = f["properties"]
            c = g.centroid
            rows.append({"num": (p.get("SAMNumber") or "").strip(), "name": (p.get("Name") or "").strip(),
                         "type": (p.get("SiteType") or "").strip(), "x": c.x, "y": c.y, "area_m2": g.area,
                         "wkt": g.wkt})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def is_one_round_mound(site_type: str, name: str) -> bool:
    """A round barrow or cairn of some kind, and a name that does not name several."""
    return bool(ROUND_MOUND.match(site_type.strip())) and not NOT_ONE.search(name)


def ref_number(ref: str) -> int:
    """A unique number for a Cadw reference (county letters and a number, CN395 and PE395 both exist)."""
    m = re.match(r"([A-Z]{2})\s*(\d+)", ref.strip().upper())
    if not m:
        return 0
    letters, digits = m.groups()
    return int(digits) * 1000 + (ord(letters[0]) - 65) * 26 + (ord(letters[1]) - 65)


def single_mounds(cache: Path) -> list[dict]:
    return [{**m, "num": str(ref_number(m["num"])), "ref": m["num"]}
            for m in scheduled_monuments(cache) if is_one_round_mound(m["type"], m["name"])]


def group_sites(mounds: list[dict]) -> list[dict]:
    """Sites as in the other benchmarks, named after their first monument's Cadw reference."""
    sites = nl.group_sites(mounds, prefix="cadw-")
    for s in sites:
        s["id"] = "cadw-" + s["barrows"][0]["ref"].lower()
    return sites


def mound_monuments(cache: Path) -> list:
    """Polygons of every scheduled monument whose site type is a barrow, cairn, mound or motte of any kind."""
    from shapely import wkt

    return [wkt.loads(m["wkt"]) for m in scheduled_monuments(cache) if ANY_MOUND.search(m["type"])]


def site_dtm(site: dict, cache_dir: Path) -> Path:
    """The site's Welsh LiDAR DTM on MayaScan's 1 m grid, through the --bbox download code."""
    rect = tuple(float(v) for v in site["box"])
    files, _ = dtm_sources.wales_files(rect, cache_dir)
    if not files:
        raise RuntimeError("no LiDAR tile")
    fetched = dtm_sources.Fetched(files, dtm_sources.WALES_EPSG, rect, {"source": "wales", "bbox": site["id"]})
    return dtm_sources.mosaic(fetched, 1.0, cache_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("tune", "test", "all"), default="all")
    ap.add_argument("--detectors", default="prominence,lrm")
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    ap.add_argument("--per-site", action="store_true")
    ap.add_argument("--json", type=Path, help="Write per-site results here")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.WARNING)

    cache = args.cache_dir / "wales"
    sites = [s for s in group_sites(single_mounds(cache)) if args.split in ("all", s["split"])]
    monuments = mound_monuments(cache)
    names = [d.strip() for d in args.detectors.split(",") if d.strip()]
    results = []
    for s in sites:
        try:
            r = nl.run_site(s, names, cache, monuments, dtm=site_dtm(s, args.cache_dir))
        except Exception as exc:  # one bad download should not stop the run
            print(f"{s['id']}: skipped ({exc})", file=sys.stderr, flush=True)
            continue
        if not r["mounds"]:
            print(f"{s['id']}: no monument on data in the box", file=sys.stderr, flush=True)
            continue
        results.append(r)
        found = ", ".join(f"{n} {r[n]['25'][0]}/{r['mounds']}" for n in names)
        print(f"{s['id']:<12} {s['split']:<5} at 25/km²: {found}", file=sys.stderr, flush=True)

    print()
    for split, label in (("tune", "tuning sites"), ("test", "held-out test sites")):
        subset = [r for r in results if r["split"] == split]
        if subset:
            print(um.table(subset, names, f"Welsh barrows and cairns, {label}"))
            print()
            print(nl.monument_table(subset, names, "scheduled barrow, cairn, mound or motte of any kind"))
            print()
    if args.per_site:
        print("| Site | Split | Monuments | " + " | ".join(f"{n} @25/km²" for n in names) + " |")
        print("|---|---|---|" + "---|" * len(names))
        for r in results:
            print(f"| {r['site']} | {r['split']} | {r['mounds']} | " + " | ".join(str(r[n]["25"][0]) for n in names) + " |")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
