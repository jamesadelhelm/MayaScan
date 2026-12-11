#!/usr/bin/env python3
"""
Rebuild the US mound answer key from OpenStreetMap.

This documents how benchmarks/us_mounds_truth.geojson was made. OpenStreetMap
changes, so a rebuild will not match the committed file exactly; the committed
file is the benchmark of record, and its site names and tune/test split were
assigned by hand after this script grouped the mounds.

Steps:
1. Query Overpass for features tagged as burial mounds (site_type/tumulus and
   similar tags) or archaeological sites named "... Mound" in the United States.
2. Drop features that describe whole sites rather than one mound: relations,
   settlement and workshop sites, names containing group/site/park/mounds and
   similar words, earthworks not named as mounds, and outlines over 15,000 m²
   unless named as a single mound.
3. Drop point markers that fall inside a mapped outline (duplicates).
4. Group mounds within 800 m of each other into sites; keep sites with at least
   three mounds and a USGS 3DEP dataset; pad each site's box by 200 m.

The "fresh" sites were added on 2026-12-10 with --add-to: every site (of any
number of mounds) with no mound already in the benchmark, named automatically
and never looked at before they were scored. They are held out like the test
sites.

Run:
    python benchmarks/build_us_mounds_truth.py --out /tmp/us_mounds_rebuilt.geojson
    python benchmarks/build_us_mounds_truth.py --add-to benchmarks/us_mounds_truth.geojson \
        --min-mounds 1 --split fresh --out /tmp/us_mounds_with_fresh.geojson

Data © OpenStreetMap contributors, ODbL 1.0.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

from pyproj import Geod
from shapely.geometry import Point, Polygon

from mayascan.threedep import BBox, default_cache_dir, find_datasets, load_index

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
QUERY = """
[out:json][timeout:180];
area["ISO3166-1"="US"][admin_level=2]->.us;
(
  nwr["site_type"="tumulus"](area.us);
  nwr["archaeological_site"="tumulus"](area.us);
  nwr["historic"="tumulus"](area.us);
  nwr["tomb"="tumulus"](area.us);
  nwr["man_made"="mound"](area.us);
  nwr["historic"="archaeological_site"]["name"~"[Mm]ound"](area.us);
);
out geom tags;
"""
NOT_ONE_MOUND = re.compile(
    r"(group|site|park|reserve|preserve|mounds|\barea\b|\bfarm\b|district|cemetery|village|town|earthworks|works\b"
    r"|enclosure|wall|circle\b|square|octagon|fort\b)",
    re.I,
)
GEOD = Geod(ellps="WGS84")


def fetch_osm(url: str = OVERPASS_URL) -> list[dict]:
    data = urllib.parse.urlencode({"data": QUERY}).encode()
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "mayascan-benchmark"})
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.load(resp)["elements"]


def individual_mounds(elements: list[dict]) -> list[dict]:
    mounds = []
    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name", "")
        kind = tags.get("site_type") or tags.get("archaeological_site")
        if el["type"] == "relation" or kind in ("settlement", "workshop") or NOT_ONE_MOUND.search(name):
            continue
        if kind == "earthwork" and "mound" not in name.lower():
            continue
        if el["type"] == "way":
            ring = [(p["lon"], p["lat"]) for p in el["geometry"]]
            if len(ring) < 4 or ring[0] != ring[-1]:
                continue
            poly = Polygon(ring)
            area = abs(GEOD.geometry_area_perimeter(poly)[0])
            if area > 15000 and not re.search(r"mound\b", name, re.I):
                continue
            c = poly.representative_point()
            mounds.append({"id": f"way/{el['id']}", "name": name, "lat": c.y, "lon": c.x, "area_m2": round(area, 1), "ring": ring})
        else:
            mounds.append({"id": f"node/{el['id']}", "name": name, "lat": el["lat"], "lon": el["lon"], "area_m2": None, "ring": None})
    outlines = [Polygon(m["ring"]).buffer(0.0001) for m in mounds if m["ring"]]
    return [m for m in mounds if m["ring"] or not any(o.contains(Point(m["lon"], m["lat"])) for o in outlines)]


def group_sites(mounds: list[dict], link_m: float = 800.0, min_mounds: int = 3) -> list[list[dict]]:
    parent = list(range(len(mounds)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(mounds):
        for j in range(i + 1, len(mounds)):
            b = mounds[j]
            dy = (a["lat"] - b["lat"]) * 111320
            dx = (a["lon"] - b["lon"]) * 111320 * math.cos(math.radians(a["lat"]))
            if math.hypot(dx, dy) < link_m:
                parent[root(i)] = root(j)
    groups: dict[int, list[dict]] = {}
    for i, m in enumerate(mounds):
        groups.setdefault(root(i), []).append(m)
    return sorted((g for g in groups.values() if len(g) >= min_mounds), key=len, reverse=True)


def site_box(group: list[dict], pad_m: float = 200.0) -> BBox:
    lats = [m["lat"] for m in group]
    lons = [m["lon"] for m in group]
    pad_lat = pad_m / 111320
    pad_lon = pad_m / (111320 * math.cos(math.radians(sum(lats) / len(lats))))
    return BBox(min(lons) - pad_lon, min(lats) - pad_lat, max(lons) + pad_lon, max(lats) + pad_lat)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "unnamed"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--add-to", type=Path, help="Keep this answer key and add only sites with none of its mounds")
    ap.add_argument("--split", help="Split for every new site (default: alternate tune and test)")
    ap.add_argument("--min-mounds", type=int, default=3, help="Fewest mounds in a site (default 3)")
    ap.add_argument("--overpass", default=OVERPASS_URL, help="Overpass API endpoint")
    args = ap.parse_args()

    mounds = individual_mounds(fetch_osm(args.overpass))
    index = load_index(default_cache_dir())
    base = json.loads(args.add_to.read_text(encoding="utf-8")) if args.add_to else None
    known = {f["properties"]["osm_id"] for f in base["features"]} if base else set()
    sites, features = [], []
    for n, group in enumerate(group_sites(mounds, min_mounds=args.min_mounds)):
        if any(m["id"] in known for m in group):
            continue
        bbox = site_box(group)
        if not find_datasets(bbox, index):
            continue
        if args.split:
            named = sorted((m["name"] for m in group if m["name"]), key=len)
            sid = f"{args.split}-{len(sites) + 1:03d}-{slug(named[0] if named else '')}"
            split = args.split
        else:
            sid, split = f"site-{n:02d}", "tune" if n % 2 == 0 else "test"
        sites.append({"id": sid, "name": sid, "bbox": bbox.as_text(), "split": split})
        for m in group:
            geom = (
                {"type": "Polygon", "coordinates": [[list(p) for p in m["ring"]]]}
                if m["ring"] else {"type": "Point", "coordinates": [m["lon"], m["lat"]]}
            )
            props = {"site": sid, "osm_id": m["id"], "name": m["name"] or None, "area_m2": m["area_m2"],
                     "label_lon": m["lon"], "label_lat": m["lat"]}
            features.append({"type": "Feature", "geometry": geom, "properties": props})
    if base:
        base["description"] += f" Sites with split '{args.split}' were added on {date.today()}."
        base["sites"] += sites
        base["features"] += features
        args.out.write_text(json.dumps(base, indent=1), encoding="utf-8")
        print(f"added {len(features)} mounds at {len(sites)} sites -> {args.out}")
        return
    out = {
        "type": "FeatureCollection",
        "name": "us_mounds_truth",
        "attribution": "© OpenStreetMap contributors. Available under the Open Database License (ODbL) 1.0: "
                       "https://www.openstreetmap.org/copyright",
        "sites": sites,
        "features": features,
    }
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(features)} mounds at {len(sites)} sites -> {args.out}")


if __name__ == "__main__":
    main()
