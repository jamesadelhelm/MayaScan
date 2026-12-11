#!/usr/bin/env python3
"""
Cairn and barrow benchmark in Scotland: scheduled monuments on the Scottish public-sector LiDAR.

A third, independent check of the mound detector, on upland and moorland ground unlike the US
and Dutch sites:

- Answer key: scheduled monuments (Historic Environment Scotland) whose title names one cairn or
  barrow as the whole monument ("Glack, cairn 245m WNW of", "Hillhead, long cairn 320m SW of ...",
  "Skelpick Lodge, chambered cairn 400m ENE of"). Ring cairns and square barrows (rings and
  ditches, often seen only as cropmarks), cemeteries, plural cairns and titles naming other
  features ("fort & cairn", "cairn, field system and trackway") are left out. A monument is
  scored at its polygon's centroid, found if a candidate lies within the polygon's equivalent
  radius plus 10 m, as in the Dutch benchmark.
- Sites: the monuments grouped as in the US and Dutch benchmarks (within 800 m of each other),
  each box padded by 200 m, alternately assigned to tuning and test.
- Terrain: the Scottish Remote Sensing Portal's DTMs (0.25-1 m cloud-optimised GeoTIFFs in a
  public AWS bucket), newest survey first, read only around each site and averaged to MayaScan's
  1 m grid by its raster input.
- Scoring, budgets and chance are the US benchmark's. As a lower bound on precision, the run also
  counts top candidates within 10 m of any scheduled monument whose title names a cairn, barrow,
  tumulus, mound or motte (each taken as a disc of its polygon's area), against the share of the
  ground such discs cover.

Cairns that are not scheduled are not in the key and count against the detector. Many scheduled
cairns are robbed, spread or overgrown, and many stand on slopes and in rough moorland.

Run (needs network access; data are cached in ~/.cache/mayascan/scot):
    python benchmarks/scot_cairns.py --split tune

Answer key: contains Historic Environment Scotland and Ordnance Survey data, © Historic Environment
Scotland and Crown copyright and database right, Open Government Licence v3.0. Terrain: Scottish
Government LiDAR (Scottish Remote Sensing Portal), Open Government Licence v3.0.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import math
import re
import struct
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl_barrows as nl  # noqa: E402
import us_mounds as um  # noqa: E402

from mayascan.dtm_input import scan_rasters, write_dtm  # noqa: E402
from mayascan.threedep import default_cache_dir  # noqa: E402

UA = {"User-Agent": "mayascan-benchmark"}
SAM_URL = "https://inspire.hes.scot/AtomService/DATA/sam_scotland.zip"
BUCKET = "https://srsp-open-data.s3.eu-west-2.amazonaws.com/"
# Survey folders, most preferred first: the newest national programme, then the regional phases
# from newest to oldest, then local surveys.
SOURCES = (
    "lidar/national-lidar-programme/", "lidar/phase-6/", "lidar/phase-5/", "lidar/phase-4/", "lidar/phase-3/",
    "lidar/orkney-islands-council-23/", "lidar/phase-2/", "lidar/phase-1/", "lidar/hes/",
)
_TYPE = r"(?:(?:round|long|chambered|burial|kerbed|kerb|platform|bowl|heel-shaped|horned|clava|short)[\s-]+)*(?:cairn|barrow|tumulus)"
ONE_MOUND = re.compile(rf"^\s*{_TYPE}\b(?!s)", re.I)
NOT_ONE = re.compile(r"\band\b|&|cropmark|ring-ditch|enclosure|cemetery", re.I)
ANY_MOUND = re.compile(r"cairn|barrow|tumul|mound|motte", re.I)
GRID_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"


def _get(url: str, timeout: float = 300.0) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as resp:
                return resp.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(15 * (attempt + 1))
    raise AssertionError


def read_dbf(data: bytes) -> list[dict]:
    """Records of a dBASE III table (a shapefile's attributes), as strings."""
    n, header_len, record_len = struct.unpack("<xxxxIHH", data[:12])
    fields, pos = [], 32
    while data[pos] != 0x0D:
        name = data[pos:pos + 11].split(b"\0", 1)[0].decode("ascii")
        fields.append((name, data[pos + 16]))
        pos += 32
    rows = []
    for i in range(n):
        rec = data[header_len + i * record_len: header_len + (i + 1) * record_len]
        if rec[:1] == b"*":  # deleted
            continue
        row, off = {}, 1
        for name, size in fields:
            row[name] = rec[off:off + size].decode("utf-8", "replace").strip()
            off += size
        rows.append(row)
    return rows


def scheduled_monuments(cache: Path) -> list[dict]:
    """Every scheduled monument: reference, title, centroid (British National Grid) and area."""
    out = cache / "scheduled_monuments.json"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(_get(SAM_URL))) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".dbf"))
            rows = read_dbf(z.read(name))
        keep = [{"ref": r["DES_REF"], "title": r["DES_TITLE"], "x": float(r["X"]), "y": float(r["Y"]),
                 "area_m2": float(r["Shape_Area"])} for r in rows]
        out.write_text(json.dumps(keep), encoding="utf-8")
    return json.loads(out.read_text(encoding="utf-8"))


def monument_type(title: str) -> str:
    """The part of a title after the place name: "Glack, cairn 245m WNW of" -> "cairn 245m WNW of"."""
    return title.split(",", 1)[1] if "," in title else ""


def is_one_mound(title: str) -> bool:
    kind = monument_type(title)
    return bool(ONE_MOUND.match(kind)) and not NOT_ONE.search(kind)


def single_mounds(cache: Path) -> list[dict]:
    mounds = [{"num": m["ref"].removeprefix("SM"), "description": m["title"], "x": m["x"], "y": m["y"],
               "area_m2": m["area_m2"]} for m in scheduled_monuments(cache) if is_one_mound(m["title"])]
    return sorted(mounds, key=lambda b: int(b["num"]))


def mound_monuments(cache: Path) -> list:
    """Discs of the area of every scheduled monument whose title names a cairn, barrow, tumulus, mound or motte."""
    from shapely.geometry import Point

    return [Point(m["x"], m["y"]).buffer(math.sqrt(m["area_m2"] / math.pi), 16)
            for m in scheduled_monuments(cache) if ANY_MOUND.search(m["title"])]


def grid_box(name: str) -> tuple[int, int, int, int] | None:
    """Extent of an Ordnance Survey grid tile name: HY20 (10 km), NS17SE (5 km), NG2004 (1 km)."""
    m = re.match(r"([A-Z]{2})(\d{2}|\d{4})(NE|NW|SE|SW)?_", name.upper())
    if not m or m.group(1)[0] not in GRID_LETTERS or m.group(1)[1] not in GRID_LETTERS:
        return None
    sq, digits, quarter = m.groups()
    i1, i2 = GRID_LETTERS.index(sq[0]), GRID_LETTERS.index(sq[1])
    e = (((i1 - 2) % 5) * 5 + i2 % 5) * 100000
    n = (19 - (i1 // 5) * 5 - i2 // 5) * 100000
    half = len(digits) // 2
    unit = 10 ** (5 - half)
    e, n, size = e + int(digits[:half]) * unit, n + int(digits[half:]) * unit, unit
    if quarter:
        size //= 2
        e += size if quarter[1] == "E" else 0
        n += size if quarter[0] == "N" else 0
    return e, n, e + size, n + size


def _list(prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}
        text = _get(BUCKET + "?" + urllib.parse.urlencode(q)).decode()
        keys += re.findall(r"<Key>([^<]*)</Key>", text)
        m = re.search(r"<NextContinuationToken>([^<]*)<", text)
        if not m:
            return keys
        token = m.group(1)


def dtm_tiles(cache: Path) -> list[dict]:
    """Every DTM tile in the bucket with its extent, most preferred survey first."""
    out = cache / "dtm_tiles.json"
    if not out.exists():
        tiles = []
        for rank, source in enumerate(SOURCES):
            for key in _list(source):
                name = key.rsplit("/", 1)[1]
                if "/dtm/" in key.lower() and name.lower().endswith(".tif") and (box := grid_box(name)):
                    tiles.append({"key": key, "box": box, "rank": rank})
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(tiles), encoding="utf-8")
    return json.loads(out.read_text(encoding="utf-8"))


def _covered(box: tuple, tiles: list[dict]) -> bool:
    from shapely.geometry import box as rect
    from shapely.ops import unary_union

    return bool(tiles) and unary_union([rect(*t["box"]) for t in tiles]).contains(rect(*box))


def site_dtm(site: dict, cache: Path, tiles: list[dict]) -> Path:
    """The site's box from the most preferred surveys that cover it, averaged to MayaScan's 1 m grid."""
    import rasterio
    from rasterio.errors import WindowError
    from rasterio.windows import Window, from_bounds

    out = cache / "dtm" / f"{site['id']}.tif"
    if out.exists():
        return out
    x0, y0, x1, y1 = site["box"]
    reaching = sorted((t for t in tiles if t["box"][0] < x1 and t["box"][2] > x0 and t["box"][1] < y1 and t["box"][3] > y0),
                      key=lambda t: (t["rank"], t["key"]))
    used: list[dict] = []
    for t in reaching:  # the most preferred tiles, until they cover the box
        if _covered(site["box"], used):
            break
        used.append(t)
    if not used:
        raise RuntimeError("no LiDAR tile reaches this site")
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_USERAGENT=UA["User-Agent"], GDAL_HTTP_MAX_RETRY="4",
               GDAL_HTTP_RETRY_DELAY="10", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")
    with tempfile.TemporaryDirectory() as tmp, rasterio.Env(**env):
        parts = []
        for i, t in enumerate(used):
            with rasterio.open("/vsicurl/" + BUCKET + t["key"]) as src:
                win = from_bounds(max(x0, t["box"][0]), max(y0, t["box"][1]), min(x1, t["box"][2]), min(y1, t["box"][3]),
                                  src.transform).round_offsets().round_lengths()
                try:  # a tile may hold less than its grid square
                    win = win.intersection(Window(0, 0, src.width, src.height))
                except WindowError:
                    continue
                if win.width < 1 or win.height < 1:
                    continue
                arr = src.read(1, window=win)
                profile = src.profile | {"width": arr.shape[1], "height": arr.shape[0], "transform": src.window_transform(win),
                                         "driver": "GTiff", "compress": "deflate"}
            piece = Path(tmp) / f"part_{i:02d}.tif"  # file names give the overlap order: first wins
            with rasterio.open(piece, "w", **profile) as dst:
                dst.write(arr, 1)
            parts.append(piece)
        if not parts:
            raise RuntimeError("no LiDAR data in this site's box")
        scan = scan_rasters(parts, 1.0)
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part.tif")
        write_dtm(scan.files, part, scan.crs, scan.res_m, (float(x0), float(y0), float(x1), float(y1)))
        part.rename(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("tune", "test", "all"), default="all")
    ap.add_argument("--detectors", default="prominence,lrm")
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir() / "scot")
    ap.add_argument("--per-site", action="store_true")
    ap.add_argument("--json", type=Path, help="Write per-site results here")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.WARNING)

    tiles = dtm_tiles(args.cache_dir)
    mounds = [m for m in single_mounds(args.cache_dir)
              if any(t["box"][0] <= m["x"] < t["box"][2] and t["box"][1] <= m["y"] < t["box"][3] for t in tiles)]
    sites = [s for s in nl.group_sites(mounds, prefix="sm-") if args.split in ("all", s["split"])]
    monuments = mound_monuments(args.cache_dir)
    names = [d.strip() for d in args.detectors.split(",") if d.strip()]
    results = []
    for s in sites:
        try:
            dtm = site_dtm(s, args.cache_dir, tiles)
            r = nl.run_site(s, names, args.cache_dir, monuments, dtm=dtm)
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
            print(um.table(subset, names, f"Scottish cairns and barrows, {label}"))
            print()
            print(nl.monument_table(subset, names, "scheduled monument naming a cairn, barrow, tumulus, mound or motte"))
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
