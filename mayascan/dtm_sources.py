"""Open national DTMs for a bounding box outside the United States.

``--bbox`` downloads USGS 3DEP point clouds in the United States. In the Netherlands, France, Scotland,
Wales and Norway the national LiDAR is published as bare-earth DTMs, so for a box there MayaScan
downloads those instead and runs on them as on any DTM raster:

- **ahn**: Actueel Hoogtebestand Nederland (AHN), the 0.5 m DTM from PDOK's coverage service, in 1 km
  pieces (CC0).
- **france**: IGN's LiDAR HD 0.5 m DTM (MNT) from the Géoplateforme's raw-data WMS, in 1 km pieces
  (Licence Ouverte 2.0). LiDAR HD covers most of mainland France and Corsica; the rest is being flown.
- **wales**: the Welsh Government's 2020-2023 LiDAR DTM (1 m, 1 km tiles listed in DataMapWales'
  tile catalogue, Open Government Licence v3.0).
- **scotland**: the Scottish Remote Sensing Portal's DTMs (0.25-1 m cloud-optimised GeoTIFFs in a
  public AWS bucket, Open Government Licence v3.0), newest survey first; only the part of each tile
  inside the box is read.
- **norway**: Kartverket's national height model, the 1 m DTM from its coverage service, in 1 km pieces
  (CC BY 4.0). Whether a box is in Norway is asked of Kartverket's municipality lookup.

Downloads are cached under ``<cache>/ahn``, ``<cache>/france``, ``<cache>/wales``, ``<cache>/scotland`` and
``<cache>/norway``.
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pyproj import Transformer

from mayascan.threedep import BBox

LOG = logging.getLogger("maya_scan")
USER_AGENT = {"User-Agent": "mayascan"}
SOURCES = ("3dep", "ahn", "france", "scotland", "wales", "norway")
DOWNLOAD_THREADS = 4  # pieces fetched at once: faster, and still light on the public services

AHN_WCS = "https://service.pdok.nl/rws/ahn/wcs/v1_0"
AHN_EPSG = 28992  # Amersfoort / RD New
AHN_PIECE_M = 1000  # the service refuses much larger requests
AHN_LICENCE = "AHN (Actueel Hoogtebestand Nederland) via PDOK, CC0 1.0"
_NL_LONLAT = (3.2, 50.7, 7.3, 53.7)

FRANCE_WMS = "https://data.geopf.fr/wms-r/wms"
FRANCE_LAYER = "IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
FRANCE_EPSG = 2154  # RGF93 / Lambert-93
FRANCE_PIECE_M = 1000
FRANCE_LICENCE = "IGN LiDAR HD (MNT), Licence Ouverte / Open Licence 2.0 (Etalab)"
_FRANCE_LONLAT = (-5.2, 41.3, 9.6, 51.1)

SCOTLAND_BUCKET = "https://srsp-open-data.s3.eu-west-2.amazonaws.com/"
SCOTLAND_EPSG = 27700  # British National Grid
SCOTLAND_LICENCE = ("Scottish Government LiDAR (Scottish Remote Sensing Portal), "
                    "contains public sector information licensed under the Open Government Licence v3.0")
# Survey folders, most preferred first: the newest national programme, then the regional phases
# from newest to oldest, then local surveys. Phase 2 point clouds have another licence; its DTMs do not.
SCOTLAND_SURVEYS = (
    "lidar/national-lidar-programme/", "lidar/phase-6/", "lidar/phase-5/", "lidar/phase-4/", "lidar/phase-3/",
    "lidar/orkney-islands-council-23/", "lidar/phase-2/", "lidar/phase-1/", "lidar/hes/",
)
_SCOTLAND_LONLAT = (-8.7, 54.6, -0.7, 60.9)

WALES_WFS = "https://datamap.gov.wales/geoserver/ows"
WALES_LAYER = "geonode:welsh_government_lidar_tile_catalogue_2020_2023"
WALES_EPSG = 27700
WALES_LICENCE = ("Welsh Government LiDAR 2020-2023 (DataMapWales), "
                 "contains public sector information licensed under the Open Government Licence v3.0")
_WALES_LONLAT = (-5.6, 51.3, -2.6, 53.5)
NORWAY_WCS = "https://wcs.geonorge.no/skwms1/wcs.hoyde-dtm-nhm-25833"
NORWAY_COVERAGE = "nhm_dtm_topo_25833"
NORWAY_EPSG = 25833  # ETRS89 / UTM zone 33N, the national height model's grid across all of Norway
NORWAY_PIECE_M = 1000
NORWAY_LICENCE = "Kartverket, Nasjonal høydemodell DTM 1 m (hoydedata.no), CC BY 4.0"
NORWAY_LOOKUP = "https://ws.geonorge.no/kommuneinfo/v1/punkt"
_NORWAY_LONLAT = (4.0, 57.9, 31.3, 71.3)  # also holds Sweden and Finland: in_norway() decides
_GRID_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
_GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_USERAGENT=USER_AGENT["User-Agent"],
                 GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="10", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")

Rect = Tuple[float, float, float, float]


@dataclass
class Fetched:
    """DTM files covering a box, most preferred first, with the box in their CRS."""

    files: List[Path]
    epsg: int
    rect: Rect
    metadata: Dict[str, Any] = field(default_factory=dict)


def _inside(bbox: BBox, lonlat: Rect) -> bool:
    lon, lat = bbox.center
    return lonlat[0] <= lon <= lonlat[2] and lonlat[1] <= lat <= lonlat[3]


def detect_source(bbox: BBox) -> str:
    """The source for a box: ahn in the Netherlands, scotland in Scotland, wales in Wales, france in France,
    norway in Norway, 3dep elsewhere."""
    if _inside(bbox, _NL_LONLAT):
        return "ahn"
    if _inside(bbox, _SCOTLAND_LONLAT):
        return "scotland"
    if _inside(bbox, _WALES_LONLAT):
        return "wales"
    if _inside(bbox, _FRANCE_LONLAT):
        return "france"
    if _inside(bbox, _NORWAY_LONLAT) and in_norway(*bbox.center):
        return "norway"
    return "3dep"


def in_norway(lon: float, lat: float) -> bool:
    """Whether a point lies in a Norwegian municipality (Kartverket's lookup service)."""
    import urllib.error

    query = urllib.parse.urlencode({"nord": f"{lat:.6f}", "ost": f"{lon:.6f}", "koordsys": 4258})
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{NORWAY_LOOKUP}?{query}", headers=USER_AGENT),
                                    timeout=30) as resp:
            return bool(json.loads(resp.read()).get("kommunenummer"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:  # no municipality there
            return False
        raise RuntimeError(f"Could not check whether the box is in Norway ({exc}); give --source.") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not check whether the box is in Norway ({exc}); give --source.") from exc


def projected_rect(bbox: BBox, epsg: int, snap_m: float = 1.0) -> Rect:
    """The box's envelope in a projected CRS, snapped outward to whole multiples of ``snap_m``."""
    to = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    n = 16
    lons = [bbox.min_lon + (bbox.max_lon - bbox.min_lon) * i / n for i in range(n + 1)]
    lats = [bbox.min_lat + (bbox.max_lat - bbox.min_lat) * i / n for i in range(n + 1)]
    ring = ([(x, bbox.min_lat) for x in lons] + [(x, bbox.max_lat) for x in lons]
            + [(bbox.min_lon, y) for y in lats] + [(bbox.max_lon, y) for y in lats])
    xs, ys = to.transform([p[0] for p in ring], [p[1] for p in ring])
    return (math.floor(min(xs) / snap_m) * snap_m, math.floor(min(ys) / snap_m) * snap_m,
            math.ceil(max(xs) / snap_m) * snap_m, math.ceil(max(ys) / snap_m) * snap_m)


def _get(url: str, data: Optional[bytes] = None, timeout: float = 300.0, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=USER_AGENT), timeout=timeout) as resp:
                return resp.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(15 * (attempt + 1))
    raise AssertionError("unreachable")


# --- AHN ---------------------------------------------------------------------------------------

def ahn_piece(x0: int, y0: int, x1: int, y1: int) -> bytes:
    """AHN's 0.5 m DTM for a box in RD New metres, as GeoTIFF bytes."""
    query = urllib.parse.urlencode({"service": "WCS", "version": "2.0.1", "request": "GetCoverage",
                                    "CoverageId": "dtm_05m", "format": "image/tiff"})
    data = _get(f"{AHN_WCS}?{query}&subset=x({x0},{x1})&subset=y({y0},{y1})")
    if data[:4] not in (b"II*\x00", b"MM\x00*"):
        raise RuntimeError(f"AHN service returned no GeoTIFF: {data[:200]!r}")
    return data


def _has_data(path: Path) -> bool:
    import numpy as np
    import rasterio

    with rasterio.open(path) as src:
        a = src.read(1, masked=True)
        return bool(np.isfinite(a.filled(np.nan)).any())


def _fetch_pieces(rect: Rect, piece_m: int, folder: Path, prefix: str,
                  download: Callable[[int, int, int, int], bytes]) -> List[Path]:
    """The cached square pieces (``piece_m`` on a side, on a ``piece_m`` grid) that hold data in ``rect``."""
    folder.mkdir(parents=True, exist_ok=True)
    x0, y0 = int(rect[0] // piece_m * piece_m), int(rect[1] // piece_m * piece_m)
    corners = [(px, py) for px in range(x0, int(math.ceil(rect[2])), piece_m)
               for py in range(y0, int(math.ceil(rect[3])), piece_m)]

    def one(corner: Tuple[int, int]) -> Optional[Path]:
        px, py = corner
        path = folder / f"{prefix}_{px}_{py}.tif"
        if not path.exists():
            LOG.info("Downloading %s", path.name)
            part = path.with_suffix(".part")
            part.write_bytes(download(px, py, px + piece_m, py + piece_m))
            part.rename(path)
        return path if _has_data(path) else None

    return [p for p in _in_parallel(one, corners) if p is not None]


def _in_parallel(work: Callable[[Any], Any], items: Sequence[Any]) -> List[Any]:
    """``work`` on every item, DOWNLOAD_THREADS at a time, results in the items' order."""
    if len(items) <= 1:
        return [work(i) for i in items]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(DOWNLOAD_THREADS, len(items))) as pool:
        return list(pool.map(work, items))


def fetch_ahn(bbox: BBox, cache_dir: Path) -> Fetched:
    """The 1 km AHN pieces covering the box (cached, so overlapping boxes share them)."""
    rect = projected_rect(bbox, AHN_EPSG)
    files = _fetch_pieces(rect, AHN_PIECE_M, cache_dir / "ahn" / "dtm_05m", "ahn_dtm05", lambda *b: ahn_piece(*b))
    if not files:
        raise RuntimeError(f"AHN has no data in {bbox.as_text()}: it covers the Netherlands only.")
    meta = {"source": "ahn", "service": AHN_WCS, "coverage": "dtm_05m", "pieces": len(files),
            "bbox": bbox.as_text(), "licence": AHN_LICENCE}
    return Fetched(files, AHN_EPSG, rect, meta)


# --- France ------------------------------------------------------------------------------------

def france_piece(x0: int, y0: int, x1: int, y1: int) -> bytes:
    """IGN's LiDAR HD 0.5 m DTM for a box in Lambert-93 metres, as a compressed GeoTIFF."""
    import numpy as np
    import rasterio

    w, h = int(round((x1 - x0) / 0.5)), int(round((y1 - y0) / 0.5))
    query = urllib.parse.urlencode({
        "SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": FRANCE_LAYER, "STYLES": "",
        "CRS": f"EPSG:{FRANCE_EPSG}", "BBOX": f"{x0},{y0},{x1},{y1}", "WIDTH": w, "HEIGHT": h,
        "FORMAT": "image/geotiff"})
    data = _get(f"{FRANCE_WMS}?{query}")
    if data[:4] not in (b"II*\x00", b"MM\x00*"):
        raise RuntimeError(f"IGN service returned no GeoTIFF: {data[:200]!r}")
    # The service's GeoTIFF names Lambert-93 loosely (an unnamed datum); write it back with the EPSG code.
    with rasterio.MemoryFile(data) as mem, mem.open() as src:
        z = src.read(1)
        nodata = src.nodata if src.nodata is not None else -9999.0
        transform = src.transform
    z = np.where(np.isfinite(z), z, nodata).astype("float32")
    profile = dict(driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=f"EPSG:{FRANCE_EPSG}",
                   transform=transform, nodata=nodata, compress="deflate", predictor=3, tiled=True)
    with rasterio.MemoryFile() as out:
        with out.open(**profile) as dst:
            dst.write(z, 1)
        return out.read()


def fetch_france(bbox: BBox, cache_dir: Path) -> Fetched:
    """The 1 km LiDAR HD DTM pieces covering the box (cached)."""
    rect = projected_rect(bbox, FRANCE_EPSG)
    files = _fetch_pieces(rect, FRANCE_PIECE_M, cache_dir / "france" / "lidarhd_mnt",
                          "lidarhd_mnt05", lambda *b: france_piece(*b))
    if not files:
        raise RuntimeError(f"IGN LiDAR HD has no DTM in {bbox.as_text()}: it covers France, and not yet all of it.")
    meta = {"source": "france", "service": FRANCE_WMS, "layer": FRANCE_LAYER, "pieces": len(files),
            "bbox": bbox.as_text(), "licence": FRANCE_LICENCE}
    return Fetched(files, FRANCE_EPSG, rect, meta)


# --- Scotland ----------------------------------------------------------------------------------

def grid_box(name: str) -> Optional[Tuple[int, int, int, int]]:
    """Extent of an Ordnance Survey grid tile name: HY20 (10 km), NS17SE (5 km), NG2004 (1 km)."""
    m = re.match(r"([A-Z]{2})(\d{2}|\d{4})(NE|NW|SE|SW)?_", name.upper())
    if not m or m.group(1)[0] not in _GRID_LETTERS or m.group(1)[1] not in _GRID_LETTERS:
        return None
    sq, digits, quarter = m.groups()
    i1, i2 = _GRID_LETTERS.index(sq[0]), _GRID_LETTERS.index(sq[1])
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


def _list_bucket(prefix: str) -> List[str]:
    keys: List[str] = []
    token = None
    while True:
        query = {"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}
        text = _get(SCOTLAND_BUCKET + "?" + urllib.parse.urlencode(query)).decode()
        keys += re.findall(r"<Key>([^<]*)</Key>", text)
        m = re.search(r"<NextContinuationToken>([^<]*)<", text)
        if not m:
            return keys
        token = m.group(1)


def scotland_tiles(cache_dir: Path, max_age_s: float = 30 * 86400) -> List[Dict[str, Any]]:
    """Every DTM tile in the Scottish bucket with its extent and survey rank (0 = most preferred)."""
    path = cache_dir / "scotland" / "dtm_tiles.json"
    if not path.exists() or time.time() - path.stat().st_mtime > max_age_s:
        tiles = []
        for rank, survey in enumerate(SCOTLAND_SURVEYS):
            for key in _list_bucket(survey):
                name = key.rsplit("/", 1)[1]
                box = grid_box(name)
                if "/dtm/" in key.lower() and name.lower().endswith(".tif") and box:
                    tiles.append({"key": key, "box": list(box), "rank": rank})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(tiles), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def choose_tiles(rect: Rect, tiles: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tiles reaching ``rect``, most preferred survey first, until their grid squares cover it.

    A tile may hold less than its grid square, so later surveys still fill what earlier ones lack:
    every survey's tiles are kept until the squares of the ones kept cover the box.
    """
    from shapely.geometry import box
    from shapely.ops import unary_union

    target = box(*rect)
    reaching = sorted((t for t in tiles if box(*t["box"]).intersects(target) and not box(*t["box"]).touches(target)),
                      key=lambda t: (t["rank"], t["key"]))
    used: List[Dict[str, Any]] = []
    for rank in sorted({t["rank"] for t in reaching}):
        used += [t for t in reaching if t["rank"] == rank]
        if unary_union([box(*t["box"]) for t in used]).contains(target):
            break
    return used


def read_tile_window(key: str, rect: Rect, out: Path) -> bool:
    """Write the part of a bucket tile inside ``rect`` to ``out``; False when the tile holds nothing there."""
    import numpy as np
    import rasterio
    from rasterio.errors import WindowError
    from rasterio.windows import Window, from_bounds

    with rasterio.Env(**_GDAL_ENV), rasterio.open("/vsicurl/" + SCOTLAND_BUCKET + key) as src:
        b = src.bounds
        x0, y0, x1, y1 = max(rect[0], b.left), max(rect[1], b.bottom), min(rect[2], b.right), min(rect[3], b.top)
        if x1 <= x0 or y1 <= y0:
            return False
        win = from_bounds(x0, y0, x1, y1, src.transform).round_offsets().round_lengths()
        try:
            win = win.intersection(Window(0, 0, src.width, src.height))
        except WindowError:
            return False
        if win.width < 1 or win.height < 1:
            return False
        arr = src.read(1, window=win)
        nodata = src.nodata
        if not np.isfinite(np.where(arr == nodata, np.nan, arr) if nodata is not None else arr).any():
            return False
        profile = src.profile | {"width": arr.shape[1], "height": arr.shape[0], "transform": src.window_transform(win),
                                 "driver": "GTiff", "compress": "deflate", "tiled": False}
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    with rasterio.open(part, "w", **profile) as dst:
        dst.write(arr, 1)
    part.rename(out)
    return True


def fetch_scotland(bbox: BBox, cache_dir: Path) -> Fetched:
    """The parts of the Scottish DTM tiles inside the box, most preferred survey first."""
    rect = projected_rect(bbox, SCOTLAND_EPSG, snap_m=10.0)
    used = choose_tiles(rect, scotland_tiles(cache_dir))
    folder = cache_dir / "scotland" / "windows"

    def one(t: Dict[str, Any]) -> Optional[Path]:
        name = t["key"].rsplit("/", 1)[1][:-4]
        out = folder / f"r{t['rank']}_{name}_{int(rect[0])}_{int(rect[1])}_{int(rect[2])}_{int(rect[3])}.tif"
        empty = out.with_suffix(".empty")
        if out.exists():
            return out
        if empty.exists():
            return None
        LOG.info("Reading %s", t["key"])
        if read_tile_window(t["key"], rect, out):
            return out
        empty.parent.mkdir(parents=True, exist_ok=True)
        empty.touch()
        return None

    files = [f for f in _in_parallel(one, used) if f is not None]  # most preferred survey first
    if not files:
        raise RuntimeError(f"The Scottish LiDAR has no DTM in {bbox.as_text()}.")
    meta = {"source": "scotland", "bucket": SCOTLAND_BUCKET, "tiles": [t["key"] for t in used],
            "bbox": bbox.as_text(), "licence": SCOTLAND_LICENCE}
    return Fetched(files, SCOTLAND_EPSG, rect, meta)


# --- Wales ---------------------------------------------------------------------------------------

def wales_tiles(cache_dir: Path, max_age_s: float = 30 * 86400) -> List[Dict[str, Any]]:
    """Every 1 km DTM tile in the Welsh Government's LiDAR catalogue: its square, link and year."""
    path = cache_dir / "wales" / "dtm_tiles.json"
    if not path.exists() or time.time() - path.stat().st_mtime > max_age_s:
        tiles: List[Dict[str, Any]] = []
        page = 10000
        while True:
            query = urllib.parse.urlencode({
                "service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": WALES_LAYER,
                "propertyName": "british_gr,dtm_link,year", "sortBy": "british_gr", "count": page,
                "startIndex": len(tiles), "outputFormat": "application/json"})
            feats = json.loads(_get(f"{WALES_WFS}?{query}"))["features"]
            for f in feats:
                props = f["properties"]
                box = grid_box(f"{props.get('british_gr') or ''}_")
                link = props.get("dtm_link") or ""
                tiles.append({"square": props.get("british_gr"), "box": list(box) if box else None,
                              "url": link if link.startswith("http") else "https://" + link,
                              "year": int(props.get("year") or 0)})
            if len(feats) < page:
                break
        tiles = [t for t in tiles if t["box"] and t["url"].lower().endswith(".tif")]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(tiles), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def wales_files(rect: Rect, cache_dir: Path) -> Tuple[List[Path], List[str]]:
    """The Welsh 1 km DTM tiles reaching ``rect`` (British National Grid) that hold data, and their squares.

    Where a square was flown twice the newest flight is used. Tiles are cached.
    """
    newest: Dict[str, Dict[str, Any]] = {}
    for t in wales_tiles(cache_dir):
        b = t["box"]
        if b[0] < rect[2] and rect[0] < b[2] and b[1] < rect[3] and rect[1] < b[3]:
            if t["square"] not in newest or t["year"] > newest[t["square"]]["year"]:
                newest[t["square"]] = t
    folder = cache_dir / "wales" / "dtm"
    folder.mkdir(parents=True, exist_ok=True)

    def one(t: Dict[str, Any]) -> Optional[Path]:
        path = folder / t["url"].rsplit("/", 1)[1]
        if not path.exists():
            LOG.info("Downloading %s", path.name)
            data = _get(t["url"])
            if data[:4] not in (b"II*\x00", b"MM\x00*"):
                raise RuntimeError(f"Welsh LiDAR tile {t['square']} is not a GeoTIFF: {data[:200]!r}")
            part = path.with_suffix(".part")
            part.write_bytes(data)
            part.rename(path)
        return path if _has_data(path) else None

    files = [f for f in _in_parallel(one, sorted(newest.values(), key=lambda t: t["square"])) if f is not None]
    return files, sorted(newest)


def fetch_wales(bbox: BBox, cache_dir: Path) -> Fetched:
    """The Welsh 1 km DTM tiles covering the box, the newest where a square was flown twice (cached)."""
    rect = projected_rect(bbox, WALES_EPSG)
    files, squares = wales_files(rect, cache_dir)
    if not files:
        raise RuntimeError(f"The Welsh Government LiDAR has no DTM in {bbox.as_text()}: it covers Wales only.")
    meta = {"source": "wales", "catalogue": f"{WALES_WFS} {WALES_LAYER}", "tiles": squares,
            "bbox": bbox.as_text(), "licence": WALES_LICENCE}
    return Fetched(files, WALES_EPSG, rect, meta)


# --- Norway ----------------------------------------------------------------------------------

def norway_piece(x0: int, y0: int, x1: int, y1: int) -> bytes:
    """Kartverket's 1 m DTM for a box in UTM 33N metres, as a compressed GeoTIFF. The service fills the sea
    and ground beyond Norway with 0, which becomes nodata here, so a border is not read as a cliff."""
    import numpy as np
    import rasterio

    w, h = int(round(x1 - x0)), int(round(y1 - y0))
    query = urllib.parse.urlencode({
        "service": "WCS", "version": "1.0.0", "request": "GetCoverage", "coverage": NORWAY_COVERAGE,
        "crs": f"EPSG:{NORWAY_EPSG}", "bbox": f"{x0},{y0},{x1},{y1}", "width": w, "height": h, "format": "GeoTIFF"})
    data = _get(f"{NORWAY_WCS}?{query}")
    if data[:4] not in (b"II*\x00", b"MM\x00*"):
        raise RuntimeError(f"Kartverket's service returned no GeoTIFF: {data[:200]!r}")
    with rasterio.MemoryFile(data) as mem, mem.open() as src:
        z = src.read(1).astype("float32")
        transform = src.transform
    nodata = -9999.0
    z = np.where(np.isfinite(z) & (z != 0.0), z, nodata).astype("float32")
    profile = dict(driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=f"EPSG:{NORWAY_EPSG}",
                   transform=transform, nodata=nodata, compress="deflate", predictor=3, tiled=True)
    with rasterio.MemoryFile() as out:
        with out.open(**profile) as dst:
            dst.write(z, 1)
        return out.read()


def fetch_norway(bbox: BBox, cache_dir: Path) -> Fetched:
    """The 1 km pieces of Norway's national 1 m DTM covering the box (cached)."""
    rect = projected_rect(bbox, NORWAY_EPSG)
    files = _fetch_pieces(rect, NORWAY_PIECE_M, cache_dir / "norway" / "dtm1", "nhm_dtm1", lambda *b: norway_piece(*b))
    if not files:
        raise RuntimeError(f"Kartverket's height model has no land in {bbox.as_text()}: it covers Norway only.")
    meta = {"source": "norway", "service": NORWAY_WCS, "coverage": NORWAY_COVERAGE, "pieces": len(files),
            "bbox": bbox.as_text(), "licence": NORWAY_LICENCE}
    return Fetched(files, NORWAY_EPSG, rect, meta)


# --- Choice ---------------------------------------------------------------------------------------

def fetch(source: str, bbox: BBox, cache_dir: Path) -> Fetched:
    if source == "ahn":
        return fetch_ahn(bbox, cache_dir)
    if source == "france":
        return fetch_france(bbox, cache_dir)
    if source == "scotland":
        return fetch_scotland(bbox, cache_dir)
    if source == "wales":
        return fetch_wales(bbox, cache_dir)
    if source == "norway":
        return fetch_norway(bbox, cache_dir)
    raise ValueError(f"No DTM download for source {source!r}")


def mosaic(fetched: Fetched, res_m: float, cache_dir: Path) -> Path:
    """One DTM on MayaScan's grid covering exactly the box, from the fetched pieces (cached)."""
    from mayascan.dtm_input import scan_rasters, write_dtm

    x0, y0, x1, y1 = (math.floor(fetched.rect[0] / res_m) * res_m, math.floor(fetched.rect[1] / res_m) * res_m,
                      math.ceil(fetched.rect[2] / res_m) * res_m, math.ceil(fetched.rect[3] / res_m) * res_m)
    name = fetched.metadata.get("source", "dtm")
    out = cache_dir / name / "mosaics" / f"{name}_{x0:.0f}_{y0:.0f}_{x1:.0f}_{y1:.0f}_{res_m:g}m.tif"
    if not out.exists():
        scan = scan_rasters(fetched.files, res_m)
        part = out.with_suffix(".part.tif")
        out.parent.mkdir(parents=True, exist_ok=True)
        if write_dtm(scan.files, part, scan.crs, scan.res_m, (x0, y0, x1, y1)) == 0:
            part.unlink()
            raise RuntimeError(f"No DTM data inside {fetched.metadata.get('bbox')}.")
        part.rename(out)
    return out
