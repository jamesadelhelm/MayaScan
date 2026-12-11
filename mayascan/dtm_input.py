"""Bare-earth DTM rasters as input: one raster or a folder of tiles.

Many national programmes and archives deliver LiDAR only as DTM rasters (GeoTIFF,
ASCII grid, Erdas Imagine). They are put on the same grid a point cloud would get:
projected metres (the UTM zone of the data's center when the files are in feet,
degrees or several CRSs), heights in metres, cells on whole multiples of the
resolution. Finer rasters are averaged down to the detector's resolution; a raster
coarser than it keeps its own resolution, since upsampling adds no detail.

Rasters must be bare earth (a DTM, not a DSM with trees and buildings).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.crs import CRS as RioCRS
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window, from_bounds

from mayascan.errors import InputError
from mayascan.pointcloud import Rect, _unit_factor

RASTER_SUFFIXES = (".tif", ".tiff", ".vrt", ".img", ".asc")
NODATA = -9999.0
# Supplied DTMs leave cells with no ground point empty (AHN does, under trees and posts). MayaScan's own
# gridding fills such cells in sparse ground (pointcloud.fill_sparse_cells); for a raster, gaps inside
# the data up to this size are filled with the nearest value. Larger gaps (buildings, water) stay empty.
SMALL_GAP_M2 = 50.0
_COARSER = 1.5  # a source this many times coarser than the requested grid keeps its own resolution


def is_raster(path: Path) -> bool:
    return Path(path).suffix.lower() in RASTER_SUFFIXES


def find_rasters(folder: Path) -> List[Path]:
    """DTM rasters in a folder and its subfolders, in a stable order (GDAL sidecar folders skipped)."""
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and is_raster(p) and not p.name.startswith("."))


@dataclass(frozen=True)
class RasterFile:
    """What a raster's header says, with the CRS it is read in."""

    path: Path
    crs_wkt: str           # the file's CRS, or the one given with --input-crs
    crs_assumed: bool      # the file had no CRS; ``crs_wkt`` was given by the user
    native_extent: Rect    # in the file's CRS
    res: Tuple[float, float]  # cell size in the file's units (x, y)
    nodata: Optional[float]

    @property
    def full_crs(self) -> CRS:
        return CRS.from_wkt(self.crs_wkt)

    @property
    def crs(self) -> CRS:
        """The horizontal CRS (the first part of a compound CRS)."""
        c = self.full_crs
        return c.sub_crs_list[0] if c.is_compound else c

    @property
    def extent(self) -> Rect:  # for metric_target, which reads .crs and .extent
        return self.native_extent

    def z_to_metres(self) -> Tuple[float, str]:
        """Metres per height unit, and why: the vertical CRS if there is one, else the horizontal unit."""
        c = self.full_crs
        if c.is_compound and len(c.sub_crs_list) > 1:
            f = _unit_factor(c.sub_crs_list[1])
            if f is not None:
                return f, f"vertical CRS {c.sub_crs_list[1].name}"
        f = _unit_factor(self.crs)
        if f is not None:
            return f, f"assumed the same as the horizontal unit of {self.crs.name}"
        return 1.0, "assumed metres (the raster has no vertical or projected CRS)"

    def res_m(self) -> float:
        """Cell size in metres (the larger side; degrees converted at the raster's center latitude)."""
        f = _unit_factor(self.crs)
        if f is not None:
            return max(self.res) * f
        lat = math.radians((self.native_extent[1] + self.native_extent[3]) / 2)
        return max(self.res[0] * 111_320.0 * math.cos(lat), self.res[1] * 110_540.0)


def read_raster(path: Path, assume_crs: Optional[CRS] = None) -> RasterFile:
    """Read a raster's header. ``assume_crs`` is used only when the file has no CRS."""
    try:
        with rasterio.open(path) as src:
            if src.count < 1:
                raise InputError(f"{path.name} has no bands.")
            t = src.transform
            if t.b != 0 or t.d != 0:
                raise InputError(f"{path.name} is rotated; warp it to a north-up grid first (gdalwarp).")
            wkt = src.crs.to_wkt() if src.crs else None
            b = src.bounds
            info = (wkt, (b.left, b.bottom, b.right, b.top), (abs(t.a), abs(t.e)), src.nodata)
    except rasterio.errors.RasterioIOError as exc:
        raise InputError(f"Could not read {path}: {exc}") from exc
    wkt, extent, res, nodata = info
    assumed = False
    if not wkt:
        if assume_crs is None:
            raise InputError(f"{path.name} has no coordinate system. Give it with --input-crs, e.g. --input-crs EPSG:27700.")
        wkt, assumed = assume_crs.to_wkt(), True
    return RasterFile(Path(path), wkt, assumed, extent, res, nodata)


@dataclass(frozen=True)
class RasterInput:
    """A raster and its extent in the survey CRS."""

    file: RasterFile
    extent: Rect

    @property
    def path(self) -> Path:
        return self.file.path


@dataclass(frozen=True)
class RasterScan:
    files: List[RasterInput]
    crs: CRS          # the grid's CRS: the files' own, or a UTM zone they are warped to
    reproject: bool
    res_m: float      # the grid's resolution
    notes: List[str]  # unit, CRS and resolution notes, for the log and run_params.json


def _ring(rect: Rect, n: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = rect
    t = np.linspace(0.0, 1.0, n)
    xs = np.concatenate([x0 + (x1 - x0) * t, np.full(n, x1), x1 - (x1 - x0) * t, np.full(n, x0)])
    ys = np.concatenate([np.full(n, y0), y0 + (y1 - y0) * t, np.full(n, y1), y1 - (y1 - y0) * t])
    return xs, ys


def _envelope_in(rect: Rect, src: CRS, dst: CRS) -> Rect:
    if src.equals(dst, ignore_axis_order=True):
        return rect
    xs, ys = Transformer.from_crs(src, dst, always_xy=True).transform(*_ring(rect))
    return float(np.min(xs)), float(np.min(ys)), float(np.max(xs)), float(np.max(ys))


def scan_rasters(paths: Sequence[Path], res_m: float, assume_crs: Optional[CRS] = None) -> RasterScan:
    """Read every raster's header and choose the grid's CRS and resolution."""
    from mayascan.pointcloud import metric_target

    if not paths:
        raise InputError("No raster files (.tif, .tiff, .vrt, .img, .asc) found.")
    files = [read_raster(p, assume_crs) for p in paths]
    target = metric_target(files)  # type: ignore[arg-type]  # RasterFile has the .crs and .extent it reads
    crs = target if target is not None else files[0].crs
    notes: List[str] = []
    if target is not None:
        names = sorted({f.crs.name for f in files})
        notes.append(f"Warping from {', '.join(names)} to {target.name} (metres).")
    for f in files:
        if f.crs_assumed:
            notes.append(f"{f.path.name}: no CRS in the file; read as {f.crs.name} (--input-crs).")
        factor, why = f.z_to_metres()
        if abs(factor - 1.0) > 1e-12:
            notes.append(f"{f.path.name}: heights × {factor:.10g} to metres ({why}).")
    coarsest = max(f.res_m() for f in files)
    grid = float(res_m)
    if coarsest > _COARSER * grid:
        grid = round(coarsest, 3)
        notes.append(
            f"The rasters are {coarsest:.2f} m; gridding at {grid:g} m instead of {res_m:g} m. The detector was "
            f"tuned on 1 m DTMs: at {grid:g} m, mounds less than about {3 * grid:.0f} m across are missed."
        )
    elif min(f.res_m() for f in files) < grid / _COARSER:
        notes.append(f"Averaging the {min(f.res_m() for f in files):.2f} m rasters to {grid:g} m cells.")
    inputs = [RasterInput(f, _envelope_in(f.native_extent, f.crs, crs)) for f in files]
    return RasterScan(inputs, crs, target is not None, grid, notes)


def snapped_area(files: Sequence[RasterInput], res_m: float) -> Rect:
    """The union of the files' extents, snapped outward to whole cells (as survey grids are)."""
    r = float(res_m)
    return (math.floor(min(f.extent[0] for f in files) / r + 1e-9) * r,
            math.floor(min(f.extent[1] for f in files) / r + 1e-9) * r,
            math.ceil(max(f.extent[2] for f in files) / r - 1e-9) * r,
            math.ceil(max(f.extent[3] for f in files) / r - 1e-9) * r)


def _overlaps(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def fill_small_gaps(dtm: np.ndarray, res_m: float, max_m2: float = SMALL_GAP_M2) -> int:
    """Fill, in place, gaps of at most ``max_m2`` inside the data with the nearest value; return the cells filled.

    Gaps reaching the edge of the array are left: they may be the edge of the data, or part of a larger
    gap beyond it, so a tile and a whole run fill the same cells.
    """
    from scipy import ndimage as ndi

    missing = ~np.isfinite(dtm)
    if not missing.any() or missing.all():
        return 0
    labels, n = ndi.label(missing)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    small = sizes <= max_m2 / res_m ** 2
    small[0] = False
    small[np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))] = False
    fill = small[labels]
    if not fill.any():
        return 0
    idx = ndi.distance_transform_edt(missing, return_distances=False, return_indices=True)
    dtm[fill] = dtm[tuple(i[fill] for i in idx)]
    return int(fill.sum())


def write_dtm(files: Sequence[RasterInput], out_path: Path, crs: CRS, res_m: float, rect: Rect) -> int:
    """Warp the rasters that reach ``rect`` onto its grid in metres and write a float32 GeoTIFF.

    Where rasters overlap, the first in the list wins. Small gaps inside the data are filled
    (fill_small_gaps). Returns the number of cells with data.
    The same cell gets the same value whatever ``rect`` is, so tiles match a whole run.
    """
    x0, y0, x1, y1 = rect
    width, height = int(round((x1 - x0) / res_m)), int(round((y1 - y0) / res_m))
    transform = Affine(res_m, 0.0, x0, 0.0, -res_m, y1)
    dst = np.full((height, width), np.nan, dtype="float32")
    dst_crs = RioCRS.from_wkt(crs.to_wkt())
    for item in files:
        f = item.file
        if not _overlaps(item.extent, rect):
            continue
        with rasterio.open(f.path) as src:
            # Read the source cells under the tile, with a margin for the resampling kernel.
            need = _envelope_in(rect, crs, f.crs)
            pad_x, pad_y = 3 * f.res[0], 3 * f.res[1]
            win = from_bounds(need[0] - pad_x, need[1] - pad_y, need[2] + pad_x, need[3] + pad_y, src.transform)
            win = win.round_offsets(op="floor").round_lengths(op="ceil")
            win = win.intersection(Window(0, 0, src.width, src.height))
            if win.width <= 0 or win.height <= 0:
                continue
            arr = src.read(1, window=win).astype("float32")
            if f.nodata is not None:
                arr[arr == np.float32(f.nodata)] = np.nan
            arr[~np.isfinite(arr)] = np.nan
            if not np.isfinite(arr).any():
                continue
            out = np.full((height, width), np.nan, dtype="float32")
            finer = f.res_m() < res_m / 1.01
            reproject(
                arr, out,
                src_transform=src.window_transform(win), src_crs=RioCRS.from_wkt(f.crs_wkt), src_nodata=np.nan,
                dst_transform=transform, dst_crs=dst_crs, dst_nodata=np.nan,
                resampling=Resampling.average if finer else Resampling.bilinear,
                tolerance=0.0,  # exact transforms: an approximate one depends on the tile's extent
            )
        out *= np.float32(f.z_to_metres()[0])
        fill = np.isnan(dst) & np.isfinite(out)
        dst[fill] = out[fill]
    fill_small_gaps(dst, res_m)
    valid = int(np.isfinite(dst).sum())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(
        driver="GTiff", width=width, height=height, count=1, dtype="float32", crs=dst_crs, transform=transform,
        nodata=NODATA, compress="deflate", tiled=True, blockxsize=256, blockysize=256,
    )
    with rasterio.open(out_path, "w", **profile) as dst_file:
        dst_file.write(np.where(np.isfinite(dst), dst, NODATA).astype("float32"), 1)
    return valid


@dataclass(frozen=True)
class RasterCrop:
    """Terrain source for raster surveys: warps the rasters that reach each tile onto its grid (picklable)."""

    files: Tuple[RasterInput, ...]
    crs_wkt: str
    res_m: float
    gives_dtm = True

    def write_dtm(self, tile_extent: Rect, dtm_path: Path) -> str:
        reaching = [f for f in self.files if _overlaps(f.extent, tile_extent)]
        if not reaching:
            raise RuntimeError("no input raster overlaps this tile")
        if write_dtm(reaching, dtm_path, CRS.from_wkt(self.crs_wkt), self.res_m, tile_extent) == 0:
            raise RuntimeError("no raster data inside this tile")
        return ", ".join(f.path.name for f in reaching[:5]) + (" …" if len(reaching) > 5 else "")
