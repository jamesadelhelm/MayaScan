"""Point cloud QC and DTM construction with PDAL."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyproj import CRS, Transformer

from mayascan.geo import _utm_epsg_from_lonlat
from mayascan.log import LOG, run_cmd

PDAL_INSTALL_HINT = (
    "PDAL is not installed or not on PATH. Install it with `conda install -c conda-forge pdal` "
    "(or `brew install pdal` on macOS), create the full environment with `conda env create -f environment.yml`, "
    "or run the Docker image (see the README)."
)


def pdal_available() -> bool:
    """Whether the ``pdal`` command can be run."""
    import shutil

    return shutil.which("pdal") is not None


def pdal_version() -> str:
    try:
        proc = subprocess.run(["pdal", "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return (proc.stdout or "").strip()
    except Exception:
        return "pdal (unknown)"


def query_point_cloud_info(laz_path: Path) -> Dict[str, Any]:
    """Run pdal info --summary and return parsed JSON, or {} on failure."""
    try:
        proc = subprocess.run(
            ["pdal", "info", "--summary", str(laz_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            return {}
        return json.loads(proc.stdout or "{}")
    except Exception:
        return {}


def check_point_cloud_density(laz_path: Path, dtm_resolution_m: float, ground_only: bool = False) -> Optional[float]:
    """
    Return approximate point density (pts/m²) or None if unavailable.
    Warns if density is too low for the chosen DTM resolution.
    Assumes the source CRS is metric (typical for pre-processed LAZ tiles).
    """
    info = query_point_cloud_info(laz_path)
    summary = info.get("summary", {})
    num_points = summary.get("num_points") or summary.get("numPoints")
    bounds = summary.get("bounds", {})

    if num_points is None or not bounds:
        LOG.info("Point cloud density check skipped (pdal info returned no summary data)")
        return None

    try:
        dx = float(bounds.get("maxx", 0)) - float(bounds.get("minx", 0))
        dy = float(bounds.get("maxy", 0)) - float(bounds.get("miny", 0))
        area_m2 = dx * dy
    except (TypeError, ValueError):
        return None

    if area_m2 <= 0:
        return None

    density = float(num_points) / area_m2
    LOG.info(
        "Point cloud: %d points | tile area ~%.0f m² | density ~%.2f pts/m²",
        int(num_points), area_m2, density,
    )

    # Thresholds: all returns need about 4 pts/m² for a 1 m DTM; ground-only data needs
    # about one ground point per DTM cell. Both scale with cell area.
    cell_m2 = float(dtm_resolution_m) ** 2
    kind = "ground points" if ground_only else "points"
    very_low, marginal = ((0.25, 1.0) if ground_only else (1.0, 4.0))
    very_low, marginal = very_low / cell_m2, marginal / cell_m2

    if density < very_low:
        msg = (
            f"Point density is very low ({density:.2f} {kind}/m²). "
            f"A reliable {dtm_resolution_m:.1f} m DTM typically needs ≥{marginal:g} {kind}/m². "
            "Results are likely unreliable — consider a coarser resolution or "
            "a better-covered tile."
        )
        LOG.warning(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
    elif density < marginal:
        msg = (
            f"Point density is marginal ({density:.2f} {kind}/m²) for a "
            f"{dtm_resolution_m:.1f} m DTM. Consider a coarser --resolution-m or "
            "verify point coverage before interpreting results."
        )
        LOG.warning(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
    else:
        LOG.info("Point density adequate for %.1f m resolution (%.2f %s/m²)", dtm_resolution_m, density, kind)

    return density


def snapped_bounds(laz_path: Path, resolution_m: float) -> Optional[Tuple[float, float, float, float]]:
    """The file's header extent, padded by a cell and snapped outward to multiples of the resolution.

    Headers are often rounded (a file whose points start at 647559.98 may say
    647560), so the extent is widened by one cell on every side; the extra cells
    are nodata where there are no points. Returns None if the header is unreadable.
    """
    import math

    try:
        x0, y0, x1, y1 = read_header(laz_path).extent
    except RuntimeError:
        return None
    r = float(resolution_m)
    return (math.floor(x0 / r) * r - r, math.floor(y0 / r) * r - r,
            (math.floor(x1 / r) + 2) * r, (math.floor(y1 / r) + 2) * r)


NOISE_CLASSES = (7, 18)  # ASPRS low and high noise


def _drop_noise() -> List[Dict[str, Any]]:
    """PDAL stages that remove noise points. One negated range per stage: ranges of the
    same dimension within one filters.range are ORed, so "not 7 or not 18" would keep all."""
    return [{"type": "filters.range", "limits": f"Classification![{c}:{c}]"} for c in NOISE_CLASSES]


def point_classes(laz_path: Path) -> Optional[List[int]]:
    """The classification codes present in a point cloud (reads every point), or None if unknown."""
    try:
        out = subprocess.run(
            ["pdal", "info", "--stats", "--dimensions", "Classification", "--enumerate", "Classification", str(laz_path)],
            capture_output=True, text=True, check=True,
        ).stdout
        values = json.loads(out)["stats"]["statistic"][0]["values"]
        return sorted(int(v) for v in values)
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def _ground_stages(laz_path: Path) -> List[Dict[str, Any]]:
    """Which points to grid when SMRF is not run.

    A classified file (any class other than 0 "never classified" and 1 "unclassified")
    gives its ground class (2) only: the minimum of all points would keep roofs, and low
    vegetation wherever the canopy hides the ground. A file that was never classified
    gives every point except noise, with a warning to try SMRF.
    """
    classes = point_classes(laz_path)
    if classes is None:
        LOG.warning("Could not read the point classes of %s; gridding all points except noise.", laz_path.name)
        return _drop_noise()
    if any(c not in (0, 1) for c in classes):
        LOG.info("Point classes %s: gridding the ground class (2) only", classes)
        return [{"type": "filters.range", "limits": "Classification[2:2]"}]
    msg = (f"{laz_path.name} has no ground classification (classes {classes}); gridding the lowest of all points. "
           "In vegetated or built-up areas use --try-smrf to classify ground first.")
    LOG.warning(msg)
    print(f"WARNING: {msg}", file=sys.stderr)
    return _drop_noise()


# Sparse ground (old LiDAR near one point per m², or ground under dense canopy) leaves cells
# with no point within √2 cells. Unfilled, they chain into networks that cut the data into
# pieces and keep summits out. Such cells take the lowest point within SPARSE_RADIUS_CELLS
# instead, but only where the ground is sparse, measured over the cells that have points:
# in dense data an empty cell marks a cliff face, a building or water, and stays empty.
SPARSE_RADIUS_CELLS = 2.26        # lowest point within this radius, about 8 points at the threshold
SPARSE_POINTS_PER_CELL = 0.8      # ground counts as sparse below this many points per cell
SPARSE_SIGMA_M = 5.0              # scale over which the local point density is measured


def fill_sparse_cells(dtm: np.ndarray, wide_min: np.ndarray, wide_count: np.ndarray, res_m: float) -> int:
    """Fill, in place, empty cells of ``dtm`` (NaN) in sparse ground from ``wide_min``.

    ``wide_min`` and ``wide_count`` are the lowest point and the point count within
    SPARSE_RADIUS_CELLS of each cell (NaN and 0 where there is none). Returns the number of
    cells filled.
    """
    from scipy import ndimage as ndi

    empty = ~np.isfinite(dtm) & np.isfinite(wide_min)
    if not empty.any():
        return 0
    count = np.nan_to_num(wide_count.astype(np.float64), nan=0.0)
    sigma = SPARSE_SIGMA_M / res_m
    # Mean count over cells that have points: a void does not dilute the density beside it.
    mean_count = ndi.gaussian_filter(count, sigma) / np.maximum(ndi.gaussian_filter((count > 0).astype(np.float64), sigma), 1e-9)
    per_cell = mean_count / (np.pi * SPARSE_RADIUS_CELLS ** 2)
    fill = empty & (per_cell < SPARSE_POINTS_PER_CELL)
    dtm[fill] = wide_min[fill]
    return int(fill.sum())


def build_dtm_from_laz(
    laz_path: Path,
    out_dtm_tif: Path,
    tmp_dir: Path,
    resolution_m: float,
    try_smrf: bool,
    smrf_scalar: float = 1.25,
    smrf_slope: float = 0.15,
    smrf_threshold: float = 0.5,
    smrf_window: float = 16.0,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    sparse_fill: bool = True,
    density_tif: Optional[Path] = None,
) -> None:
    """
    Robust PDAL approach:
    - optionally classify ground with SMRF into temp LAS
    - write DTM via writers.gdal using gdalopts

    ``bounds`` (min_x, min_y, max_x, max_y), multiples of the resolution, fixes
    the grid: the raster then covers exactly that rectangle, so DTMs of
    neighbouring tiles line up cell for cell. Without it the file's extent is
    snapped outward to whole cells, so every DTM of the same area shares one grid
    whatever the exact coordinates of its outermost points.
    With ``sparse_fill``, empty cells where the ground is sparse take the lowest
    point within a wider radius (see fill_sparse_cells).
    ``density_tif`` (with ``sparse_fill``) receives the points per m² around each
    cell, so a reviewer can see where the data is thin.
    """
    if not laz_path.exists():
        raise FileNotFoundError(
            f"Input LAZ/LAS not found: {laz_path}\n"
            f"Tip: pass the real tile path."
        )

    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_path = laz_path
    if bounds is None:
        bounds = snapped_bounds(laz_path, resolution_m)

    if try_smrf:
        smrf_out = tmp_dir / "ground_smrf.las"
        LOG.info(
            "SMRF params: scalar=%.3f slope=%.3f threshold=%.3f window=%.1f",
            smrf_scalar, smrf_slope, smrf_threshold, smrf_window,
        )
        smrf_json = {
            "pipeline": [
                {"type": "readers.las", "filename": str(in_path)},
                *_drop_noise(),
                # Some datasets (several 3DEP projects) store return number 0 for some points, which SMRF refuses.
                {"type": "filters.assign", "value": ["ReturnNumber = 1 WHERE ReturnNumber < 1",
                                                     "NumberOfReturns = 1 WHERE NumberOfReturns < 1"]},
                {
                    "type": "filters.smrf",
                    "scalar": float(smrf_scalar),
                    "slope": float(smrf_slope),
                    "threshold": float(smrf_threshold),
                    "window": float(smrf_window),
                },
                {"type": "writers.las", "filename": str(smrf_out)},
            ]
        }
        smrf_path = tmp_dir / "pdal_smrf.json"
        smrf_path.write_text(json.dumps(smrf_json, indent=2), encoding="utf-8")
        LOG.info("Running: pdal pipeline %s", smrf_path)
        run_cmd(["pdal", "pipeline", str(smrf_path)])
        in_path = smrf_out

    pipeline: List[Dict[str, Any]] = [{"type": "readers.las", "filename": str(in_path)}]
    if try_smrf:
        pipeline.append({"type": "filters.range", "limits": "Classification[2:2]"})
    else:
        pipeline.extend(_ground_stages(in_path))

    grid_bounds = (
        {}
        if bounds is None
        # PDAL places cells from min to max inclusive; stop one cell short.
        else {"bounds": f"([{bounds[0]},{bounds[2] - resolution_m}],[{bounds[1]},{bounds[3] - resolution_m}])"}
    )
    pipeline.append(
        {
            "type": "writers.gdal",
            "filename": str(out_dtm_tif),
            "resolution": float(resolution_m),
            # PDAL takes points within this radius of each cell centre (default √2 cells). With
            # coordinates stored to the centimetre or millimetre many points sit exactly on that
            # circle, and floating-point rounding (which depends on the file's offsets and the
            # grid origin) then decides whether they count. A radius just under √2 cannot be hit
            # exactly, so the same points always give the same DTM.
            "radius": float(resolution_m) * 1.41421,
            "output_type": "min",
            "dimension": "Z",
            "data_type": "float32",
            "nodata": -9999.0,
            **grid_bounds,
            "gdaldriver": "GTiff",
            "gdalopts": [
                "TILED=YES",
                "BLOCKXSIZE=256",
                "BLOCKYSIZE=256",
                "COMPRESS=DEFLATE",
                "PREDICTOR=2",
                "BIGTIFF=IF_SAFER",
            ],
        }
    )

    # The same points again, for the cells sparse ground leaves empty (see fill_sparse_cells).
    wide_tif = tmp_dir / "dtm_wide.tif"
    if sparse_fill:
        pipeline.append(
            {
                "type": "writers.gdal",
                "filename": str(wide_tif),
                "resolution": float(resolution_m),
                "radius": float(resolution_m) * SPARSE_RADIUS_CELLS,
                "output_type": "min,count",
                "dimension": "Z",
                "data_type": "float32",
                "nodata": -9999.0,
                **grid_bounds,
                "gdaldriver": "GTiff",
                "gdalopts": ["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER"],
            }
        )

    dtm_json = {"pipeline": pipeline}
    dtm_path = tmp_dir / "pdal_dtm.json"
    dtm_path.write_text(json.dumps(dtm_json, indent=2), encoding="utf-8")
    LOG.info("Running: pdal pipeline %s", dtm_path)
    run_cmd(["pdal", "pipeline", str(dtm_path)])

    if not out_dtm_tif.exists():
        raise RuntimeError(f"DTM did not get written (expected {out_dtm_tif})")
    if sparse_fill:
        _fill_sparse_dtm(out_dtm_tif, wide_tif, resolution_m, density_tif)


def point_density(wide_count: np.ndarray, res_m: float) -> np.ndarray:
    """Points per m² around each cell (smoothed over SPARSE_SIGMA_M), from the counts within SPARSE_RADIUS_CELLS."""
    from scipy import ndimage as ndi

    per_m2 = np.nan_to_num(wide_count.astype(np.float64), nan=0.0) / (np.pi * (SPARSE_RADIUS_CELLS * res_m) ** 2)
    return ndi.gaussian_filter(per_m2, SPARSE_SIGMA_M / res_m).astype(np.float32)


def _fill_sparse_dtm(dtm_tif: Path, wide_tif: Path, resolution_m: float, density_tif: Optional[Path] = None) -> None:
    """Apply fill_sparse_cells to a written DTM; the file is rewritten only if a cell is filled.
    With ``density_tif``, also write the points per m² around each cell there."""
    import rasterio

    with rasterio.open(dtm_tif) as src, rasterio.open(wide_tif) as wide:
        nodata = src.nodata
        profile = src.profile
        dtm = src.read(1).astype(np.float32)
        dtm[dtm == nodata] = np.nan
        wide_min, wide_count = wide.read(1).astype(np.float32), wide.read(2).astype(np.float32)
        wide_min[wide_min == wide.nodata] = np.nan
        wide_count[wide_count == wide.nodata] = 0
    if density_tif is not None:
        with rasterio.open(density_tif, "w", **{**profile, "nodata": None}) as dst:
            dst.write(point_density(wide_count, resolution_m), 1)
    filled = fill_sparse_cells(dtm, wide_min, wide_count, resolution_m)
    wide_tif.unlink(missing_ok=True)
    if not filled:
        return
    LOG.info("Sparse ground: filled %d empty DTM cells from points within %.1f m", filled, SPARSE_RADIUS_CELLS * resolution_m)
    with rasterio.open(dtm_tif, "r+") as dst:
        dst.write(np.where(np.isfinite(dtm), dtm, nodata).astype(np.float32), 1)


Rect = Tuple[float, float, float, float]


@dataclass(frozen=True)
class CloudHeader:
    """What a LAS/LAZ header says: extent, coordinate systems and point count."""

    path: Path
    extent: Rect                  # min_x, min_y, max_x, max_y in the file's CRS
    horizontal_wkt: Optional[str]
    vertical_wkt: Optional[str]
    count: int

    @property
    def crs(self) -> Optional[CRS]:
        return CRS.from_wkt(self.horizontal_wkt) if self.horizontal_wkt else None


def read_header(path: Path) -> CloudHeader:
    """Read a LAS/LAZ header with ``pdal info --metadata`` (fast: no points are read)."""
    try:
        proc = subprocess.run(
            ["pdal", "info", "--metadata", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:  # PDAL missing, or a header that never comes back
        raise RuntimeError(f"Could not read the header of {path}: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"Could not read the header of {path}: {(proc.stderr or '').strip()[:300]}")
    meta = json.loads(proc.stdout or "{}").get("metadata", {})
    try:
        rect = (float(meta["minx"]), float(meta["miny"]), float(meta["maxx"]), float(meta["maxy"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{path} has no extent in its header") from exc
    srs = meta.get("srs") or {}
    return CloudHeader(
        Path(path), rect, srs.get("horizontal") or srs.get("wkt") or None, srs.get("vertical") or None,
        int(meta.get("count") or 0),
    )


def foreign_format(path: Path) -> Optional[str]:
    """Why a file named .las/.laz is not LAS at all, for formats PDAL only calls an invalid signature."""
    try:
        with open(path, "rb") as f:
            head = f.read(8)
    except OSError:
        return None
    if head.startswith(b"FASTBIN"):
        return (f"{Path(path).name} is a TerraScan FastBinary file, not LAS/LAZ, despite its name. Export it to "
                "LAS/LAZ in TerraScan, or scan a DTM GeoTIFF of the same data (NASA G-LiHT publishes one per transect).")
    return None


def _unit_factor(crs: CRS) -> Optional[float]:
    """Metres per unit of the first axis, or None when the axis is not a length (degrees)."""
    axes = crs.axis_info
    if not axes or crs.is_geographic:
        return None
    return float(axes[0].unit_conversion_factor)


def is_metric(crs: CRS) -> bool:
    """A projected CRS whose coordinates are metres."""
    f = _unit_factor(crs)
    return bool(crs.is_projected) and f is not None and abs(f - 1.0) < 1e-9


def z_to_metres(header: CloudHeader) -> Tuple[float, str]:
    """Metres per Z unit, and where that came from.

    The vertical CRS says it when the file has one. Otherwise heights are taken
    to be in the horizontal unit, as in nearly all national and state deliveries.
    """
    if header.vertical_wkt:
        vertical = CRS.from_wkt(header.vertical_wkt)
        f = _unit_factor(vertical)
        if f is not None:
            return f, f"vertical CRS {vertical.name}"
    crs = header.crs
    f = _unit_factor(crs) if crs is not None else None
    if f is not None:
        return f, f"assumed the same as the horizontal unit of {crs.name}"
    return 1.0, "assumed metres (the file has no vertical or projected CRS)"


def metric_target(headers: Sequence[CloudHeader]) -> Optional[CRS]:
    """None when the files already share one projected CRS in metres; otherwise the UTM zone of their center."""
    crss = [h.crs for h in headers]
    if any(c is None for c in crss):
        raise ValueError("A file has no coordinate system.")
    first = crss[0]
    if is_metric(first) and all(c.equals(first, ignore_axis_order=True) for c in crss[1:]):
        return None
    lons, lats = [], []
    for h, c in zip(headers, crss):
        to_ll = Transformer.from_crs(c, "EPSG:4326", always_xy=True)
        for x, y in ((h.extent[0], h.extent[1]), (h.extent[2], h.extent[3])):
            lon, lat = to_ll.transform(x, y)
            lons.append(lon)
            lats.append(lat)
    return CRS.from_epsg(_utm_epsg_from_lonlat((min(lons) + max(lons)) / 2, (min(lats) + max(lats)) / 2))


def extent_in(header: CloudHeader, target: Optional[CRS]) -> Rect:
    """The file's extent in the target CRS: an envelope of its reprojected outline."""
    if target is None:
        return header.extent
    x0, y0, x1, y1 = header.extent
    t = np.linspace(0.0, 1.0, 16)
    xs = np.concatenate([x0 + (x1 - x0) * t, np.full(16, x1), x1 - (x1 - x0) * t, np.full(16, x0)])
    ys = np.concatenate([np.full(16, y0), y0 + (y1 - y0) * t, np.full(16, y1), y1 - (y1 - y0) * t])
    tx, ty = Transformer.from_crs(header.crs, target, always_xy=True).transform(xs, ys)
    return float(min(tx)), float(min(ty)), float(max(tx)), float(max(ty))


def write_metric_points(
    headers: Sequence[CloudHeader], out_path: Path, target: Optional[CRS] = None, rect: Optional[Rect] = None
) -> int:
    """Merge files into one LAZ in metres: Z scaled to metres, reprojected to ``target`` if given, cropped to ``rect``.

    ``rect`` is in the target CRS (or the files' CRS when there is no target). Returns the points written.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stages: List[Dict[str, Any]] = []
    tips = []
    for i, h in enumerate(headers):
        stages.append({"type": "readers.las", "filename": str(h.path), "tag": f"read{i}"})
        tip = f"read{i}"
        factor, _ = z_to_metres(h)
        if abs(factor - 1.0) > 1e-12:
            stages.append({"type": "filters.assign", "value": f"Z = Z * {factor!r}", "inputs": [tip], "tag": f"z{i}"})
            tip = f"z{i}"
        if target is not None:
            stages.append({
                "type": "filters.reprojection", "in_srs": h.horizontal_wkt, "out_srs": target.to_wkt(),
                "inputs": [tip], "tag": f"proj{i}",
            })
            tip = f"proj{i}"
        tips.append(tip)
    stages.append({"type": "filters.merge", "inputs": tips, "tag": "merged"})
    if rect is not None:
        x0, y0, x1, y1 = rect
        stages.append({"type": "filters.crop", "bounds": f"([{x0},{x1}],[{y0},{y1}])"})
    writer: Dict[str, Any] = {"type": "writers.las", "filename": str(out_path), "compression": "laszip", "minor_version": 4}
    if target is not None:
        writer["a_srs"] = target.to_wkt()
    elif headers and headers[0].horizontal_wkt:
        writer["a_srs"] = headers[0].horizontal_wkt  # heights are now metres: drop a vertical CRS in feet
    stages.append(writer)
    spec = out_path.with_suffix(".json")
    spec.write_text(json.dumps({"pipeline": stages}, indent=2), encoding="utf-8")
    run_cmd(["pdal", "pipeline", str(spec)])
    if not out_path.exists():
        raise RuntimeError(f"Point cloud was not written ({out_path})")
    return read_header(out_path).count


def needs_conversion(header: CloudHeader) -> bool:
    """Whether a file must be converted before gridding in metres."""
    crs = header.crs
    if crs is None:
        return False  # nothing to convert from; a warning is logged by the caller
    return not is_metric(crs) or abs(z_to_metres(header)[0] - 1.0) > 1e-12
