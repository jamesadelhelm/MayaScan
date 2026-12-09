"""Surveys: areas larger than one tile, processed tile by tile on one grid.

A survey covers either a WGS84 box of USGS 3DEP data or a folder of LAS/LAZ
files. The area is cut into square tiles on one grid: the box's UTM zone, or
the files' own projected CRS. Each tile's points (downloaded, or cropped from
the files it overlaps) are taken with an overlap around it, gridded onto the
survey's grid, and run
through the prominence detector and terrain views. A candidate is kept only
by the tile whose core (the tile without its overlap) contains it, so every
place belongs to exactly one tile. The overlap is wider than the prominence
search window, so candidates near tile edges are measured as if the whole area
were one raster.

The survey then writes one set of outputs for the whole area: candidates
(GeoPackage, GeoJSON, KML, CSV), clusters, an HTML report, and VRT mosaics of
the DTM and terrain views that open as single layers in QGIS or ArcGIS.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import Affine
from rasterio.transform import xy as pix2map_xy
from rasterio.windows import Window

from mayascan.candidate import Candidate
from mayascan.geo import _utm_epsg_from_lonlat
from mayascan.html_report import write_html_report
from mayascan.log import LOG, configure_runtime_cache_dirs, setup_logging
from mayascan.params import Params
from mayascan.pipeline import (
    InputError,
    _build_terrain,
    _cluster_mounds,
    _export_gis,
    _find_mounds_by_prominence,
    _prepare_run_dir,
)
from mayascan.plots import generate_candidate_panels
from mayascan.pointcloud import (
    CloudHeader,
    build_dtm_from_laz,
    check_point_cloud_density,
    extent_in,
    metric_target,
    pdal_version,
    read_header,
    write_metric_points,
    z_to_metres,
)
from mayascan.reports import update_manifest
from mayascan.threedep import AreaRequest, BBox, choose_dataset, default_cache_dir, load_index
from mayascan.views import ViewSettings, write_views

DEFAULT_TILE_M = 2000.0
DEFAULT_OVERLAP_M = 200.0  # wider than the 150 m prominence window
TILE_ABOVE_KM2 = 10.0      # boxes larger than this are surveyed in tiles

Rect = Tuple[float, float, float, float]  # min_x, min_y, max_x, max_y in the survey CRS


@dataclass(frozen=True)
class Tile:
    row: int
    col: int
    core: Rect     # the part of the survey this tile is responsible for
    extent: Rect   # core plus overlap: what is downloaded and gridded
    bbox: Optional[BBox] = None  # WGS84 box enclosing the extent, for 3DEP downloads

    @property
    def name(self) -> str:
        return f"r{self.row:02d}c{self.col:02d}"


@dataclass(frozen=True)
class SurveyPlan:
    crs: CRS
    res_m: float
    area: Rect     # the survey grid: the area's envelope, snapped outward to whole cells
    tiles: List[Tile]

    @property
    def epsg(self) -> Optional[int]:
        return self.crs.to_epsg()

    @property
    def width(self) -> int:
        return int(round((self.area[2] - self.area[0]) / self.res_m))

    @property
    def height(self) -> int:
        return int(round((self.area[3] - self.area[1]) / self.res_m))

    @property
    def transform(self) -> Affine:
        return Affine(self.res_m, 0.0, self.area[0], 0.0, -self.res_m, self.area[3])


def _ring(rect: Rect, n: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Points along the outline of a rectangle, so a reprojected envelope covers its curved edges."""
    x0, y0, x1, y1 = rect
    t = np.linspace(0.0, 1.0, n)
    xs = np.concatenate([x0 + (x1 - x0) * t, np.full(n, x1), x1 - (x1 - x0) * t, np.full(n, x0)])
    ys = np.concatenate([np.full(n, y0), y0 + (y1 - y0) * t, np.full(n, y1), y1 - (y1 - y0) * t])
    return xs, ys


def _snap_down(v: float, step: float) -> float:
    return math.floor(v / step + 1e-9) * step


def _snap_up(v: float, step: float) -> float:
    return math.ceil(v / step - 1e-9) * step


def plan_grid(
    envelope: Rect, crs: CRS, res_m: float, tile_m: float, overlap_m: float, with_lonlat: bool = False
) -> SurveyPlan:
    """Cut an envelope in a projected CRS into tiles on one grid of ``res_m`` cells."""
    if tile_m <= 0 or overlap_m < 0:
        raise ValueError("Tile size must be positive and overlap non-negative.")
    area = (_snap_down(envelope[0], res_m), _snap_down(envelope[1], res_m),
            _snap_up(envelope[2], res_m), _snap_up(envelope[3], res_m))
    tile_m = _snap_up(tile_m, res_m)
    overlap_m = _snap_up(overlap_m, res_m)
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True) if with_lonlat else None
    n_cols = max(1, math.ceil((area[2] - area[0]) / tile_m - 1e-9))
    n_rows = max(1, math.ceil((area[3] - area[1]) / tile_m - 1e-9))
    tiles = []
    for r in range(n_rows):  # row 0 is the northern edge, like raster rows
        top = area[3] - r * tile_m
        bottom = max(area[1], top - tile_m)
        for c in range(n_cols):
            left = area[0] + c * tile_m
            right = min(area[2], left + tile_m)
            core = (left, bottom, right, top)
            extent = (left - overlap_m, bottom - overlap_m, right + overlap_m, top + overlap_m)
            tile_bbox = None
            if to_ll is not None:
                pad = 2.0 * res_m  # so the download also covers the extent's corner cells
                lons, lats = to_ll.transform(*_ring((extent[0] - pad, extent[1] - pad, extent[2] + pad, extent[3] + pad)))
                tile_bbox = BBox(float(min(lons)), float(min(lats)), float(max(lons)), float(max(lats)))
            tiles.append(Tile(r, c, core, extent, tile_bbox))
    return SurveyPlan(crs, float(res_m), area, tiles)


def plan_survey(
    bbox: BBox, res_m: float = 1.0, tile_m: float = DEFAULT_TILE_M, overlap_m: float = DEFAULT_OVERLAP_M
) -> SurveyPlan:
    """Cut a WGS84 box into tiles on one UTM grid."""
    crs = CRS.from_epsg(_utm_epsg_from_lonlat(*bbox.center))
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = to_utm.transform(*_ring((bbox.min_lon, bbox.min_lat, bbox.max_lon, bbox.max_lat)))
    return plan_grid((min(xs), min(ys), max(xs), max(ys)), crs, res_m, tile_m, overlap_m, with_lonlat=True)


@dataclass(frozen=True)
class PointFile:
    header: CloudHeader
    extent: Rect  # in the survey CRS

    @property
    def path(self) -> Path:
        return self.header.path

    @property
    def points(self) -> int:
        return self.header.count


@dataclass(frozen=True)
class FolderScan:
    files: List[PointFile]
    crs: CRS                 # the survey grid's CRS: the files' own, or a UTM zone they are converted to
    reproject: bool          # points are reprojected from the files' CRSs to ``crs``
    notes: List[str]         # unit and CRS conversions, for the log and run_params.json


def find_point_clouds(folder: Path) -> List[Path]:
    """LAS/LAZ files in a folder and its subfolders, in a stable order."""
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in (".las", ".laz"))


def scan_point_clouds(paths: Sequence[Path]) -> FolderScan:
    """Read every file's header and choose the survey CRS.

    Files that share one projected CRS in metres are gridded in it. Otherwise (feet,
    degrees, or a mix of CRSs) every file is reprojected to the UTM zone of the data's
    center. Heights in feet are converted to metres either way.
    """
    if not paths:
        raise InputError("No .las or .laz files found.")
    headers = []
    for path in paths:
        h = read_header(path)
        if not h.horizontal_wkt:
            raise InputError(f"{path.name} has no coordinate system in its header. Assign one, e.g. with "
                             "pdal translate in.laz out.laz --writers.las.a_srs EPSG:xxxx.")
        if h.count > 0:
            headers.append(h)
    if not headers:
        raise InputError("None of the files contains points.")
    target = metric_target(headers)
    crs = target if target is not None else headers[0].crs
    assert crs is not None
    notes: List[str] = []
    if target is not None:
        names = sorted({h.crs.name for h in headers if h.crs is not None})
        notes.append(f"Reprojecting from {', '.join(names)} to {target.name} (metres).")
    for h in headers:
        factor, why = z_to_metres(h)
        if abs(factor - 1.0) > 1e-12:
            notes.append(f"{h.path.name}: heights × {factor:.10g} to metres ({why}).")
    files = [PointFile(h, extent_in(h, target)) for h in headers]
    return FolderScan(files, crs, target is not None, notes)


def plan_folder(
    files: Sequence[PointFile], crs: CRS, res_m: float = 1.0,
    tile_m: float = DEFAULT_TILE_M, overlap_m: float = DEFAULT_OVERLAP_M,
) -> SurveyPlan:
    """Tiles over the union of the files' extents, in the survey CRS."""
    envelope = (min(f.extent[0] for f in files), min(f.extent[1] for f in files),
                max(f.extent[2] for f in files), max(f.extent[3] for f in files))
    return plan_grid(envelope, crs, res_m, tile_m, overlap_m)


def _overlaps(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def in_rect(x: float, y: float, rect: Rect) -> bool:
    """Half-open test, so neighbouring cores never both claim a point on their shared edge."""
    return rect[0] <= x < rect[2] and rect[1] <= y < rect[3]


def _shift(c: Candidate, d_row: int, d_col: int) -> None:
    """Move a candidate from tile pixel coordinates to survey pixel coordinates."""
    c.px_x += d_col
    c.px_y += d_row
    c.bbox_px_x0 += d_col
    c.bbox_px_x1 += d_col
    c.bbox_px_y0 += d_row
    c.bbox_px_y1 += d_row
    if c.footprint_rc:
        c.footprint_rc = [(r + d_row, k + d_col) for r, k in c.footprint_rc]


def write_vrt(path: Path, plan: SurveyPlan, sources: Sequence[Tuple[Path, Tile]], crs_wkt: str) -> Optional[Path]:
    """A GDAL VRT mosaic of per-tile rasters on the survey grid, each cropped to its tile's core."""
    present = [(p, t) for p, t in sources if p.exists()]
    if not present:
        return None
    with rasterio.open(present[0][0]) as ds:
        dtype = {"float32": "Float32", "float64": "Float64", "uint8": "Byte", "int32": "Int32"}.get(ds.dtypes[0], "Float32")
        nodata = ds.nodata
    res = plan.res_m
    gt = ", ".join(repr(float(v)) for v in (plan.area[0], res, 0.0, plan.area[3], 0.0, -res))
    parts = [
        f'<VRTDataset rasterXSize="{plan.width}" rasterYSize="{plan.height}">',
        f"  <SRS>{escape(crs_wkt)}</SRS>",
        f"  <GeoTransform>{gt}</GeoTransform>",
        f'  <VRTRasterBand dataType="{dtype}" band="1">',
    ]
    if nodata is not None:
        parts.append(f"    <NoDataValue>{nodata!r}</NoDataValue>")
    for src, tile in present:
        with rasterio.open(src) as ds:
            src_w, src_h, t = ds.width, ds.height, ds.transform
        core = tile.core
        sx, sy = int(round((core[0] - t.c) / res)), int(round((t.f - core[3]) / res))
        w, h = int(round((core[2] - core[0]) / res)), int(round((core[3] - core[1]) / res))
        dx, dy = int(round((core[0] - plan.area[0]) / res)), int(round((plan.area[3] - core[3]) / res))
        rel = escape(os.path.relpath(Path(src).resolve(), path.parent.resolve()))
        parts += [
            "    <ComplexSource>",
            f'      <SourceFilename relativeToVRT="1">{rel}</SourceFilename>',
            "      <SourceBand>1</SourceBand>",
            f'      <SourceProperties RasterXSize="{src_w}" RasterYSize="{src_h}" DataType="{dtype}"/>',
            f'      <SrcRect xOff="{sx}" yOff="{sy}" xSize="{w}" ySize="{h}"/>',
            f'      <DstRect xOff="{dx}" yOff="{dy}" xSize="{w}" ySize="{h}"/>',
            *([f"      <NODATA>{nodata!r}</NODATA>"] if nodata is not None else []),
            "    </ComplexSource>",
        ]
    parts += ["  </VRTRasterBand>", "</VRTDataset>", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


# Gives a tile's points as (LAZ path, description); raises RuntimeError when the tile has none.
PointSource = Callable[[Tile, Path], Tuple[Path, str]]


def _process_tile(
    tile: Tile, plan: SurveyPlan, tile_dir: Path, params: Params, points: PointSource, ground_only: bool, try_smrf: bool
) -> Tuple[List[Candidate], Dict[str, Any]]:
    """Grid and search one tile. Returns its core candidates in survey pixel coordinates."""
    laz, source = points(tile, tile_dir)
    density = check_point_cloud_density(laz, params.dtm_resolution_m, ground_only=ground_only)
    dtm_path = tile_dir / "dtm.tif"
    build_dtm_from_laz(
        laz_path=laz, out_dtm_tif=dtm_path, tmp_dir=tile_dir / "_tmp", resolution_m=params.dtm_resolution_m,
        try_smrf=try_smrf, smrf_scalar=params.smrf_scalar, smrf_slope=params.smrf_slope,
        smrf_threshold=params.smrf_threshold, smrf_window=params.smrf_window, bounds=tile.extent,
    )
    if tile_dir.resolve() in laz.resolve().parents:  # a crop made for this tile, not a cached download
        laz.unlink(missing_ok=True)
    # A survey tile may be mostly water or outside the survey's data; keep whatever land it has.
    terrain = _build_terrain(dtm_path, tile_dir, params, min_coverage=0.0, warn_coverage=0.0)
    if params.terrain_views:
        write_views(
            terrain.dtm, float(terrain.res_m), terrain.profile, tile_dir / "views",
            ViewSettings(directions=params.view_directions, radius_m=params.view_radius_m),
        )
    to_ll = Transformer.from_crs(CRS.from_user_input(terrain.profile["crs"]), "EPSG:4326", always_xy=True)
    det = _find_mounds_by_prominence(terrain, tile_dir, to_ll, params)

    t = terrain.transform
    d_col = int(round((t.c - plan.area[0]) / plan.res_m))
    d_row = int(round((plan.area[3] - t.f) / plan.res_m))
    kept = []
    for c in det.candidates:
        if in_rect(*pix2map_xy(t, c.px_y, c.px_x), tile.core):
            _shift(c, d_row, d_col)
            kept.append(c)
    record = {
        "tile": tile.name,
        "status": "ok",
        "core": list(tile.core),
        "candidates": len(kept),
        "dtm_coverage": round(float(terrain.coverage), 4),
        "point_density_per_m2": density,
        "height_normalized": bool(terrain.height_normalized),
        "source": source,
    }
    LOG.info("Tile %s: %d candidates in its core (%d in the tile with overlap)", tile.name, len(kept), len(det.candidates))
    return kept, record


def _read_window(path: Path, row: int, col: int, half: int) -> Tuple[np.ndarray, int, int]:
    """A square window of a mosaic, NaN where there is no data; returns it with its top-left offset."""
    with rasterio.open(path) as ds:
        r0, c0 = max(0, row - half), max(0, col - half)
        r1, c1 = min(ds.height, row + half), min(ds.width, col + half)
        a = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), masked=True).astype(np.float32).filled(np.nan)
    return a, r0, c0


def _cutouts(out_dir: Path, run_name: str, candidates: List[Candidate], params: Params, top_n: int, res_m: float) -> None:
    """HTML cutouts for the top candidates, read from the DTM and LRM mosaics."""
    dtm_vrt, lrm_vrt = out_dir / "dtm.vrt", out_dir / "lrm.vrt"
    half = int(round(params.cutout_size_m / res_m / 2.0)) + 2
    for c in sorted(candidates, key=lambda c: c.score, reverse=True)[: max(0, top_n)]:
        row, col = int(round(c.px_y)), int(round(c.px_x))
        dtm, r0, c0 = _read_window(dtm_vrt, row, col, half)
        lrm, _, _ = _read_window(lrm_vrt, row, col, half)
        local = replace(c, px_x=c.px_x - c0, px_y=c.px_y - r0)
        generate_candidate_panels(out_dir, run_name, dtm, lrm, params, [local], top_n=1, res_m=res_m)
        c.img_relpath = local.img_relpath


def _start(
    runs_dir: Path, run_name: str, overwrite: bool, params: Params, inputs: Sequence[Path] = ()
) -> Tuple[Path, float]:
    if params.detector != "prominence":
        raise ValueError("Tiled surveys use the prominence detector; the LRM detector's thresholds depend on each tile.")
    out_dir = _prepare_run_dir(runs_dir, run_name, overwrite, inputs)
    setup_logging(out_dir)
    configure_runtime_cache_dirs(out_dir)
    if params.detect_depressions:
        LOG.warning("Depression detection is not available in tiled surveys; skipping it.")
    return out_dir, time.perf_counter()


def _survey_tiles(
    out_dir: Path,
    t0: float,
    plan: SurveyPlan,
    params: Params,
    runs_dir: Path,
    run_name: str,
    points: PointSource,
    ground_only: bool,
    try_smrf: bool,
    label: str,
    summary_extra: Dict[str, Any],
    cutout_top_n: Optional[int],
) -> Path:
    """Process every tile of a plan, then write the merged outputs."""
    pdal_ver = pdal_version()
    candidates: List[Candidate] = []
    records: List[Dict[str, Any]] = []
    for i, tile in enumerate(plan.tiles, start=1):
        LOG.info("Tile %s (%d of %d)%s", tile.name, i, len(plan.tiles), f": {tile.bbox.as_text()}" if tile.bbox else "")
        tile_dir = out_dir / "tiles" / tile.name
        tile_dir.mkdir(parents=True, exist_ok=True)
        try:
            kept, record = _process_tile(tile, plan, tile_dir, params, points, ground_only, try_smrf)
        except RuntimeError as exc:  # no points here (water, a coverage gap); the survey goes on
            LOG.warning("Tile %s skipped: %s", tile.name, exc)
            records.append({"tile": tile.name, "status": "skipped", "core": list(tile.core), "reason": str(exc)})
            continue
        candidates += kept
        records.append(record)
    done = [r for r in records if r["status"] == "ok"]
    if not done:
        raise RuntimeError(f"No tile of {label} had usable points.")

    crs = plan.crs
    for name in ("dtm", "lrm", "mound_density"):
        write_vrt(out_dir / f"{name}.vrt", plan, [(out_dir / "tiles" / t.name / f"{name}.tif", t) for t in plan.tiles], crs.to_wkt())
    first_views = out_dir / "tiles" / done[0]["tile"] / "views"
    for view in sorted(first_views.glob("*.tif")) if first_views.exists() else []:
        write_vrt(out_dir / "views" / f"{view.stem}.vrt", plan,
                  [(out_dir / "tiles" / t.name / "views" / view.name, t) for t in plan.tiles], crs.to_wkt())

    candidates.sort(key=lambda c: c.score, reverse=True)
    for i, c in enumerate(candidates, start=1):
        c.cand_id = i
    grid = SimpleNamespace(transform=plan.transform)
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    clustering_crs = _cluster_mounds(candidates, grid, crs, params)  # type: ignore[arg-type]
    _export_gis(candidates, grid, to_ll, out_dir, params)  # type: ignore[arg-type]

    if params.html_report and candidates:
        top = params.report_top_n if cutout_top_n is None else int(cutout_top_n)
        _cutouts(out_dir, run_name, candidates, params, top, plan.res_m)
    if params.html_report:
        write_html_report(
            out_dir=out_dir, run_name=run_name, input_path=Path(label), candidates=candidates, params=params,
            pos_thresh=params.mound_min_prominence_m, min_density=0.0,
        )

    summary = {
        "run_name": run_name,
        "kind": "survey",
        **summary_extra,
        "crs": crs.to_string() if crs.to_epsg() else crs.to_wkt(),
        "clustering_crs": None if clustering_crs is None else clustering_crs.to_string(),
        "grid": {"bounds": list(plan.area), "width": plan.width, "height": plan.height, "res_m": plan.res_m},
        "tiles": records,
        "candidate_count": len(candidates),
        "pdal_version": pdal_ver,
        "params": asdict(params),
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "run_params.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    update_manifest(runs_dir, run_name, out_dir, Path(label))
    LOG.info(
        "DONE. %d candidates from %d of %d tiles in %.0f s. Output folder: %s",
        len(candidates), len(done), len(plan.tiles), summary["runtime_sec"], out_dir,
    )
    return out_dir


def run_survey(
    params: Params,
    bbox: BBox,
    runs_dir: Path,
    run_name: str,
    overwrite: bool = False,
    dataset: Optional[str] = None,
    ground_only: bool = True,
    try_smrf: bool = False,
    cache_dir: Optional[Path] = None,
    tile_m: float = DEFAULT_TILE_M,
    overlap_m: float = DEFAULT_OVERLAP_M,
    cutout_top_n: Optional[int] = None,
) -> Path:
    """Run a tiled survey of a 3DEP box and return the run directory."""
    out_dir, t0 = _start(runs_dir, run_name, overwrite, params)
    plan = plan_survey(bbox, params.dtm_resolution_m, tile_m, overlap_m)
    LOG.info(
        "Survey of %s (%.1f km²): %d tiles of %.0f m with %.0f m overlap, EPSG:%d",
        bbox.as_text(), bbox.area_km2, len(plan.tiles), tile_m, overlap_m, plan.epsg,
    )
    cache = cache_dir or default_cache_dir()
    # One dataset for the whole survey where it reaches, so tiles do not mix surveys at random.
    primary = dataset or choose_dataset(bbox, load_index(cache)).name
    LOG.info("Survey dataset: %s%s", primary, "" if dataset else " (other datasets only where it has no coverage)")

    def download(tile: Tile, tile_dir: Path) -> Tuple[Path, str]:
        assert tile.bbox is not None
        request = AreaRequest(tile.bbox, dataset, ground_only=ground_only, cache_dir=cache, epsg=plan.epsg, prefer=primary)
        return request.fetch()

    return _survey_tiles(
        out_dir, t0, plan, params, runs_dir, run_name, download,
        ground_only=ground_only,
        try_smrf=bool(try_smrf) and not ground_only,  # never reclassify USGS ground points
        label=f"3DEP survey {bbox.as_text()}",
        summary_extra={
            "bbox_wgs84": [bbox.min_lon, bbox.min_lat, bbox.max_lon, bbox.max_lat],
            "bbox_area_km2": round(bbox.area_km2, 3),
            "tile_m": tile_m,
            "overlap_m": overlap_m,
        },
        cutout_top_n=cutout_top_n,
    )


def run_folder_survey(
    params: Params,
    folder: Path,
    runs_dir: Path,
    run_name: str,
    overwrite: bool = False,
    try_smrf: bool = False,
    tile_m: float = DEFAULT_TILE_M,
    overlap_m: float = DEFAULT_OVERLAP_M,
    cutout_top_n: Optional[int] = None,
) -> Path:
    """Run a tiled survey of a folder of LAS/LAZ files, converted to metres where needed."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Not a folder: {folder}")
    folder = folder.resolve()
    run_dir = (Path(runs_dir) / run_name).resolve()
    if folder == run_dir or run_dir in folder.parents:
        raise InputError(f"The run folder {run_dir} would contain the input {folder}; use another --name or --runs-dir.")
    if folder in run_dir.parents:  # a later survey of the folder would read this run's files
        raise InputError(f"The run folder {run_dir} is inside the input folder; use another --runs-dir.")
    scan = scan_point_clouds(find_point_clouds(folder))  # fails before a run folder is made
    files, crs = scan.files, scan.crs
    out_dir, t0 = _start(runs_dir, run_name, overwrite, params, [folder])
    for note in scan.notes:
        LOG.info(note)
    if len(scan.notes) > 6:
        LOG.info("(%d unit and CRS notes in all; every file is listed in run_params.json)", len(scan.notes))
    plan = plan_folder(files, crs, params.dtm_resolution_m, tile_m, overlap_m)
    area_km2 = (plan.area[2] - plan.area[0]) * (plan.area[3] - plan.area[1]) / 1e6
    LOG.info(
        "Survey of %d files in %s (%.1f km² envelope, %s): %d tiles of %.0f m with %.0f m overlap",
        len(files), folder, area_km2, crs.name, len(plan.tiles), tile_m, overlap_m,
    )

    def crop(tile: Tile, tile_dir: Path) -> Tuple[Path, str]:
        overlapping = [f for f in files if _overlaps(f.extent, tile.extent)]
        if not overlapping:
            raise RuntimeError("no input file overlaps this tile")
        laz = tile_dir / "_tmp" / "points.laz"
        count = write_metric_points(
            [f.header for f in overlapping], laz, target=crs if scan.reproject else None, rect=tile.extent
        )
        if count == 0:
            raise RuntimeError("no points inside this tile")
        names = ", ".join(f.path.name for f in overlapping[:5]) + (" …" if len(overlapping) > 5 else "")
        LOG.info("Tile %s: %d points from %s", tile.name, count, names)
        return laz, names

    return _survey_tiles(
        out_dir, t0, plan, params, runs_dir, run_name, crop,
        ground_only=False,
        try_smrf=bool(try_smrf),
        label=str(folder),
        summary_extra={
            "input_folder": str(folder),
            "input_files": [
                {"file": str(f.path.relative_to(folder)), "points": f.points, "extent": list(f.extent),
                 "crs": f.header.crs.name if f.header.crs else None, "z_to_metres": z_to_metres(f.header)[0]}
                for f in files
            ],
            "conversions": scan.notes,
            "envelope_area_km2": round(area_km2, 3),
            "tile_m": tile_m,
            "overlap_m": overlap_m,
        },
        cutout_top_n=cutout_top_n,
    )
