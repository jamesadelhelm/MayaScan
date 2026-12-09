"""Surveys: areas larger than one tile, processed tile by tile on one grid.

The area is cut into square tiles on a single UTM grid. Each tile is
downloaded with an overlap around it, gridded onto the survey's grid, and run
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
from typing import Any, Dict, List, Optional, Sequence, Tuple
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
    _build_terrain,
    _cluster_mounds,
    _export_gis,
    _find_mounds_by_prominence,
    _prepare_run_dir,
)
from mayascan.plots import generate_candidate_panels
from mayascan.pointcloud import build_dtm_from_laz, check_point_cloud_density, pdal_version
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
    bbox: BBox     # WGS84 box enclosing the extent, for the download

    @property
    def name(self) -> str:
        return f"r{self.row:02d}c{self.col:02d}"


@dataclass(frozen=True)
class SurveyPlan:
    epsg: int
    res_m: float
    area: Rect     # the survey grid: the box's UTM envelope, snapped outward to whole cells
    tiles: List[Tile]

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


def plan_survey(
    bbox: BBox, res_m: float = 1.0, tile_m: float = DEFAULT_TILE_M, overlap_m: float = DEFAULT_OVERLAP_M
) -> SurveyPlan:
    """Cut a WGS84 box into tiles on one UTM grid."""
    if tile_m <= 0 or overlap_m < 0:
        raise ValueError("Tile size must be positive and overlap non-negative.")
    epsg = _utm_epsg_from_lonlat(*bbox.center)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    xs, ys = to_utm.transform(*_ring((bbox.min_lon, bbox.min_lat, bbox.max_lon, bbox.max_lat)))

    def snap_down(v: float, step: float) -> float:
        return math.floor(v / step) * step

    def snap_up(v: float, step: float) -> float:
        return math.ceil(v / step) * step

    area = (snap_down(min(xs), res_m), snap_down(min(ys), res_m), snap_up(max(xs), res_m), snap_up(max(ys), res_m))
    tile_m = snap_up(tile_m, res_m)
    overlap_m = snap_up(overlap_m, res_m)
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
            pad = 2.0 * res_m  # so the download also covers the extent's corner cells
            lons, lats = to_ll.transform(*_ring((extent[0] - pad, extent[1] - pad, extent[2] + pad, extent[3] + pad)))
            tile_bbox = BBox(float(min(lons)), float(min(lats)), float(max(lons)), float(max(lats)))
            tiles.append(Tile(r, c, core, extent, tile_bbox))
    return SurveyPlan(epsg, float(res_m), area, tiles)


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


def _process_tile(
    tile: Tile, plan: SurveyPlan, tile_dir: Path, params: Params, request: AreaRequest, try_smrf: bool
) -> Tuple[List[Candidate], Dict[str, Any]]:
    """Download, grid and search one tile. Returns its core candidates in survey pixel coordinates."""
    laz, source = request.fetch()
    density = check_point_cloud_density(laz, params.dtm_resolution_m, ground_only=request.ground_only)
    dtm_path = tile_dir / "dtm.tif"
    build_dtm_from_laz(
        laz_path=laz, out_dtm_tif=dtm_path, tmp_dir=tile_dir / "_tmp", resolution_m=params.dtm_resolution_m,
        try_smrf=try_smrf, smrf_scalar=params.smrf_scalar, smrf_slope=params.smrf_slope,
        smrf_threshold=params.smrf_threshold, smrf_window=params.smrf_window, bounds=tile.extent,
    )
    # A survey tile may be mostly water or outside the survey's data; keep whatever land it has.
    terrain = _build_terrain(dtm_path, tile_dir, params, min_coverage=0.0)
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
    if params.detector != "prominence":
        raise ValueError("Tiled surveys use the prominence detector; the LRM detector's thresholds depend on each tile.")
    out_dir = _prepare_run_dir(runs_dir, run_name, overwrite)
    setup_logging(out_dir)
    configure_runtime_cache_dirs(out_dir)
    t0 = time.perf_counter()
    if params.detect_depressions:
        LOG.warning("Depression detection is not available in tiled surveys; skipping it.")
    plan = plan_survey(bbox, params.dtm_resolution_m, tile_m, overlap_m)
    LOG.info(
        "Survey of %s (%.1f km²): %d tiles of %.0f m with %.0f m overlap, EPSG:%d",
        bbox.as_text(), bbox.area_km2, len(plan.tiles), tile_m, overlap_m, plan.epsg,
    )
    pdal_ver = pdal_version()
    cache = cache_dir or default_cache_dir()
    # One dataset for the whole survey where it reaches, so tiles do not mix surveys at random.
    primary = dataset or choose_dataset(bbox, load_index(cache)).name
    LOG.info("Survey dataset: %s%s", primary, "" if dataset else " (other datasets only where it has no coverage)")
    smrf = bool(try_smrf) and not ground_only  # never reclassify USGS ground points

    candidates: List[Candidate] = []
    records: List[Dict[str, Any]] = []
    for i, tile in enumerate(plan.tiles, start=1):
        LOG.info("Tile %s (%d of %d): %s", tile.name, i, len(plan.tiles), tile.bbox.as_text())
        tile_dir = out_dir / "tiles" / tile.name
        tile_dir.mkdir(parents=True, exist_ok=True)
        request = AreaRequest(tile.bbox, dataset, ground_only=ground_only, cache_dir=cache, epsg=plan.epsg, prefer=primary)
        try:
            kept, record = _process_tile(tile, plan, tile_dir, params, request, smrf)
        except RuntimeError as exc:  # no 3DEP points here (water, a coverage gap); the survey goes on
            LOG.warning("Tile %s skipped: %s", tile.name, exc)
            records.append({"tile": tile.name, "status": "skipped", "core": list(tile.core), "reason": str(exc)})
            continue
        candidates += kept
        records.append(record)
    done = [r for r in records if r["status"] == "ok"]
    if not done:
        raise RuntimeError(f"No tile of {bbox.as_text()} had usable 3DEP data.")

    crs = CRS.from_epsg(plan.epsg)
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

    label = Path(f"3DEP survey {bbox.as_text()}")
    if params.html_report and candidates:
        top = params.report_top_n if cutout_top_n is None else int(cutout_top_n)
        _cutouts(out_dir, run_name, candidates, params, top, plan.res_m)
    if params.html_report:
        write_html_report(
            out_dir=out_dir, run_name=run_name, input_path=label, candidates=candidates, params=params,
            pos_thresh=params.mound_min_prominence_m, min_density=0.0,
        )

    summary = {
        "run_name": run_name,
        "kind": "survey",
        "bbox_wgs84": [bbox.min_lon, bbox.min_lat, bbox.max_lon, bbox.max_lat],
        "bbox_area_km2": round(bbox.area_km2, 3),
        "crs": f"EPSG:{plan.epsg}",
        "clustering_crs": None if clustering_crs is None else clustering_crs.to_string(),
        "grid": {"bounds": list(plan.area), "width": plan.width, "height": plan.height, "res_m": plan.res_m},
        "tile_m": tile_m,
        "overlap_m": overlap_m,
        "tiles": records,
        "candidate_count": len(candidates),
        "pdal_version": pdal_ver,
        "params": asdict(params),
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "run_params.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    update_manifest(runs_dir, run_name, out_dir, label)
    LOG.info(
        "DONE. %d candidates from %d of %d tiles in %.0f s. Output folder: %s",
        len(candidates), len(done), len(plan.tiles), summary["runtime_sec"], out_dir,
    )
    return out_dir
