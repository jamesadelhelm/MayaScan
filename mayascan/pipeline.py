"""Pipeline stages, from point cloud to reports."""
from __future__ import annotations

import json
import math
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from pyproj import CRS, Transformer
from rasterio.transform import xy as pix2map_xy

from mayascan.argtypes import ensure_path_within
from mayascan.candidate import Candidate
from mayascan.clustering import (
    assign_cluster_core_distances,
    cluster_candidates_meters,
    dedupe_candidates_by_spacing,
)
from mayascan.dtm_input import RasterScan, is_raster, scan_rasters, snapped_area, write_dtm
from mayascan.errors import InputError
from mayascan.exports import (
    LIKENESS_FEATURES_FILE,
    write_candidates_gpkg,
    write_clusters_csv,
    write_csv,
    write_geojson,
    write_kml,
    write_likeness_features,
    write_regions_geojson,
)
from mayascan.geo import check_utm_zone_boundary, project_points_to_meters
from mayascan.html_report import write_html_report
from mayascan.log import LOG, configure_runtime_cache_dirs, setup_logging
from mayascan.mounds import Mound, MoundSettings, detect_mounds, rank_height
from mayascan.params import Params
from mayascan.plots import generate_candidate_panels, make_plots
from mayascan.pointcloud import (
    build_dtm_from_laz,
    check_point_cloud_density,
    foreign_format,
    metric_target,
    needs_conversion,
    pdal_version,
    read_header,
    write_metric_points,
    z_to_metres,
)
from mayascan.qgis_project import try_write_qgis_project
from mayascan.regions import build_density_from_regions, detect_candidates
from mayascan.reports import update_manifest, write_report_md, write_report_pdf, write_run_params_json
from mayascan.scoring import (
    candidate_from_region,
    depression_score,
    in_edge_buffer,
    mound_score,
    passes_position_filters,
    passes_shape_filters,
)
from mayascan.terrain import (
    build_multiscale_lrm,
    check_dtm_coverage,
    compute_slope_degrees,
    compute_tpi,
    load_raster,
    looks_height_normalized,
    res_m_from_profile,
    write_float_geotiff,
)
from mayascan.threedep import AreaRequest
from mayascan.validation import chance_hit_rate, load_known_sites, validate_candidates, write_validation_json
from mayascan.views import ViewSettings, write_views


@dataclass
class Terrain:
    """DTM and the rasters derived from it."""

    dtm: np.ndarray
    profile: Dict[str, Any]
    res_m: float
    coverage: float
    height_normalized: bool
    slope_deg: np.ndarray
    tpi: np.ndarray
    lrm: np.ndarray

    @property
    def transform(self) -> Any:
        return self.profile["transform"]


@dataclass
class Detections:
    """Candidates plus the thresholds and drop counts that produced them."""

    candidates: List[Candidate]
    density: np.ndarray
    pos_thresh: float
    min_density: float
    next_id: int
    dropped: Dict[str, int] = field(default_factory=dict)


def _warn(msg: str) -> None:
    LOG.warning(msg)
    print(f"WARNING: {msg}", file=sys.stderr)


@contextmanager
def _timed(metrics: Dict[str, float], key: str) -> Iterator[None]:
    t0 = time.perf_counter()
    yield
    metrics[key] = float(time.perf_counter() - t0)


def _prepare_run_dir(
    runs_dir: Path, run_name: str, overwrite: bool, inputs: Sequence[Path] = (), keep_existing: bool = False
) -> Path:
    out_dir = (runs_dir / run_name).resolve()
    ensure_path_within(runs_dir, out_dir)
    for path in inputs:  # never delete or write over the data being scanned
        path = Path(path).resolve()
        if path == out_dir or out_dir in path.parents:
            raise InputError(f"The run folder {out_dir} would contain the input {path}; use another --name or --runs-dir.")
    if out_dir.exists() and keep_existing:  # resuming: finished work in the folder is reused
        return out_dir
    if out_dir.exists():
        if not overwrite:
            raise RuntimeError(
                f"Run dir already exists: {out_dir}\n"
                f"Use --overwrite if you want to delete/recreate it."
            )
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _conversion_record(path: Path) -> Dict[str, Any]:
    header = read_header(path)
    factor, why = z_to_metres(header)
    return {"crs": header.crs.name if header.crs else None, "z_to_metres": factor, "z_unit_source": why}


def _convert_to_metres(input_path: Path, tmp_dir: Path) -> Optional[Path]:
    """A copy of the input in metres (UTM, heights in metres) when its CRS or heights are not; else None."""
    try:
        header = read_header(input_path)
    except RuntimeError:
        return None  # unreadable headers fail later with PDAL's own message
    if header.crs is None:
        LOG.warning("%s has no coordinate system; assuming coordinates and heights are in metres.", input_path.name)
        return None
    if not needs_conversion(header):
        return None
    target = metric_target([header])
    factor, why = z_to_metres(header)
    LOG.info(
        "Converting %s from %s to %s, heights × %.10g to metres (%s)",
        input_path.name, header.crs.name, target.name if target else "the same CRS", factor, why,
    )
    out = tmp_dir / "input_in_metres.laz"
    write_metric_points([header], out, target=target)
    return out


def _build_terrain(
    dtm_path: Path, out_dir: Path, params: Params, min_coverage: float = 0.05, warn_coverage: float = 0.70
) -> Terrain:
    dtm, profile = load_raster(dtm_path)
    res_m = res_m_from_profile(profile)

    valid_pix, total_pix, coverage = check_dtm_coverage(dtm)
    LOG.info("DTM coverage: %d / %d valid pixels (%.1f%%)", valid_pix, total_pix, coverage * 100.0)
    if coverage < min_coverage or valid_pix == 0:
        raise RuntimeError(
            f"DTM has only {coverage * 100:.1f}% valid pixels — ground classification likely "
            "failed or the tile has too few ground returns. "
            "Try --try-smrf, inspect the point cloud, or check that the input has Class 2 returns."
        )
    if coverage < warn_coverage:
        _warn(
            f"DTM coverage is low ({coverage * 100:.1f}% valid pixels). "
            "Results may be unreliable in data-sparse areas."
        )

    height_normalized = looks_height_normalized(dtm)
    if height_normalized:
        _warn(
            "Ground surface is ~0 m with almost no relief. This input looks "
            "height-normalized (Z = height above ground), which contains no "
            "topography; candidates would be normalization residuals. Use a "
            "point cloud with true elevations, or ignore this if the area really "
            "is flat ground at sea level."
        )

    slope_deg = compute_slope_degrees(dtm, res_m=float(res_m))
    tpi = compute_tpi(dtm, radius_m=float(params.tpi_radius_m), res_m=float(res_m))
    tpi_path = out_dir / "tpi.tif"
    write_float_geotiff(tpi_path, tpi, profile, nodata=float("nan"))
    LOG.info("TPI written: %s  (radius=%.0f m)", tpi_path, params.tpi_radius_m)
    lrm = build_multiscale_lrm(dtm, params)
    lrm_path = out_dir / "lrm.tif"
    write_float_geotiff(lrm_path, lrm, profile, nodata=float("nan"))

    return Terrain(dtm, profile, res_m, coverage, height_normalized, slope_deg, tpi, lrm)


def _edge_buffer_pix(params: Params, res_m: float) -> int:
    return int(math.ceil(max(0.0, float(params.edge_buffer_m)) / max(1e-9, float(res_m))))


def _region_lonlat(region: Dict[str, Any], terrain: Terrain, to_lonlat: Transformer) -> Tuple[float, float]:
    x_map, y_map = pix2map_xy(terrain.transform, region["cy"], region["cx"])
    return to_lonlat.transform(x_map, y_map)


def _find_mounds(
    terrain: Terrain,
    regions: List[Dict[str, Any]],
    density: np.ndarray,
    pos_thresh: float,
    min_density: float,
    dropped_consensus: int,
    src_crs: CRS,
    to_lonlat: Transformer,
    params: Params,
) -> Detections:
    dropped = {"edge": 0, "consensus": dropped_consensus, "density": 0, "post": 0, "spacing": 0}
    edge_pix = _edge_buffer_pix(params, terrain.res_m)
    candidates: List[Candidate] = []

    for region in regions:
        if in_edge_buffer(region, edge_pix, density.shape):
            dropped["edge"] += 1
            continue
        dens = float(region.get("density_mean", np.nan))
        if not np.isfinite(dens) or dens < float(min_density):
            dropped["density"] += 1
            continue
        if not (passes_shape_filters(region, params) and passes_position_filters(region, terrain.tpi, params)):
            dropped["post"] += 1
            continue
        lon, lat = _region_lonlat(region, terrain, to_lonlat)
        candidates.append(
            candidate_from_region(region, len(candidates) + 1, mound_score(region, params), lon, lat)
        )

    next_id = len(candidates) + 1
    if candidates and params.min_candidate_spacing_m > 0:
        candidates, dropped["spacing"] = dedupe_candidates_by_spacing(
            candidates=candidates,
            src_crs=src_crs,
            dtm_transform=terrain.transform,
            min_spacing_m=float(params.min_candidate_spacing_m),
        )
        for i, c in enumerate(candidates, start=1):
            c.cand_id = i

    LOG.info("Dropped by edge buffer (%.1f m): %d", params.edge_buffer_m, dropped["edge"])
    LOG.info("Dropped by consensus support: %d", dropped["consensus"])
    LOG.info("Dropped by density (region mean < min_density): %d", dropped["density"])
    LOG.info("Dropped by post-filters: %d", dropped["post"])
    LOG.info("Dropped by spacing de-dup (%.1f m): %d", params.min_candidate_spacing_m, dropped["spacing"])
    LOG.info("Kept candidates after density + post-filters: %d", len(candidates))
    return Detections(candidates, density, pos_thresh, min_density, next_id, dropped)


def _find_mounds_by_lrm(
    terrain: Terrain, out_dir: Path, src_crs: CRS, to_lonlat: Transformer, params: Params
) -> Detections:
    LOG.info(
        "Consensus config: enabled=%s | percentiles=%s | min_support=%d | radius=%.1fm",
        str(params.consensus_enabled),
        ",".join(f"{p:g}" for p in params.consensus_percentiles),
        int(params.consensus_min_support),
        float(params.consensus_match_radius_m),
    )
    regions, density, pos_thresh, min_density, diag = detect_candidates(
        lrm=terrain.lrm,
        dtm_slope_deg=terrain.slope_deg,
        profile=terrain.profile,
        params=params,
        out_density_tif=out_dir / "mound_density.tif",
    )
    return _find_mounds(
        terrain, regions, density, pos_thresh, min_density,
        int(diag.get("consensus_dropped", 0)), src_crs, to_lonlat, params,
    )


def _candidate_from_mound(
    m: Mound, cand_id: int, density: np.ndarray, terrain: Terrain, to_lonlat: Transformer, shape_ranking: bool = False,
    ridge_demotion: bool = True, points: Optional[np.ndarray] = None, steep_demotion: bool = True,
    likeness: bool = True,
) -> Candidate:
    res = float(terrain.res_m)
    regularity = m.regularity(res)
    shape = m.shape_metrics(res)
    x0, y0, x1, y1 = shape["bbox"]
    area_px = max(1.0, m.area_m2 / (res * res))
    # A candidate is placed at its highest point, not its footprint's centroid: on a mound they coincide,
    # and on a hill or ridge end carrying a cairn or barrow the highest point is the monument.
    x_map, y_map = pix2map_xy(terrain.transform, float(m.peak_row), float(m.peak_col))
    lon, lat = to_lonlat.transform(x_map, y_map)
    return Candidate(
        cand_id=cand_id,
        px_x=float(m.peak_col),
        px_y=float(m.peak_row),
        peak_relief_m=m.prominence_m,
        mean_relief_m=m.dome_m,
        area_m2=m.area_m2,
        density=float(density[m.peak_row, m.peak_col]),
        extent=shape["extent"],
        aspect=m.elongation,
        consensus_support=1,
        prominence_m=m.prominence_m,
        compactness=shape["compactness"],
        solidity=shape["solidity"],
        peak_offset_ratio=math.hypot(m.peak_row - m.row, m.peak_col - m.col) / math.sqrt(area_px),
        width_m=shape["width_m"],
        height_m=shape["height_m"],
        score=rank_height(m, ridge_demotion, steep_demotion, likeness) * (regularity if shape_ranking else 1.0),
        lon=float(lon),
        lat=float(lat),
        bbox_px_x0=x0,
        bbox_px_y0=y0,
        bbox_px_x1=x1,
        bbox_px_y1=y1,
        dome_m=m.dome_m,
        dome_radius_m=m.dome_radius_m,
        detected_by=m.source,
        footprint_rc=m.footprint_ring(),
        relief_m=m.score_m,
        regularity=regularity,
        retention=m.retention,
        through_ridge=m.through_ridge,
        flank_slope=m.flank_slope,
        likeness=m.likeness,
        likeness_features=m.features,
        rank_height_m=rank_height(m, ridge_demotion, steep_demotion, likeness=False),
        linear_m=m.linear_m if m.source == "linear" else None,
        crest_length_m=m.crest_length_m if m.source == "linear" else None,
        point_density=None if points is None else round(float(points[m.peak_row, m.peak_col]), 2),
    )


POINT_DENSITY_TIF = "point_density.tif"  # points per m² around each cell, written when the DTM is built from points


def _read_point_density(path: Path, shape: Tuple[int, ...]) -> Optional[np.ndarray]:
    """The run's point density raster, if it was written for this grid."""
    if not path.exists():
        return None
    import rasterio

    with rasterio.open(path) as src:
        a = src.read(1)
    return a if a.shape == shape else None


def mound_settings(params: Params) -> MoundSettings:
    """The prominence detector's settings for these run parameters."""
    return MoundSettings(
        min_prominence_m=float(params.mound_min_prominence_m),
        min_dome_fit=float(params.mound_dome_fit),
        min_linear_fit=float(params.mound_linear_fit),
        edge_buffer_m=float(params.edge_buffer_m),
        min_retention=float(params.mound_min_retention),
    )


def _find_mounds_by_prominence(
    terrain: Terrain, out_dir: Path, to_lonlat: Transformer, params: Params
) -> Detections:
    settings = mound_settings(params)
    mounds = detect_mounds(terrain.dtm, float(terrain.res_m), settings)
    LOG.info(
        "Prominence detector: %d candidates scoring >= %.2f m (%d found only by the dome fit, %d as linear mounds)",
        len(mounds), settings.min_prominence_m, sum(m.source == "dome" for m in mounds),
        sum(m.source == "linear" for m in mounds),
    )

    footprints = np.zeros(terrain.dtm.shape, dtype=np.int32)
    for i, m in enumerate(mounds, start=1):
        if m.footprint is not None:
            r0, c0 = m.footprint_origin
            fh, fw = m.footprint.shape
            footprints[r0:r0 + fh, c0:c0 + fw][m.footprint] = i
    density = build_density_from_regions(
        footprints, list(range(1, len(mounds) + 1)), terrain.profile, params, out_dir / "mound_density.tif"
    )
    points = _read_point_density(out_dir / POINT_DENSITY_TIF, terrain.dtm.shape)
    candidates = [
        _candidate_from_mound(m, i, density, terrain, to_lonlat, bool(params.mound_shape_ranking),
                              bool(params.mound_ridge_demotion), points, bool(params.mound_steep_demotion),
                              bool(params.mound_likeness_ranking))
        for i, m in enumerate(mounds, start=1)
    ]
    candidates.sort(key=lambda c: -c.score)  # stable: equal scores keep relief order
    # The default output is everything at least min_prominence_m high; the score only orders it.
    for i, c in enumerate(candidates, start=1):
        c.cand_id = i
    dropped = {"edge": 0, "consensus": 0, "density": 0, "post": 0, "spacing": 0}
    return Detections(candidates, density, settings.min_prominence_m, 0.0, len(candidates) + 1, dropped)


def _find_depressions(
    terrain: Terrain, out_dir: Path, first_id: int, to_lonlat: Transformer, params: Params
) -> List[Candidate]:
    """Second pass on the inverted LRM: aguadas, plazas, quarries."""
    LOG.info("Step 2b: Depression detection pass (inverted LRM)")
    neg_lrm = np.where(np.isfinite(terrain.lrm), -terrain.lrm, np.nan)
    dep_params = replace(
        params,
        pos_relief_threshold_spec=params.neg_relief_threshold_spec,
        min_peak_relief_m=params.min_depression_depth_m,
        min_density_spec="0",
        consensus_enabled=False,
    )
    regions, density, _, _, _ = detect_candidates(
        lrm=neg_lrm,
        dtm_slope_deg=terrain.slope_deg,
        profile=terrain.profile,
        params=dep_params,
        out_density_tif=out_dir / "depression_density.tif",
    )
    edge_pix = _edge_buffer_pix(params, terrain.res_m)
    found: List[Candidate] = []
    dropped = 0
    for region in regions:
        if in_edge_buffer(region, edge_pix, density.shape) or not passes_shape_filters(region, dep_params):
            dropped += 1
            continue
        lon, lat = _region_lonlat(region, terrain, to_lonlat)
        score = depression_score(region, dep_params)
        found.append(candidate_from_region(region, first_id + len(found), score, lon, lat, "depression"))

    LOG.info("Depression candidates added: %d (dropped edge/shape: %d)", len(found), dropped)
    return found


def _cluster_mounds(mounds: List[Candidate], terrain: Terrain, src_crs: CRS, params: Params) -> Optional[CRS]:
    """Assign cluster IDs in place. Returns the metric CRS used, or None without mounds."""
    if not mounds:
        return None
    pts = [pix2map_xy(terrain.transform, c.px_y, c.px_x) for c in mounds]
    xs = np.array([float(x) for x, _ in pts], dtype=float)
    ys = np.array([float(y) for _, y in pts], dtype=float)

    xs_m, ys_m, used_crs = project_points_to_meters(src_crs, xs, ys)
    LOG.info("Clustering CRS: %s", used_crs.to_string())

    for c, lab in zip(mounds, cluster_candidates_meters(xs_m, ys_m, params)):
        c.cluster_id = int(lab)
    assign_cluster_core_distances(mounds, xs_m, ys_m)

    n_clusters = len({c.cluster_id for c in mounds if c.cluster_id != -1})
    LOG.info("Clusters found: %d (noise=%d)", n_clusters, sum(1 for c in mounds if c.cluster_id == -1))
    return used_crs


def _validate(
    candidates: List[Candidate], terrain: Terrain, sites_file: str, match_radius_m: float, out_dir: Path
) -> Optional[Dict[str, Any]]:
    val_path = Path(sites_file).expanduser().resolve()
    LOG.info("Step 3b: Validating against known sites: %s", val_path)
    try:
        known_sites = load_known_sites(val_path)
        LOG.info("Loaded %d known site locations", len(known_sites))
        results = validate_candidates(candidates, known_sites, match_radius_m=match_radius_m)
        chance = chance_hit_rate(candidates, np.isfinite(terrain.dtm), match_radius_m, float(terrain.res_m))
        results["chance_hit_rate"] = round(chance, 4)
        LOG.info(
            "Chance baseline: a random point is within %.0f m of a candidate %.1f%% of the time",
            match_radius_m, chance * 100.0,
        )
        val_json_path = out_dir / "validation_results.json"
        write_validation_json(results, val_json_path)
        LOG.info(
            "Validation: %d/%d known sites hit (recall=%.1f%%) | mean rank of hits=%.1f | written: %s",
            int(results["hits"]),
            int(results["known_sites"]),
            float(results["recall"]) * 100.0,
            float(results["mean_rank_of_hits"] or 0),
            val_json_path,
        )
        return results
    except Exception as exc:
        LOG.warning("Validation failed: %s", exc)
        print(f"WARNING: validation failed: {exc}", file=sys.stderr)
        return None


def _export_gis(
    candidates: List[Candidate], terrain: Terrain, to_lonlat: Transformer, out_dir: Path, params: Params
) -> None:
    path = out_dir / "candidates.geojson"
    write_geojson(candidates, path)
    LOG.info("Wrote GeoJSON (centroids): %s", path)

    path = out_dir / "candidate_regions.geojson"
    write_regions_geojson(candidates, terrain.transform, to_lonlat, path)
    LOG.info("Wrote GeoJSON (region polygons): %s", path)

    path = out_dir / "candidates.gpkg"
    write_candidates_gpkg(candidates, terrain.transform, to_lonlat, path)
    LOG.info("Wrote GeoPackage (centroids + footprints): %s", path)

    path = out_dir / "candidates.kml"
    write_kml(candidates, path, label_top_n=params.kml_label_top_n)
    LOG.info("Wrote KML: %s", path)

    path = out_dir / "candidates.csv"
    write_csv(candidates, path)
    LOG.info("Wrote CSV: %s", path)

    path = out_dir / "clusters.csv"
    write_clusters_csv(candidates, path)
    LOG.info("Wrote clusters CSV: %s", path)

    if write_likeness_features(candidates, out_dir / LIKENESS_FEATURES_FILE):
        LOG.info("Wrote the likeness model's features: %s", out_dir / LIKENESS_FEATURES_FILE)


def _write_documents(out_dir: Path, run_name: str, input_path: Path, det: Detections, params: Params) -> None:
    md_path = write_report_md(
        out_dir=out_dir,
        run_name=run_name,
        input_path=input_path,
        dtm_path=out_dir / "dtm.tif",
        lrm_path=out_dir / "lrm.tif",
        density_path=out_dir / "mound_density.tif",
        candidates=det.candidates,
        clusters_csv=out_dir / "clusters.csv",
        params=params,
        pos_thresh=det.pos_thresh,
        min_density=det.min_density,
    )
    LOG.info("Wrote report.md: %s", md_path)

    report_pdf = out_dir / "report.pdf"
    write_report_pdf(md_path, report_pdf)
    if report_pdf.exists():
        LOG.info("Wrote report.pdf: %s", report_pdf)


def run_pipeline(
    params: Params,
    input_path: Optional[Path],
    runs_dir: Path,
    run_name: str,
    overwrite: bool = False,
    try_smrf: bool = False,
    validate_against: Optional[str] = None,
    match_radius_m: float = 25.0,
    cutout_top_n: Optional[int] = None,
    area: Optional[AreaRequest] = None,
    input_crs: Optional[CRS] = None,
    source_note: Optional[Dict[str, Any]] = None,
) -> Path:
    """Run every stage on one point cloud or DTM raster, or on 3DEP data for an area; return the run directory.

    ``input_crs`` is the CRS of a raster that has none in its file. ``source_note`` is added to the
    run's record of its source (where a downloaded DTM came from, and its licence).
    """
    if (input_path is None) == (area is None):
        raise ValueError("Pass exactly one of input_path or area.")
    raster: Optional[RasterScan] = None
    if input_path is not None and is_raster(input_path):
        raster = scan_rasters([Path(input_path)], params.dtm_resolution_m, input_crs)  # fails before a run folder is made
        if abs(raster.res_m - params.dtm_resolution_m) > 1e-9:
            params = replace(params, dtm_resolution_m=raster.res_m)
    elif input_crs is not None:
        raise InputError("--input-crs applies to DTM rasters; point clouds carry their CRS in the header.")
    elif input_path is not None and foreign_format(Path(input_path)):
        raise InputError(foreign_format(Path(input_path)))
    out_dir = _prepare_run_dir(runs_dir, run_name, overwrite, [input_path] if input_path else [])
    setup_logging(out_dir)
    configure_runtime_cache_dirs(out_dir)
    pdal_ver = pdal_version() if raster is None else "not used (DTM raster input)"
    LOG.info("PDAL detected: %s", pdal_ver)
    run_t0 = time.perf_counter()
    metrics: Dict[str, float] = {}

    source: Optional[Dict[str, Any]] = None
    if area is not None:
        LOG.info("Step 0: Fetching USGS 3DEP point cloud for %s", area.bbox.as_text())
        with _timed(metrics, "step0_fetch_sec"):
            input_path, source = area.fetch()
        if area.ground_only and try_smrf:
            # Reclassifying USGS ground points can strip mound tops as "non-ground".
            LOG.info("Skipping SMRF: the download already holds USGS-classified ground points only.")
            try_smrf = False
    if input_path is None:  # unreachable: checked at entry; narrows the type
        raise ValueError("No input point cloud.")
    dtm_path = out_dir / "dtm.tif"
    point_density: Optional[float] = None
    converted: Optional[Path] = None
    if raster is not None:
        LOG.info("Step 0: DTM from raster %s", input_path)
        for note in raster.notes:
            LOG.info(note)
        with _timed(metrics, "step0_dtm_sec"):
            cells = write_dtm(raster.files, dtm_path, raster.crs, raster.res_m, snapped_area(raster.files, raster.res_m))
        if cells == 0:
            raise InputError(f"{input_path.name} has no data (every cell is nodata).")
        source = {**(source_note or {}), "dtm_raster": str(input_path), "grid_crs": raster.crs.name,
                  "grid_res_m": raster.res_m, "conversions": raster.notes}
    elif area is None:
        converted = _convert_to_metres(input_path, out_dir / "_tmp")
        if converted is not None:
            source = {"converted_from": str(input_path), **_conversion_record(input_path)}

    if raster is None:
        LOG.info("Step 0: Point cloud QC + DTM build")
        with _timed(metrics, "step0_dtm_sec"):
            point_density = check_point_cloud_density(
                converted or input_path, params.dtm_resolution_m, ground_only=area is not None and area.ground_only
            )
            build_dtm_from_laz(
                laz_path=converted or input_path,
                out_dtm_tif=dtm_path,
                tmp_dir=out_dir / "_tmp",
                resolution_m=params.dtm_resolution_m,
                try_smrf=bool(try_smrf),
                smrf_scalar=params.smrf_scalar,
                smrf_slope=params.smrf_slope,
                smrf_threshold=params.smrf_threshold,
                smrf_window=params.smrf_window,
                sparse_fill=params.dtm_sparse_fill,
                density_tif=out_dir / POINT_DENSITY_TIF,
            )
    if converted is not None:
        converted.unlink(missing_ok=True)
    LOG.info("DTM written: %s", dtm_path)

    LOG.info("Step 1: Building multi-scale LRM")
    with _timed(metrics, "step1_lrm_sec"):
        terrain = _build_terrain(dtm_path, out_dir, params)
    LOG.info("LRM written: %s", out_dir / "lrm.tif")

    if params.terrain_views:
        LOG.info("Step 1: Writing terrain views (hillshade, slope, sky-view factor, openness)")
        with _timed(metrics, "step1_views_sec"):
            write_views(
                terrain.dtm, float(terrain.res_m), terrain.profile, out_dir / "views",
                ViewSettings(directions=params.view_directions, radius_m=params.view_radius_m),
            )

    crs_any = terrain.profile.get("crs")
    if crs_any is None:
        raise RuntimeError("DTM has no CRS; cannot export lon/lat")
    src_crs = CRS.from_user_input(crs_any)
    to_lonlat = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
    check_utm_zone_boundary(terrain.dtm, terrain.profile, src_crs)

    LOG.info("Step 2: Detecting candidate structures (detector: %s)", params.detector)
    with _timed(metrics, "step2_detect_sec"):
        if params.detector == "prominence":
            det = _find_mounds_by_prominence(terrain, out_dir, to_lonlat, params)
        else:
            det = _find_mounds_by_lrm(terrain, out_dir, src_crs, to_lonlat, params)
    mounds = det.candidates
    depressions = (
        _find_depressions(terrain, out_dir, det.next_id, to_lonlat, params) if params.detect_depressions else []
    )

    LOG.info("Step 3: Clustering + settlement pattern analysis (meters)")
    with _timed(metrics, "step3_cluster_sec"):
        clustering_crs = _cluster_mounds(mounds, terrain, src_crs, params)
    det.candidates = candidates = mounds + depressions

    validation_results = None
    if validate_against is not None:
        validation_results = _validate(candidates, terrain, validate_against, match_radius_m, out_dir)

    LOG.info("Step 4: Exporting GIS products")
    with _timed(metrics, "step4_export_sec"):
        _export_gis(candidates, terrain, to_lonlat, out_dir, params)

    LOG.info("Step 5: Writing plots")
    with _timed(metrics, "step5_plots_sec"):
        make_plots(out_dir, terrain.lrm, det.density, candidates)

    LOG.info("Step 6: Writing reports")
    with _timed(metrics, "step6_reports_sec"):
        _write_documents(out_dir, run_name, input_path, det, params)

    if params.html_report:
        LOG.info("Step 7: Generating HTML report + cutouts")
        with _timed(metrics, "step7_html_sec"):
            if candidates:
                generate_candidate_panels(
                    out_dir=out_dir,
                    run_name=run_name,
                    dtm=terrain.dtm,
                    lrm=terrain.lrm,
                    params=params,
                    candidates=candidates,
                    top_n=params.report_top_n if cutout_top_n is None else int(cutout_top_n),
                    res_m=float(terrain.res_m),
                )
            html_out = write_html_report(
                out_dir=out_dir,
                run_name=run_name,
                input_path=input_path,
                candidates=candidates,
                params=params,
                pos_thresh=det.pos_thresh,
                min_density=det.min_density,
                validation_results=validation_results,
                attribution=(source or {}).get("licence"),
            )
            LOG.info("Wrote report.html: %s", html_out)

    metrics["total_runtime_sec"] = float(time.perf_counter() - run_t0)
    params_json = write_run_params_json(
        out_dir=out_dir,
        run_name=run_name,
        input_path=input_path,
        params=params,
        pos_thresh=det.pos_thresh,
        min_density=det.min_density,
        src_crs=src_crs,
        clustering_crs=clustering_crs,
        pdal_ver=pdal_ver,
        dropped_edge=det.dropped["edge"],
        dropped_consensus=det.dropped["consensus"],
        dropped_density=det.dropped["density"],
        dropped_post=det.dropped["post"],
        dropped_spacing=det.dropped["spacing"],
        candidate_count=len(candidates),
        stage_metrics=metrics,
        dtm_coverage=terrain.coverage,
        point_density=point_density,
        height_normalized=terrain.height_normalized,
        source=source,
    )
    LOG.info("Wrote run_params.json: %s", params_json)

    try_write_qgis_project(out_dir, LOG)
    update_manifest(runs_dir, run_name, out_dir, input_path)

    LOG.info("DONE. Output folder: %s", out_dir)
    LOG.info("Quick open: %s", out_dir / "candidates.kml")
    if params.html_report:
        LOG.info("HTML report: %s", out_dir / "report.html")
    LOG.info("Runtime summary (sec): %s", json.dumps(metrics, sort_keys=True))
    return out_dir
