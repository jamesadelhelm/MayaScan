"""Command-line interface."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from mayascan import __version__
from mayascan.argtypes import (
    arg_cluster_eps_spec,
    arg_crs,
    arg_ge_one_float,
    arg_min_density_spec,
    arg_nonnegative_float,
    arg_nonnegative_int,
    arg_percentiles_csv,
    arg_pos_thresh_spec,
    arg_positive_float,
    arg_positive_int,
    arg_unit_interval,
    sanitize_run_name,
)
from mayascan.dtm_input import find_rasters, is_raster, read_raster
from mayascan.dtm_sources import SOURCES, detect_source
from mayascan.params import DETECTORS, Params
from mayascan.pipeline import InputError, run_pipeline
from mayascan.pointcloud import PDAL_INSTALL_HINT, pdal_available
from mayascan.survey import (
    DEFAULT_TILE_M,
    TILE_ABOVE_KM2,
    default_jobs,
    find_point_clouds,
    run_folder_survey,
    run_raster_survey,
    run_survey,
)
from mayascan.threedep import AreaRequest, BBox, default_cache_dir, find_datasets, load_index


def arg_bbox(raw: str) -> BBox:
    try:
        return BBox.parse(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


# CLI destination -> Params field, for options that simply override a default.
_OVERRIDES = {
    "resolution_m": "dtm_resolution_m",
    "smrf_scalar": "smrf_scalar",
    "smrf_slope": "smrf_slope",
    "smrf_threshold": "smrf_threshold",
    "smrf_window": "smrf_window",
    "pos_thresh": "pos_relief_threshold_spec",
    "min_density": "min_density_spec",
    "density_sigma": "density_sigma_pix",
    "max_slope_deg": "max_slope_deg",
    "consensus_min_support": "consensus_min_support",
    "consensus_radius_m": "consensus_match_radius_m",
    "min_peak": "min_peak_relief_m",
    "min_area_m2": "min_area_m2",
    "max_area_m2": "max_area_m2",
    "min_extent": "min_extent",
    "max_aspect": "max_aspect",
    "edge_buffer_m": "edge_buffer_m",
    "min_spacing_m": "min_candidate_spacing_m",
    "prominence_ring_pix": "prominence_ring_pixels",
    "min_prominence": "min_prominence_m",
    "min_compactness": "min_compactness",
    "min_solidity": "min_solidity",
    "max_peak_offset": "max_peak_offset_ratio",
    "tpi_radius_m": "tpi_radius_m",
    "max_tpi": "max_tpi_m",
    "neg_thresh": "neg_relief_threshold_spec",
    "min_depression_depth": "min_depression_depth_m",
    "score_extent_exp": "score_extent_exp",
    "score_consensus_exp": "score_consensus_exp",
    "score_prominence_exp": "score_prominence_exp",
    "score_compactness_exp": "score_compactness_exp",
    "score_solidity_exp": "score_solidity_exp",
    "score_area_exp": "score_area_exp",
    "min_samples": "cluster_min_samples",
    "label_top_n": "kml_label_top_n",
    "report_top_n": "report_top_n",
    "cutout_size_m": "cutout_size_m",
    "view_radius_m": "view_radius_m",
    "detector": "detector",
    "mound_min_prominence": "mound_min_prominence_m",
    "mound_dome_fit": "mound_dome_fit",
    "mound_linear_fit": "mound_linear_fit",
    "mound_min_retention": "mound_min_retention",
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mayascan",
        usage="%(prog)s (-i FILE | --bbox MIN_LON,MIN_LAT,MAX_LON,MAX_LAT) --name NAME [options]",
        description="MayaScan: find and visualize subtle earthworks in airborne LiDAR.",
        epilog=(
            "Examples:\n"
            "  mayascan -i tile.laz --name demo\n"
            "  mayascan -i delivery_folder/ --name site_survey\n"
            "  mayascan --bbox -91.188,43.090,-91.179,43.096 --list-datasets\n"
            "  mayascan --bbox -91.188,43.090,-91.179,43.096 --name effigy\n"
            "  mayascan --bbox 5.760,52.040,5.790,52.060 --name veluwe          (AHN, the Netherlands)\n"
            "  mayascan --bbox 1.000,44.000,1.012,44.008 --name quercy           (IGN LiDAR HD, France)\n"
            "  mayascan --bbox -3.420,51.860,-3.405,51.870 --name brecon         (Welsh Government LiDAR)\n"
            "  mayascan --bbox -3.640,57.560,-3.600,57.580 --name moray          (Scottish public-sector LiDAR)\n"
            "  mayascan --bbox 10.462,59.378,10.478,59.388 --name borre          (Kartverket height model, Norway)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "-i", "--input",
        help="Input LAZ/LAS file or bare-earth DTM raster (GeoTIFF, .vrt, .img, .asc), or a folder of either "
        "(surveyed in tiles). Feet and degrees are converted to metres.",
    )
    ap.add_argument(
        "--input-crs", type=arg_crs, metavar="CRS",
        help="Coordinate system of input DTM rasters that have none in the file, e.g. EPSG:27700",
    )
    source.add_argument(
        "--bbox",
        type=arg_bbox,
        help="Area to download instead of a file: min_lon,min_lat,max_lon,max_lat (WGS84). USGS 3DEP point clouds "
        "in the United States, the AHN DTM in the Netherlands, IGN's LiDAR HD DTM in France, and the Scottish "
        "and Welsh public-sector LiDAR DTMs in Scotland and Wales, and Kartverket's 1 m DTM in Norway (see --source)",
    )
    ap.add_argument("--name", help="Run name (folder under runs/); required unless --list-datasets")
    ap.add_argument("--runs-dir", default="runs", help="Runs base directory")
    ap.add_argument("--overwrite", action="store_true", help="Allow deleting an existing run folder")

    fetch = ap.add_argument_group("Downloads (with --bbox)")
    fetch.add_argument(
        "--source", choices=("auto",) + SOURCES, default="auto",
        help="Where --bbox data comes from: auto (by location, the default), 3dep (USGS point clouds, United States), "
        "ahn (AHN 0.5 m DTM, the Netherlands, CC0), france (IGN LiDAR HD 0.5 m DTM, Licence Ouverte 2.0) "
        "scotland (Scottish public-sector LiDAR DTMs), wales (Welsh Government LiDAR 1 m DTM), both Open "
        "Government Licence v3.0, or norway (Kartverket's 1 m DTM, CC BY 4.0)",
    )
    fetch.add_argument("--list-datasets", action="store_true", help="List 3DEP datasets covering --bbox and exit")
    fetch.add_argument("--dataset", default=None, help="3DEP dataset name to use (default: best coverage, newest)")
    fetch.add_argument(
        "--all-classes",
        action="store_true",
        help="Download all point classes except noise and classify ground with SMRF (default: USGS ground class only)",
    )
    fetch.add_argument(
        "--max-area-km2", type=arg_positive_float, default=10.0,
        help="Refuse boxes larger than this (default 10 km²). Boxes over 10 km² are surveyed in tiles.",
    )
    fetch.add_argument(
        "--tile-km", type=arg_positive_float, default=None,
        help="Survey in square tiles of this size, with 200 m overlap (default: 2 km tiles for input folders and "
        "boxes over 10 km²; a smaller box is one run)",
    )
    fetch.add_argument(
        "--jobs", type=arg_positive_int, default=None,
        help=f"Survey tiles processed at once (default {default_jobs()} on this machine: half the cores, at most 4; "
        "each 2 km tile needs about 1.2 GB of memory)",
    )
    fetch.add_argument(
        "--resume", action="store_true",
        help="Continue an interrupted survey in its run folder, reusing tiles already finished with the same settings",
    )
    fetch.add_argument("--cache-dir", default=None, help="Where downloads are kept (default ~/.cache/mayascan)")

    ap.add_argument(
        "--resolution-m", type=arg_positive_float, default=None,
        help="DTM resolution in meters (default 1.0, which the detector was tuned for: on the benchmark 0.5 m and 2 m "
        "both found fewer mounds, even from dense points)",
    )
    ap.add_argument(
        "--try-smrf", action="store_true",
        help="Classify ground with PDAL SMRF before building the DTM. For files without a ground class; a classified file "
        "is gridded from its own ground points (class 2) by default",
    )
    ap.add_argument(
        "--no-sparse-fill", action="store_true",
        help="Leave DTM cells with no point within 1.4 cells empty. By default, where ground points are sparse "
        "(under about 0.8 per cell, as in older LiDAR or under dense canopy), such cells take the lowest point "
        "within 2.3 cells, so gaps do not cut the data into pieces",
    )
    ap.add_argument("--smrf-scalar", type=arg_positive_float, default=None, help="SMRF scalar parameter — sensitivity to outliers (default 1.25)")
    ap.add_argument("--smrf-slope", type=arg_positive_float, default=None, help="SMRF slope tolerance in m/m (default 0.15)")
    ap.add_argument("--smrf-threshold", type=arg_positive_float, default=None, help="SMRF initial height threshold in meters (default 0.5)")
    ap.add_argument("--smrf-window", type=arg_positive_float, default=None, help="SMRF max window size in meters for ground search (default 16.0)")

    detect = ap.add_argument_group("Mound detection")
    detect.add_argument(
        "--detector",
        choices=DETECTORS,
        default=None,
        help="prominence (default): summits ranked by height above their saddle, plus mounds on slopes "
        "found by fitting a dome. "
        "lrm: the original local-relief threshold detector; the threshold, consensus, density, "
        "shape-filter and score options below apply only to it",
    )
    detect.add_argument(
        "--mound-min-prominence",
        type=arg_nonnegative_float,
        default=None,
        help="Report candidates that stand at least this many meters above their saddle, or above the "
        "surface fitted around them (default 0.3)",
    )
    detect.add_argument(
        "--mound-dome-fit",
        type=arg_nonnegative_float,
        default=None,
        help="How cleanly a dome must stand out from the ground around it to count as a mound on a slope: "
        "its height divided by the roughness of the fit (default 6). Lower finds more, with more false "
        "positives; 0 turns dome detection off",
    )
    detect.add_argument(
        "--mound-linear-fit",
        type=arg_nonnegative_float,
        default=None,
        help="How cleanly a straight ridge must stand out from the ground to count as a linear mound, for linear "
        "mounds on slopes that are not summits: its height divided by the roughness of the fit (default 6). "
        "Its crest must end within 70 m, so roads and levees are not taken. 0 turns linear detection off",
    )
    detect.add_argument(
        "--mound-min-retention",
        type=arg_unit_interval,
        default=None,
        help="For rough or forested ground: drop candidates that keep less than this share of their local relief "
        "when the DTM is smoothed at 2.5 m (default 0, off). 0.3 drops most bumps under about 4 m across, such as "
        "rough karst and tree throws, but also some real mounds under about 8 m across, mostly on slopes",
    )
    detect.add_argument(
        "--rank-by-height", action="store_true",
        help="Rank mound candidates by height alone. By default a candidate that is a hump on a longer ridge "
        "(a road or rail embankment, levee or field bank, where the crest runs on past both ends of its footprint) "
        "ranks lower, and so does a top with a face much steeper than the ground around it (a bedrock knoll, "
        "boulder or cut edge), and the height is multiplied by the candidate's likeness of being a mound "
        "(a model of its shape fitted on the benchmarks' tuning sites); all are still reported",
    )
    detect.add_argument(
        "--rank-by-shape", action="store_true",
        help="Rank mound candidates by height × footprint regularity (convex, with the top on its midline) instead "
        "of height alone. Experimental: it helped on the tuning sites but not on the held-out test sites; effigy "
        "mounds with limbs rank lower",
    )

    # knobs
    ap.add_argument("--pos-thresh", type=arg_pos_thresh_spec, default=None, help="Override pos relief threshold (e.g. 0.20 or auto:p96)")
    ap.add_argument("--min-density", type=arg_min_density_spec, default=None, help="Override min density threshold (e.g. 0.10 or auto:p60)")
    ap.add_argument("--density-sigma", type=arg_positive_float, default=None, help="Override density sigma (pixels)")
    ap.add_argument("--max-slope-deg", type=arg_nonnegative_float, default=None, help="Max allowed region slope q75 in degrees (default 20)")
    ap.add_argument("--no-consensus", action="store_true", help="Disable multi-threshold consensus support filtering")
    ap.add_argument(
        "--consensus-percentiles",
        type=arg_percentiles_csv,
        default=None,
        help="Comma-separated auto percentiles for consensus support (default 95,96,97)",
    )
    ap.add_argument(
        "--consensus-min-support",
        type=arg_positive_int,
        default=None,
        help="Minimum threshold-support count required to keep a region (default 2)",
    )
    ap.add_argument(
        "--consensus-radius-m",
        type=arg_nonnegative_float,
        default=None,
        help="Match radius (m) when counting support across thresholds (default 12)",
    )

    # post-filters
    ap.add_argument("--min-peak", type=arg_nonnegative_float, default=None, help="Min peak relief (m) post-filter (e.g. 0.5)")
    ap.add_argument("--min-area-m2", type=arg_nonnegative_float, default=None, help="Min area (m^2) post-filter (e.g. 30)")
    ap.add_argument("--max-area-m2", type=arg_nonnegative_float, default=None, help="Max area (m^2) post-filter; <=0 disables")
    ap.add_argument("--min-extent", type=arg_unit_interval, default=None, help="Min extent (0..1) post-filter (e.g. 0.35)")
    ap.add_argument("--max-aspect", type=arg_ge_one_float, default=None, help="Max aspect ratio post-filter (e.g. 4.0)")
    ap.add_argument("--edge-buffer-m", type=arg_nonnegative_float, default=None, help="Drop regions near tile edge within this distance (m, default 10)")
    ap.add_argument("--min-spacing-m", type=arg_nonnegative_float, default=None, help="Score-ordered minimum spacing between candidates (m, default 15)")
    ap.add_argument("--prominence-ring-pix", type=arg_positive_int, default=None, help="Ring width (pixels) for local prominence estimate (default 6)")
    ap.add_argument("--min-prominence", type=arg_nonnegative_float, default=None, help="Min local prominence (m) post-filter (default 0.10)")
    ap.add_argument("--min-compactness", type=arg_unit_interval, default=None, help="Min compactness 4*pi*A/P^2 (0..1), lower removes line-like shapes")
    ap.add_argument("--min-solidity", type=arg_unit_interval, default=None, help="Min solidity area/convex_hull_area (0..1), lower removes fragmented/linear shapes")
    ap.add_argument("--max-peak-offset", type=arg_nonnegative_float, default=None, help="Max peak_offset_ratio (default 0.60); ridge/slope faces score >0.65, dome-shaped mounds <0.45")
    ap.add_argument("--tpi-radius-m", type=arg_positive_float, default=None, help="TPI neighbourhood radius in metres (default 50); larger = coarser regional context")
    ap.add_argument("--max-tpi", type=arg_nonnegative_float, default=None, help="Max TPI at candidate centroid (0=disabled); ridge crests >2 m, flat terrain <0.5 m")

    # Depression detection
    ap.add_argument("--detect-depressions", action="store_true", help="Run a second pipeline pass on inverted LRM to find depressions (plazas, aguadas, quarries)")
    ap.add_argument("--neg-thresh", type=arg_pos_thresh_spec, default=None, help="Negative-relief threshold for depression detection (e.g. auto:p96 or 0.20); default auto:p96")
    ap.add_argument("--min-depression-depth", type=arg_positive_float, default=None, help="Minimum depression depth in meters (default 0.20)")

    # scoring knobs
    ap.add_argument("--score-extent-exp", type=arg_nonnegative_float, default=None, help="Exponent for extent in score (default 0.35)")
    ap.add_argument("--score-consensus-exp", type=arg_nonnegative_float, default=None, help="Exponent for consensus support in score (default 0.40)")
    ap.add_argument("--score-prominence-exp", type=arg_nonnegative_float, default=None, help="Exponent for prominence in score (default 0.75)")
    ap.add_argument("--score-compactness-exp", type=arg_nonnegative_float, default=None, help="Exponent for compactness in score (default 0.20)")
    ap.add_argument("--score-solidity-exp", type=arg_nonnegative_float, default=None, help="Exponent for solidity in score (default 0.20)")
    ap.add_argument("--score-area-exp", type=arg_nonnegative_float, default=None, help="Exponent for area_m2 in score (default 0.50)")

    # clustering knobs
    ap.add_argument("--cluster-eps", type=arg_cluster_eps_spec, default=None, help="DBSCAN eps in meters or 'auto' (default auto)")
    ap.add_argument("--min-samples", type=arg_positive_int, default=None, help="DBSCAN min_samples (default 4)")

    ap.add_argument("--label-top-n", type=arg_nonnegative_int, default=None, help="Override KML labeled top-N")
    ap.add_argument("--report-top-n", type=arg_nonnegative_int, default=None, help="Override report top-N table size")

    # HTML / cutouts / views
    ap.add_argument("--no-html", action="store_true", help="Disable HTML report + cutout images")
    ap.add_argument(
        "--no-views", action="store_true", help="Skip terrain view GeoTIFFs (hillshade, slope, sky-view factor, openness)"
    )
    ap.add_argument("--view-radius-m", type=arg_positive_float, default=None, help="Search radius for sky-view factor and openness (default 10 m)")

    # Validation
    ap.add_argument(
        "--validate-against",
        default=None,
        help="Path to CSV (lat,lon,name) or GeoJSON of known archaeological sites for hit-rate validation",
    )
    ap.add_argument(
        "--validate-match-radius-m",
        type=arg_positive_float,
        default=25.0,
        help="Radius in meters: a candidate within this distance of a known site counts as a hit (default 25)",
    )
    ap.add_argument("--cutout-size-m", type=arg_positive_float, default=None, help="Cutout panel window size in meters (default 140)")
    ap.add_argument("--cutout-top-n", type=arg_nonnegative_int, default=None, help="How many top candidates get cutouts (default report_top_n)")

    return ap


def resolution_note(res_m: float) -> Optional[str]:
    """A warning for a DTM resolution other than the 1 m the detector was tuned and measured at, else None."""
    if abs(res_m - 1.0) < 1e-9:
        return None
    return (f"the detector was tuned on 1 m DTMs. Gridded at 0.5 m or 2 m, the benchmark's top 25 candidates per km² "
            f"found 50 and 48 of 97 mapped mounds, against 58 at 1 m (docs/VALIDATION.md#dtm-resolution). "
            f"--resolution-m {res_m:g} is used as asked.")


def params_from_args(args: argparse.Namespace) -> Params:
    params = Params()
    for dest, field in _OVERRIDES.items():
        value = getattr(args, dest)
        if value is not None:
            setattr(params, field, value)

    if args.no_consensus:
        params.consensus_enabled = False
    if args.consensus_percentiles is not None:
        vals = tuple(float(x) for x in str(args.consensus_percentiles).split(",") if x)
        if vals:
            params.consensus_percentiles = vals
    if args.detect_depressions:
        params.detect_depressions = True
    if args.cluster_eps is not None:
        if args.cluster_eps == "auto":
            params.cluster_eps_mode = "auto"
        else:
            params.cluster_eps_mode = "fixed"
            params.cluster_eps_m = float(args.cluster_eps)
    if args.no_html:
        params.html_report = False
    if args.no_views:
        params.terrain_views = False
    if args.rank_by_shape:
        params.mound_shape_ranking = True
    if args.rank_by_height:
        params.mound_ridge_demotion = False
        params.mound_steep_demotion = False
        params.mound_likeness_ranking = False
    if args.no_sparse_fill:
        params.dtm_sparse_fill = False
    return params


def _print_datasets(bbox: BBox, cache_dir: Path) -> None:
    datasets = find_datasets(bbox, load_index(cache_dir))
    print(f"Box {bbox.as_text()} ({bbox.area_km2:.2f} km²)")
    if not datasets:
        print("No USGS 3DEP dataset covers this box.")
        return
    print(f"{'dataset':<44} {'year':>5} {'coverage':>9} {'pts/m²':>7} {'est. points':>13}")
    for d in datasets:
        year = "" if d.year is None else str(d.year)
        print(
            f"{d.name:<44} {year:>5} {d.coverage:>8.0%} {d.density_per_m2:>7.1f} {d.estimated_points(bbox):>13,}"
        )
    print(f"\nDefault choice: {datasets[0].name}. Use --dataset NAME to pick another.")


def _attach_bbox_values(argv: list[str]) -> list[str]:
    """Turn `--bbox -91.2,...` into `--bbox=-91.2,...`.

    US longitudes are negative, and argparse before Python 3.14 reads a value that
    starts with "-" and contains commas as another option.
    """
    out: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--bbox" and i + 1 < len(argv) and argv[i + 1].startswith("-") and "," in argv[i + 1]:
            out.append(f"--bbox={argv[i + 1]}")
            i += 2
            continue
        out.append(argv[i])
        i += 1
    return out


def _run_dtm_download(ap: argparse.ArgumentParser, args: argparse.Namespace, source: str, cache_dir: Path) -> None:
    """--bbox outside the United States: download the national DTM for the box and run on it."""
    from mayascan import dtm_sources

    if args.dataset or args.all_classes:
        ap.error(f"--dataset and --all-classes apply to USGS 3DEP downloads, not to --source {source}.")
    if args.validate_against and (args.tile_km is not None or args.bbox.area_km2 > TILE_ABOVE_KM2):
        ap.error("--validate-against is not available for tiled surveys; validate the merged candidates.csv instead.")
    if args.bbox.area_km2 > args.max_area_km2:
        ap.error(f"--bbox covers {args.bbox.area_km2:.1f} km², more than --max-area-km2 {args.max_area_km2:g}. "
                 "Use a smaller box or raise the limit.")
    try:
        run_name = sanitize_run_name(args.name)
    except ValueError as exc:
        ap.error(str(exc))
    params = params_from_args(args)
    if args.resume and args.overwrite:
        ap.error("--resume keeps the run folder and --overwrite deletes it; use one.")
    try:
        fetched = dtm_sources.fetch(source, args.bbox, cache_dir)
    except Exception as exc:  # no data there, or the service is down
        ap.error(f"Could not download the {source} DTM: {exc}")
    print(f"Terrain: {fetched.metadata['licence']}", file=sys.stderr)
    runs_dir = Path(args.runs_dir).expanduser().resolve()
    if args.tile_km is not None or args.bbox.area_km2 > TILE_ABOVE_KM2:
        if params.detector != "prominence":
            ap.error("Tiled surveys use the prominence detector (--detector prominence).")
        run_raster_survey(
            params=params, paths=fetched.files, runs_dir=runs_dir, run_name=run_name, overwrite=args.overwrite,
            tile_m=1000.0 * (args.tile_km or DEFAULT_TILE_M / 1000.0), cutout_top_n=args.cutout_top_n,
            jobs=args.jobs or default_jobs(), resume=args.resume, label=f"{source} DTM for {args.bbox.as_text()}",
            extent=fetched.rect, source_note=fetched.metadata,
        )
        return
    if args.jobs or args.resume:
        ap.error("--jobs and --resume apply to tiled surveys; add --tile-km to survey this box in tiles.")
    dtm = dtm_sources.mosaic(fetched, params.dtm_resolution_m, cache_dir)
    try:
        run_pipeline(
            params=params, input_path=dtm, runs_dir=runs_dir, run_name=run_name, overwrite=args.overwrite,
            validate_against=args.validate_against, match_radius_m=float(args.validate_match_radius_m),
            cutout_top_n=args.cutout_top_n, source_note=fetched.metadata,
        )
    except InputError as exc:
        ap.error(str(exc))


def _raster_inputs(input_path: Path | None) -> list[Path]:
    """The DTM rasters to scan: the input file if it is one, or a folder's rasters when it has no point clouds."""
    if input_path is None:
        return []
    if input_path.is_dir():
        if find_point_clouds(input_path):
            return []  # point clouds take precedence; run_folder_survey notes any rasters it skips
        return find_rasters(input_path)
    return [input_path] if is_raster(input_path) else []


def _area_km2(rasters: list[Path], input_crs) -> float:
    """Rough area of the rasters' extents, to decide whether to survey in tiles."""
    total = 0.0
    for path in rasters:
        try:
            f = read_raster(path, input_crs)
        except InputError:
            return 0.0  # the single run reports the problem
        x0, y0, x1, y1 = f.native_extent
        scale = f.res_m() / max(f.res)  # metres per unit, for any CRS
        total += (x1 - x0) * (y1 - y0) * scale * scale / 1e6
    return total


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(_attach_bbox_values(sys.argv[1:] if argv is None else list(argv)))
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else default_cache_dir()

    if args.list_datasets:
        if args.bbox is None:
            ap.error("--list-datasets needs --bbox")
        if (detect_source(args.bbox) if args.source == "auto" else args.source) != "3dep":
            ap.error("--list-datasets lists USGS 3DEP datasets, for boxes in the United States.")
        _print_datasets(args.bbox, cache_dir)
        return
    if not args.name:
        ap.error("--name is required")
    input_path = Path(args.input).expanduser().resolve() if args.input else None
    source = args.source if args.bbox is None or args.source != "auto" else detect_source(args.bbox)
    if args.bbox is not None and source != "3dep":
        _run_dtm_download(ap, args, source, cache_dir)
        return
    if args.source not in ("auto", "3dep") and args.bbox is None:
        ap.error("--source applies with --bbox")
    rasters = _raster_inputs(input_path)
    if args.input_crs is not None and not rasters:
        ap.error("--input-crs applies to DTM rasters; point clouds carry their CRS in the header.")
    if not rasters and not pdal_available():
        ap.error(PDAL_INSTALL_HINT)

    area = None
    try_smrf = args.try_smrf
    if args.bbox is not None:
        if args.bbox.area_km2 > args.max_area_km2:
            ap.error(
                f"--bbox covers {args.bbox.area_km2:.1f} km², more than --max-area-km2 {args.max_area_km2:g}. "
                "Use a smaller box or raise the limit."
            )
        area = AreaRequest(args.bbox, args.dataset, ground_only=not args.all_classes, cache_dir=cache_dir)
        try_smrf = try_smrf or args.all_classes
    elif args.dataset or args.all_classes:
        ap.error("--dataset and --all-classes only apply with --bbox")

    try:
        run_name = sanitize_run_name(args.name)
    except ValueError as exc:
        ap.error(str(exc))
    if run_name != args.name:
        print(f"Run name sanitized: '{args.name}' -> '{run_name}'", file=sys.stderr)

    params = params_from_args(args)
    note = resolution_note(params.dtm_resolution_m)
    if note:
        print(f"Note: {note}", file=sys.stderr)
    if args.resume and args.overwrite:
        ap.error("--resume keeps the run folder and --overwrite deletes it; use one.")
    jobs = args.jobs or default_jobs()
    if rasters and (input_path.is_dir() or args.tile_km is not None or _area_km2(rasters, args.input_crs) > TILE_ABOVE_KM2):
        if args.validate_against:
            ap.error("--validate-against is not available for tiled surveys; validate the merged candidates.csv instead.")
        if params.detector != "prominence":
            ap.error("Tiled surveys use the prominence detector (--detector prominence).")
        try:
            run_raster_survey(
                params=params,
                paths=rasters,
                runs_dir=Path(args.runs_dir).expanduser().resolve(),
                run_name=run_name,
                overwrite=args.overwrite,
                input_crs=args.input_crs,
                tile_m=1000.0 * (args.tile_km or DEFAULT_TILE_M / 1000.0),
                cutout_top_n=args.cutout_top_n,
                jobs=jobs,
                resume=args.resume,
                label=str(input_path),
            )
        except InputError as exc:
            ap.error(str(exc))
        return
    if input_path is not None and input_path.is_dir():
        if args.validate_against:
            ap.error("--validate-against is not available for tiled surveys; validate the merged candidates.csv instead.")
        if params.detector != "prominence":
            ap.error("Tiled surveys use the prominence detector (--detector prominence).")
        try:
            run_folder_survey(
                params=params,
                folder=input_path,
                runs_dir=Path(args.runs_dir).expanduser().resolve(),
                run_name=run_name,
                overwrite=args.overwrite,
                try_smrf=try_smrf,
                tile_m=1000.0 * (args.tile_km or DEFAULT_TILE_M / 1000.0),
                cutout_top_n=args.cutout_top_n,
                jobs=jobs,
                resume=args.resume,
            )
        except InputError as exc:  # no files, a file without a CRS, or a run folder over the input
            ap.error(str(exc))
        return
    if input_path is not None and (args.tile_km is not None or args.jobs or args.resume):
        ap.error("--tile-km, --jobs and --resume apply to surveys (--bbox and input folders), not to a single file.")
    if args.bbox is not None and (args.tile_km is not None or args.bbox.area_km2 > TILE_ABOVE_KM2):
        if args.validate_against:
            ap.error("--validate-against is not available for tiled surveys; validate the merged candidates.csv instead.")
        if params.detector != "prominence":
            ap.error("Tiled surveys use the prominence detector (--detector prominence).")
        run_survey(
            params=params,
            bbox=args.bbox,
            runs_dir=Path(args.runs_dir).expanduser().resolve(),
            run_name=run_name,
            overwrite=args.overwrite,
            dataset=args.dataset,
            ground_only=not args.all_classes,
            try_smrf=try_smrf,
            cache_dir=cache_dir,
            tile_m=1000.0 * (args.tile_km or DEFAULT_TILE_M / 1000.0),
            cutout_top_n=args.cutout_top_n,
            jobs=jobs,
            resume=args.resume,
        )
        return
    if args.jobs or args.resume:
        ap.error("--jobs and --resume apply to tiled surveys; add --tile-km to survey this box in tiles.")

    try:
        run_pipeline(
            params=params,
            input_path=input_path,
            runs_dir=Path(args.runs_dir).expanduser().resolve(),
            run_name=run_name,
            overwrite=args.overwrite,
            try_smrf=try_smrf,
            validate_against=args.validate_against,
            match_radius_m=float(args.validate_match_radius_m),
            cutout_top_n=args.cutout_top_n,
            area=area,
            input_crs=args.input_crs,
        )
    except InputError as exc:
        ap.error(str(exc))
