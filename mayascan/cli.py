"""Command-line interface."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mayascan.argtypes import (
    arg_cluster_eps_spec,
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
from mayascan.params import Params
from mayascan.pipeline import run_pipeline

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
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MayaScan: LiDAR archaeology discovery pipeline")

    ap.add_argument("-i", "--input", required=True, help="Input LAZ/LAS file")
    ap.add_argument("--name", required=True, help="Run name (folder under runs/)")
    ap.add_argument("--runs-dir", default="runs", help="Runs base directory")
    ap.add_argument("--overwrite", action="store_true", help="Allow deleting an existing run folder")

    ap.add_argument("--resolution-m", type=arg_positive_float, default=None, help="DTM raster resolution in meters (default 1.0)")
    ap.add_argument("--try-smrf", action="store_true", help="Try PDAL SMRF ground classification before DTM")
    ap.add_argument("--smrf-scalar", type=arg_positive_float, default=None, help="SMRF scalar parameter — sensitivity to outliers (default 1.25)")
    ap.add_argument("--smrf-slope", type=arg_positive_float, default=None, help="SMRF slope tolerance in m/m (default 0.15)")
    ap.add_argument("--smrf-threshold", type=arg_positive_float, default=None, help="SMRF initial height threshold in meters (default 0.5)")
    ap.add_argument("--smrf-window", type=arg_positive_float, default=None, help="SMRF max window size in meters for ground search (default 16.0)")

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

    # HTML / cutouts
    ap.add_argument("--no-html", action="store_true", help="Disable HTML report + cutout images")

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
    return params


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()

    try:
        run_name = sanitize_run_name(args.name)
    except ValueError as exc:
        ap.error(str(exc))
    if run_name != args.name:
        print(f"Run name sanitized: '{args.name}' -> '{run_name}'", file=sys.stderr)

    run_pipeline(
        params=params_from_args(args),
        input_path=Path(args.input).expanduser().resolve(),
        runs_dir=Path(args.runs_dir).expanduser().resolve(),
        run_name=run_name,
        overwrite=args.overwrite,
        try_smrf=args.try_smrf,
        validate_against=args.validate_against,
        match_radius_m=float(args.validate_match_radius_m),
        cutout_top_n=args.cutout_top_n,
    )
