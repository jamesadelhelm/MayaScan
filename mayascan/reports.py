"""Markdown and PDF reports, run manifest, and run parameters."""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pyproj import CRS

from mayascan.candidate import Candidate
from mayascan.log import LOG
from mayascan.params import Params

try:
    from reportlab.lib.pagesizes import letter  # type: ignore
    from reportlab.pdfgen import canvas  # type: ignore
except Exception:
    canvas = None  # noqa


def write_report_md(
    out_dir: Path,
    run_name: str,
    input_path: Path,
    dtm_path: Path,
    lrm_path: Path,
    density_path: Path,
    candidates: List[Candidate],
    clusters_csv: Path,
    params: Params,
    pos_thresh: float,
    min_density: float,
) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sorted_c = sorted(candidates, key=lambda c: c.score, reverse=True)
    top = sorted_c[: params.report_top_n]
    n_clusters = len({c.cluster_id for c in candidates if c.cluster_id != -1})
    n_noise = sum(1 for c in candidates if c.cluster_id == -1)

    md: List[str] = []
    md.append(f"# MayaScan report: {run_name}")
    md.append("")
    md.append(f"- Timestamp: **{ts}**")
    md.append(f"- Input: `{input_path}`")
    md.append("")
    md.append("## Outputs")
    md.append(f"- DTM: `{dtm_path}`")
    md.append(f"- LRM: `{lrm_path}`")
    md.append(f"- Density raster: `{density_path}`")
    md.append("- Candidates: `candidates.gpkg`, `candidates.csv`, `candidates.geojson`, `candidates.kml`")
    if params.terrain_views:
        md.append("- Terrain views: `views/` (hillshade, slope, sky-view factor, openness GeoTIFFs)")
    md.append(f"- Clusters: `{clusters_csv.name}`")
    md.append("- Run metadata: `run_params.json`")
    md.append("- Plots: `plots/`")
    md.append("- HTML: `report.html` + `html/img/`")
    md.append("")
    md.append("## Parameters used (key)")
    md.append(f"- detector: **{params.detector}**")
    if params.detector == "prominence":
        md.append(f"- min prominence: **{params.mound_min_prominence_m:.2f} m**")
        fit = f"height ≥ {params.mound_dome_fit:g} × fit roughness" if params.mound_dome_fit > 0 else "off"
        md.append(f"- dome fit for mounds on slopes: {fit}")
        lin = f"height ≥ {params.mound_linear_fit:g} × fit roughness, crest ending within 70 m" \
            if params.mound_linear_fit > 0 else "off"
        md.append(f"- ridge fit for linear mounds: {lin}")
        md.append(f"- edge buffer: {params.edge_buffer_m:.1f} m")
        score = "prominence, or accepted dome or linear ridge height, in meters, whichever is larger"
        if params.mound_ridge_demotion or params.mound_steep_demotion:
            score += ", lowered for humps on longer ridges (through_ridge > 0.3) and steep-faced tops (flank_slope > 0.4)"
        if params.mound_likeness_ranking:
            score += ", × likeness of being a mound"
        if params.mound_linear_fit > 0:
            score += ", × 0.3 for linear candidates"
        if params.mound_shape_ranking:
            score += ", × footprint regularity"
        md.append(f"- score: {score}")
    else:
        md.append(f"- pos_relief_threshold: **{pos_thresh:.4f} m** (spec: `{params.pos_relief_threshold_spec}`)")
        md.append(f"- min_region_pixels: **{params.min_region_pixels}**")
        md.append(f"- max_slope_deg: **{params.max_slope_deg:.1f}**")
        md.append(
            f"- consensus: enabled={params.consensus_enabled}, percentiles={[float(p) for p in params.consensus_percentiles]}, "
            f"min_support={params.consensus_min_support}, radius={params.consensus_match_radius_m:.1f}m"
        )
        md.append(f"- density_sigma_pix: **{params.density_sigma_pix}**")
        md.append(f"- min_density: **{min_density:.4f}** (spec: `{params.min_density_spec}`)")
        md.append(
            f"- post-filters: min_peak={params.min_peak_relief_m:.2f}m, min_area={params.min_area_m2:.1f}m², "
            f"max_area={params.max_area_m2:.1f}m², "
            f"min_extent={params.min_extent:.2f}, max_aspect={params.max_aspect:.2f}, edge_buffer={params.edge_buffer_m:.1f}m, "
            f"min_spacing={params.min_candidate_spacing_m:.1f}m, min_prominence={params.min_prominence_m:.2f}m, "
            f"min_compactness={params.min_compactness:.2f}, min_solidity={params.min_solidity:.2f}"
        )
        md.append(
            f"- score exponents: dens^{params.score_density_exp:.2f}, peak^{params.score_peak_exp:.2f}, "
            f"extent^{params.score_extent_exp:.2f}, consensus_support^{params.score_consensus_exp:.2f}, "
            f"prominence^{params.score_prominence_exp:.2f}, compactness^{params.score_compactness_exp:.2f}, "
            f"solidity^{params.score_solidity_exp:.2f}, area^{params.score_area_exp:.2f}"
        )
    md.append(f"- cluster_eps_mode: **{params.cluster_eps_mode}** (base={params.cluster_eps_m:.1f} m), min_samples: **{params.cluster_min_samples}**")
    md.append(f"- KML labeled top-N: **{params.kml_label_top_n}**")
    md.append("")
    md.append("## Summary")
    md.append(f"- Candidates detected: **{len(candidates)}**")
    md.append(f"- Clusters (DBSCAN): **{n_clusters}** (noise: {n_noise})")
    md.append("")
    md.append("## Top candidates")
    md.append("")
    if params.detector == "prominence":
        md.append("| rank | cand_id | score | height(m) | regularity | prominence(m) | dome(m) | found by | footprint(m²) | elongation | compactness | cluster | lon | lat |")
        md.append("|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
        for i, c in enumerate(top, start=1):
            height = c.relief_m if c.relief_m is not None else c.score
            reg = f"{c.regularity:.2f}" if c.regularity is not None else ""
            md.append(
                f"| {i} | {c.cand_id} | {c.score:.2f} | {height:.2f} | {reg} | {c.prominence_m:.2f} | {c.dome_m or 0:.2f} | {c.detected_by or ''} | "
                f"{c.area_m2:.0f} | {c.aspect:.2f} | {c.compactness:.2f} | {c.cluster_id} | {c.lon:.6f} | {c.lat:.6f} |"
            )
        md.append("")
        md.append("## Notes")
        md.append("- Prominence = how far the ground drops from the feature's top before it joins higher ground.")
        md.append("  Mounds on level ground score close to their height; bluff spurs and ridge noses score near zero.")
        md.append("- Dome = height of the best-fitting round dome (radius 3–11 m) above a quadratic surface fitted around it.")
        md.append("  It finds mounds on slopes and ridge crests, where prominence is small. Found by `dome` means only the dome fit found it.")
        md.append("- Height = the larger of prominence and the dome height (when the dome fits well), in meters.")
        md.append("  Candidates are kept when their height reaches the minimum.")
        md.append("- Regularity = solidity² × centring of the footprint, from 0 to 1. Built mounds, round or linear, have")
        md.append("  convex footprints with the top on their midline; knolls, spurs and noise bumps are often lobed or lopsided.")
        md.append("- Through-ridge = how much of a ridge runs on through the candidate past both ends of its footprint,")
        md.append("  as a share of its own local relief: near 0 for mounds, near 1 for humps on roads, levees and banks.")
        ridge = " × exp(−max(0, through-ridge − 0.3) / 0.5)" if params.mound_ridge_demotion else ""
        if params.mound_steep_demotion:
            md.append("- Flank slope = the steepest slope within 8 m of the top, minus the slope of the ground 18–30 m away:")
            md.append("  about 0.1–0.3 for earth and stone mounds, higher for bedrock knolls, boulders and cut edges.")
            ridge += " × max(0.3, exp(−max(0, flank-slope − 0.4) / 0.25))"
        if params.mound_likeness_ranking:
            md.append("- Likeness = how likely the candidate is to be a mound, 0 to 1, from gradient-boosted trees over its")
            md.append("  measurements (height, footprint, dome or ridge fit, retention, flank slope, regularity, through-ridge) and")
            md.append("  the terrain within 30 m of its top, fitted on the benchmarks' tuning sites. It orders candidates; it is")
            md.append("  not a calibrated probability.")
            ridge += " × likeness"
        if params.mound_shape_ranking:
            md.append(f"- Score = height{ridge} × regularity; it orders the list. Effigy mounds with limbs rank lower.")
        else:
            md.append(f"- Score = height{ridge}; it orders the list. `--rank-by-shape` also multiplies by regularity.")
        if params.mound_linear_fit > 0:
            md.append("- Linear candidates (`detected_by` = linear, found only by the ridge fit) count 0.3 of their height in")
            md.append("  the score: they are listed after summits and domes of similar height. `crest_length_m` gives their length.")
        md.append("- Footprint = the contour at half the height; it is exported as a polygon in `candidates.gpkg`.")
        md.append("- Elongation = square root of the footprint's principal-axis variance ratio (1 = round).")
        md.append("- Clustering/distances are done in **meters** (auto-UTM if source CRS is geographic).")
        md.append("")
    else:
        md.append("| rank | cand_id | score | dens | peak(m) | support | prominence(m) | area(m²) | extent | aspect | compactness | solidity | cluster | lon | lat |")
        md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for i, c in enumerate(top, start=1):
            md.append(
                f"| {i} | {c.cand_id} | {c.score:.4f} | {c.density:.3f} | {c.peak_relief_m:.2f} | {c.consensus_support} | "
                f"{c.prominence_m:.2f} | {c.area_m2:.0f} | "
                f"{c.extent:.2f} | {c.aspect:.2f} | {c.compactness:.2f} | {c.solidity:.2f} | {c.cluster_id} | {c.lon:.6f} | {c.lat:.6f} |"
            )
        md.append("")
        md.append("## Notes")
        md.append("- Extent = **area / bbox_area** (0..1). Higher generally means more coherent/filled region.")
        md.append("- Aspect = max(width/height, height/width). Very large aspect often means linear/noisy ridges.")
        md.append("- Local prominence = **region mean relief - surrounding ring mean relief**. Low values often indicate background trends.")
        md.append("- Edge buffer drops regions near tile boundaries to reduce edge artifacts.")
        md.append("- Spacing de-dup keeps highest-score candidate within each local spacing radius.")
        md.append("- Consensus support counts how many threshold runs contain a nearby matching region.")
        md.append("- Compactness = **4πA/P²** (0..1). Lower values are more line-like and likely false positives.")
        md.append("- Solidity = **area / convex_hull_area** (0..1). Lower values are fragmented/irregular shapes.")
        md.append("- Slope filter uses **region slope q75** (not centroid slope).")
        md.append("- Candidate density uses **region mean density** over each connected region.")
        md.append("- Clustering/distances are done in **meters** (auto-UTM if source CRS is geographic).")
        md.append("- KML 'All Candidates' dots have label scale=0 to prevent Google Earth text overload.")
        md.append("")

    out_path = out_dir / "report.md"
    out_path.write_text("\n".join(md), encoding="utf-8")
    return out_path


def write_report_pdf(md_path: Path, pdf_path: Path) -> None:
    if canvas is None:
        msg = "reportlab not installed; skipping PDF report."
        LOG.warning(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
        return

    text = md_path.read_text(encoding="utf-8").splitlines()
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    width, height = letter
    x = 50
    y = height - 50
    c.setFont("Helvetica", 10)

    for line in text:
        if y < 60:
            c.showPage()
            c.setFont("Helvetica", 10)
            y = height - 50
        c.drawString(x, y, line[:110])
        y -= 12
    c.save()


def update_manifest(runs_dir: Path, run_name: str, out_dir: Path, input_path: Path) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    manifest = runs_dir / "manifest.csv"
    new = not manifest.exists()

    row = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": run_name,
        "input": str(input_path),
        "out_dir": str(out_dir),
    }

    with manifest.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)

    LOG.info("Updated manifest: %s", manifest)


def write_run_params_json(
    out_dir: Path,
    run_name: str,
    input_path: Path,
    params: Params,
    pos_thresh: float,
    min_density: float,
    src_crs: CRS,
    clustering_crs: Optional[CRS],
    pdal_ver: str,
    dropped_edge: int,
    dropped_consensus: int,
    dropped_density: int,
    dropped_post: int,
    dropped_spacing: int,
    candidate_count: int,
    stage_metrics: Optional[Dict[str, float]] = None,
    dtm_coverage: Optional[float] = None,
    point_density: Optional[float] = None,
    height_normalized: Optional[bool] = None,
    source: Optional[Dict[str, Any]] = None,
) -> Path:
    input_file_meta: Dict[str, Any] = {}
    try:
        st = input_path.stat()
        input_file_meta = {
            "size_bytes": int(st.st_size),
            "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
    except OSError:
        pass

    payload: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": run_name,
        "input_path": str(input_path),
        "input_file": input_file_meta,
        "source": source,
        "pdal_version": pdal_ver,
        "source_crs": src_crs.to_string(),
        "clustering_crs": None if clustering_crs is None else clustering_crs.to_string(),
        "dtm_coverage_fraction": None if dtm_coverage is None else round(float(dtm_coverage), 6),
        "point_density_per_m2": None if point_density is None else round(float(point_density), 4),
        "suspected_height_normalized": height_normalized,
        "resolved_thresholds": {
            "pos_relief_m": float(pos_thresh),
            "min_density": float(min_density),
        },
        "candidate_accounting": {
            "dropped_edge_buffer": int(dropped_edge),
            "dropped_consensus_support": int(dropped_consensus),
            "dropped_density": int(dropped_density),
            "dropped_post_filters": int(dropped_post),
            "dropped_spacing_dedup": int(dropped_spacing),
            "kept_candidates": int(candidate_count),
        },
        "stage_metrics_sec": stage_metrics or {},
        "params": asdict(params),
    }
    out_path = out_dir / "run_params.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path

