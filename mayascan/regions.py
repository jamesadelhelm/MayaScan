"""Region extraction, shape metrics, and multi-threshold consensus."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, gaussian_filter
from scipy.ndimage import label as cc_label
from scipy.spatial import ConvexHull, QhullError

from mayascan.argtypes import normalized_auto_percentile_spec, parse_auto_percentile
from mayascan.log import LOG
from mayascan.params import Params
from mayascan.terrain import res_m_from_profile, write_float_geotiff


def _region_perimeter_pixels(region_mask: np.ndarray) -> float:
    """
    Estimate perimeter from exposed unit-length cell edges.
    This is more stable than counting boundary pixels and avoids
    artificially inflating compactness for small regions.
    """
    if region_mask.size == 0:
        return 0.0
    padded = np.pad(region_mask.astype(bool), 1, constant_values=False)
    vertical = np.count_nonzero(padded[1:, :] != padded[:-1, :])
    horizontal = np.count_nonzero(padded[:, 1:] != padded[:, :-1])
    return float(vertical + horizontal)


def _region_solidity(xs: np.ndarray, ys: np.ndarray) -> float:
    """
    Solidity = region area / convex hull area in raster pixel units.
    Use pixel corners rather than pixel centers so the hull area reflects
    the occupied raster cells instead of the center-point cloud.
    Values near 1 are compact/filled; lower values are fragmented/linear.
    """
    n = int(xs.size)
    if n < 3:
        return 1.0
    xs64 = xs.astype("float64")
    ys64 = ys.astype("float64")
    pts = np.concatenate(
        [
            np.column_stack([xs64, ys64]),
            np.column_stack([xs64 + 1.0, ys64]),
            np.column_stack([xs64, ys64 + 1.0]),
            np.column_stack([xs64 + 1.0, ys64 + 1.0]),
        ],
        axis=0,
    )
    pts = np.unique(pts, axis=0)
    try:
        hull = ConvexHull(pts)
        hull_area_pix2 = float(hull.volume)  # 2D hull area
    except (QhullError, ValueError):
        return 1.0
    if hull_area_pix2 <= 1e-9:
        return 1.0
    return float(np.clip(float(n) / hull_area_pix2, 0.0, 1.0))


def detect_regions(
    lrm: np.ndarray,
    dtm_slope_deg: np.ndarray,
    profile: Dict[str, Any],
    params: Params,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Extract connected components above pos_relief threshold.
    Compute shape metrics per region.
    Returns regions list + pos_thresh used.
    """
    _, regions, _, pos_thresh = _extract_candidate_regions(lrm, dtm_slope_deg, profile, params)
    return regions, pos_thresh


def _consensus_specs_from_params(params: Params) -> List[str]:
    base_spec = str(params.pos_relief_threshold_spec).strip().lower()
    if not params.consensus_enabled:
        return [base_spec]

    base_auto = normalized_auto_percentile_spec(base_spec)
    if base_auto is None:
        return [base_spec]

    vals: List[float] = []
    for raw in params.consensus_percentiles:
        try:
            p = float(raw)
        except (TypeError, ValueError):
            continue
        if 0.0 <= p <= 100.0:
            vals.append(p)

    if not vals:
        vals = [95.0, 96.0, 97.0]

    base_p = float(base_auto.split("auto:p", 1)[1])
    vals.append(base_p)
    uniq = sorted({round(v, 6) for v in vals})
    return [f"auto:p{v:g}" for v in uniq]


def _attach_region_density_stats(regions: List[Dict[str, Any]], labeled: np.ndarray, density_norm: np.ndarray) -> None:
    for r in regions:
        rid = int(r["rid"])
        dens_vals = density_norm[labeled == rid]
        dens_vals = dens_vals[np.isfinite(dens_vals)]
        if dens_vals.size == 0:
            r["density_mean"] = 0.0
            r["density_q75"] = 0.0
            continue
        r["density_mean"] = float(np.mean(dens_vals))
        r["density_q75"] = float(np.percentile(dens_vals, 75))


def _compute_primary_consensus_support(
    primary_labeled: np.ndarray,
    primary_regions: List[Dict[str, Any]],
    other_runs: List[Tuple[np.ndarray, List[Dict[str, Any]]]],
    match_radius_pix: float,
) -> None:
    if not primary_regions:
        return

    r2 = float(max(0.0, match_radius_pix * match_radius_pix))
    pad = int(math.ceil(max(0.0, match_radius_pix)))
    other_region_maps = [{int(r["rid"]): r for r in regs} for _, regs in other_runs]

    for r in primary_regions:
        rid = int(r["rid"])
        x0 = max(0, int(r["x0"]) - pad)
        y0 = max(0, int(r["y0"]) - pad)
        x1 = min(primary_labeled.shape[1] - 1, int(r["x1"]) + pad)
        y1 = min(primary_labeled.shape[0] - 1, int(r["y1"]) + pad)
        primary_mask = primary_labeled[y0 : y1 + 1, x0 : x1 + 1] == rid
        primary_pix = int(primary_mask.sum())
        cx = float(r["cx"])
        cy = float(r["cy"])
        support = 1

        for (other_labeled, _), other_region_map in zip(other_runs, other_region_maps):
            window = other_labeled[y0 : y1 + 1, x0 : x1 + 1]
            cand_rids = np.unique(window[window > 0])
            matched = False

            for other_rid in cand_rids:
                other_region = other_region_map.get(int(other_rid))
                if other_region is None:
                    continue

                other_mask = window == int(other_rid)
                overlap_pix = int(np.count_nonzero(primary_mask & other_mask))
                if overlap_pix <= 0:
                    continue

                other_pix = max(1, int(other_region["pixels"]))
                overlap_frac = float(overlap_pix) / float(min(primary_pix, other_pix))
                d2 = (float(other_region["cx"]) - cx) ** 2 + (float(other_region["cy"]) - cy) ** 2

                # Require real raster overlap; center distance only guards against
                # large merged regions being treated as a match too loosely.
                if overlap_frac >= 0.05 and (d2 <= r2 or overlap_frac >= 0.25):
                    matched = True
                    break

            if matched:
                support += 1
        r["consensus_support"] = int(support)


def _extract_candidate_regions(
    lrm: np.ndarray,
    dtm_slope_deg: np.ndarray,
    profile: Dict[str, Any],
    params: Params,
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[int], float]:
    res_m = res_m_from_profile(profile)

    pos_thresh = parse_auto_percentile(params.pos_relief_threshold_spec, lrm, positive_only=True)
    LOG.info("Positive relief threshold (m): %.4f (spec=%s)", pos_thresh, params.pos_relief_threshold_spec)

    lrm_filled = np.where(np.isfinite(lrm), lrm, 0.0).astype("float32")
    mask = lrm_filled > float(pos_thresh)

    mask = binary_opening(mask, iterations=params.morph_open_iters)
    mask = binary_closing(mask, iterations=params.morph_close_iters)

    labeled, n = cc_label(mask)
    LOG.info("Initial regions: %d", n)

    regions: List[Dict[str, Any]] = []
    kept_rids: List[int] = []

    for rid in range(1, n + 1):
        region = labeled == rid
        pix = int(region.sum())
        if pix < params.min_region_pixels:
            continue

        ys, xs = np.where(region)
        cy = float(ys.mean())
        cx = float(xs.mean())

        slope_vals = dtm_slope_deg[region]
        slope_vals = slope_vals[np.isfinite(slope_vals)]
        if slope_vals.size == 0:
            continue
        slope_median_deg = float(np.percentile(slope_vals, 50))
        slope_q75_deg = float(np.percentile(slope_vals, 75))
        slope_max_deg = float(np.max(slope_vals))
        if slope_q75_deg > params.max_slope_deg:
            continue

        region_lrm_vals = lrm[ys, xs]
        peak = float(np.nanmax(region_lrm_vals))
        mean = float(np.nanmean(region_lrm_vals))

        # Peak centrality: distance from centroid to the LRM-peak pixel,
        # normalized by sqrt(area_pixels).  Values near 0 indicate a dome-
        # like mound; values approaching 1+ suggest the peak is at the edge
        # (a ridge segment, tree-throw cluster, or elongated false positive).
        peak_local_idx = int(np.nanargmax(region_lrm_vals))
        peak_col = float(xs[peak_local_idx])
        peak_row = float(ys[peak_local_idx])
        peak_offset_ratio = float(
            math.hypot(peak_col - cx, peak_row - cy) / max(1.0, math.sqrt(float(pix)))
        )
        ring_iters = max(1, int(params.prominence_ring_pixels))
        ring_mask = binary_dilation(region, iterations=ring_iters) & ~region
        ring_vals = lrm[ring_mask]
        ring_vals = ring_vals[np.isfinite(ring_vals)]
        ring_mean_relief_m = float(np.mean(ring_vals)) if ring_vals.size else mean
        prominence_m = float(mean - ring_mean_relief_m)

        # bbox shape metrics
        x0 = int(xs.min())
        x1 = int(xs.max())
        y0 = int(ys.min())
        y1 = int(ys.max())
        w_pix = float((x1 - x0 + 1))
        h_pix = float((y1 - y0 + 1))
        w_m = w_pix * res_m
        h_m = h_pix * res_m

        bbox_area_m2 = max(1e-9, w_m * h_m)
        area_m2 = pix * res_m * res_m

        extent = float(np.clip(area_m2 / bbox_area_m2, 0.0, 1.0))
        aspect = float(max(w_m / max(1e-9, h_m), h_m / max(1e-9, w_m)))  # >=1
        perimeter_m = _region_perimeter_pixels(region) * res_m
        compactness = float(
            np.clip((4.0 * math.pi * area_m2) / max(1e-9, perimeter_m * perimeter_m), 0.0, 1.0)
        )
        solidity = _region_solidity(xs, ys)

        regions.append(
            {
                "rid": rid,
                "cx": cx,
                "cy": cy,
                "pixels": pix,
                "area_m2": area_m2,
                "x0": x0,
                "x1": x1,
                "y0": y0,
                "y1": y1,
                "peak": peak,
                "mean": mean,
                "ring_mean_relief_m": ring_mean_relief_m,
                "prominence_m": prominence_m,
                "extent": extent,
                "aspect": aspect,
                "width_m": w_m,
                "height_m": h_m,
                "perimeter_m": perimeter_m,
                "compactness": compactness,
                "solidity": solidity,
                "slope_median_deg": slope_median_deg,
                "slope_q75_deg": slope_q75_deg,
                "slope_max_deg": slope_max_deg,
                "peak_offset_ratio": peak_offset_ratio,
            }
        )
        kept_rids.append(rid)

    LOG.info("Filtered regions (after size + region-slope q75): %d", len(regions))
    return labeled, regions, kept_rids, pos_thresh


def build_density_from_regions(
    labeled_regions: np.ndarray,
    kept_rids: List[int],
    profile: Dict[str, Any],
    params: Params,
    out_density_tif: Path,
) -> np.ndarray:
    mound_binary = np.isin(labeled_regions, np.array(kept_rids, dtype=int)).astype("float32")
    density = gaussian_filter(mound_binary, sigma=float(params.density_sigma_pix)).astype("float32")
    dmin = float(np.min(density))
    dmax = float(np.max(density))
    if np.isclose(dmin, dmax):
        density_norm = np.ones_like(density, dtype="float32")
    else:
        density_norm = ((density - dmin) / (dmax - dmin)).astype("float32")

    write_float_geotiff(out_density_tif, density_norm, profile)
    LOG.info("Wrote density raster: %s", out_density_tif)
    return density_norm


def detect_candidates(
    lrm: np.ndarray,
    dtm_slope_deg: np.ndarray,
    profile: Dict[str, Any],
    params: Params,
    out_density_tif: Path,
) -> Tuple[List[Dict[str, Any]], np.ndarray, float, float, Dict[str, Any]]:
    """
    Candidate extraction wrapper with optional multi-threshold consensus support.
    Returns regions, density_norm, pos_thresh, min_density, diagnostics.
    """
    res_m = res_m_from_profile(profile)
    specs = _consensus_specs_from_params(params)

    runs: List[Tuple[str, np.ndarray, List[Dict[str, Any]], List[int], float]] = []
    for spec in specs:
        p = replace(params, pos_relief_threshold_spec=spec)
        labeled_i, regions_i, kept_rids_i, pos_thresh_i = _extract_candidate_regions(lrm, dtm_slope_deg, profile, p)
        runs.append((spec, labeled_i, regions_i, kept_rids_i, pos_thresh_i))

    primary_idx = 0
    for i, (spec, _, _, _, _) in enumerate(runs):
        if spec == str(params.pos_relief_threshold_spec).strip().lower():
            primary_idx = i
            break

    primary_spec, labeled, regions, kept_rids, pos_thresh = runs[primary_idx]
    diagnostics: Dict[str, Any] = {
        "consensus_specs": [s for s, _, _, _, _ in runs],
        "consensus_regions_before": int(len(regions)),
        "consensus_dropped": 0,
        "consensus_enabled": bool(params.consensus_enabled and len(runs) > 1),
        "consensus_primary_spec": primary_spec,
    }

    if len(runs) > 1 and params.consensus_enabled and params.consensus_min_support > 1:
        radius_pix = float(max(0.0, params.consensus_match_radius_m) / max(1e-9, res_m))
        other_runs = [(labeled_i, regions_i) for i, (_, labeled_i, regions_i, _, _) in enumerate(runs) if i != primary_idx]
        _compute_primary_consensus_support(
            primary_labeled=labeled,
            primary_regions=regions,
            other_runs=other_runs,
            match_radius_pix=radius_pix,
        )
        before = len(regions)
        regions = [r for r in regions if int(r.get("consensus_support", 0)) >= int(params.consensus_min_support)]
        kept_rids = [int(r["rid"]) for r in regions]
        dropped = max(0, before - len(regions))
        diagnostics["consensus_dropped"] = int(dropped)
        diagnostics["consensus_regions_after"] = int(len(regions))
        diagnostics["consensus_radius_m"] = float(params.consensus_match_radius_m)
        diagnostics["consensus_min_support"] = int(params.consensus_min_support)
        LOG.info(
            "Consensus support filter: specs=%s | min_support=%d | radius=%.1fm | dropped=%d | kept=%d",
            ",".join(diagnostics["consensus_specs"]),
            int(params.consensus_min_support),
            float(params.consensus_match_radius_m),
            int(dropped),
            int(len(regions)),
        )
    else:
        for r in regions:
            r["consensus_support"] = 1
        diagnostics["consensus_regions_after"] = int(len(regions))
        if len(runs) <= 1:
            LOG.info("Consensus support filter disabled (single threshold spec=%s).", primary_spec)
        elif params.consensus_min_support <= 1:
            LOG.info("Consensus support filter disabled (consensus_min_support <= 1).")

    density_norm = build_density_from_regions(labeled, kept_rids, profile, params, out_density_tif)
    _attach_region_density_stats(regions, labeled, density_norm)

    min_density = parse_auto_percentile(params.min_density_spec, density_norm, positive_only=False)
    LOG.info("Min density threshold: %.4f (spec=%s)", min_density, params.min_density_spec)
    return regions, density_norm, pos_thresh, min_density, diagnostics

