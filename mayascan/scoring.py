"""Candidate filtering and scoring."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from mayascan.candidate import Candidate
from mayascan.params import Params

# Floor values used in score computation to prevent zero/negative inputs to
# power operations. Kept as named constants so the intent is self-documenting.
SCORE_FLOOR_DENSITY: float = 1e-9
SCORE_FLOOR_PEAK: float = 1e-9
SCORE_FLOOR_EXTENT: float = 1e-6
SCORE_FLOOR_CONSENSUS: float = 1.0
SCORE_FLOOR_PROMINENCE: float = 1e-6
SCORE_FLOOR_COMPACTNESS: float = 1e-6
SCORE_FLOOR_SOLIDITY: float = 1e-6
SCORE_FLOOR_AREA: float = 1e-9


def in_edge_buffer(region: Dict[str, Any], buffer_pix: int, shape: Tuple[int, int]) -> bool:
    """
    True when the region's bounding box reaches into the tile-edge buffer.

    Strict inequalities: a bbox touching exactly the buffer boundary is kept.
    """
    if buffer_pix <= 0:
        return False
    h, w = shape
    x0 = int(region.get("x0", 0))
    y0 = int(region.get("y0", 0))
    x1 = int(region.get("x1", w - 1))
    y1 = int(region.get("y1", h - 1))
    return x0 < buffer_pix or y0 < buffer_pix or x1 > (w - 1 - buffer_pix) or y1 > (h - 1 - buffer_pix)


def passes_shape_filters(region: Dict[str, Any], params: Params) -> bool:
    """Minimum/maximum size, relief, and shape thresholds shared by mounds and depressions."""
    area_m2 = float(region["area_m2"])
    return not (
        float(region["peak"]) < params.min_peak_relief_m
        or area_m2 < params.min_area_m2
        or (params.max_area_m2 > 0.0 and area_m2 > params.max_area_m2)
        or float(region["extent"]) < params.min_extent
        or float(region["aspect"]) > params.max_aspect
        or float(region.get("prominence_m", 0.0)) < params.min_prominence_m
        or float(region.get("compactness", 0.0)) < params.min_compactness
        or float(region.get("solidity", 0.0)) < params.min_solidity
    )


def passes_position_filters(region: Dict[str, Any], tpi: np.ndarray, params: Params) -> bool:
    """Reject slope faces (off-center peak) and ridge crests (high TPI). Mounds only."""
    offset = float(region.get("peak_offset_ratio", 0.0))
    if params.max_peak_offset_ratio > 0.0 and offset > params.max_peak_offset_ratio:
        return False
    row = max(0, min(tpi.shape[0] - 1, int(round(float(region["cy"])))))
    col = max(0, min(tpi.shape[1] - 1, int(round(float(region["cx"])))))
    tpi_val = float(tpi[row, col])
    return not (params.max_tpi_m > 0.0 and np.isfinite(tpi_val) and tpi_val > params.max_tpi_m)


def mound_score(region: Dict[str, Any], params: Params) -> float:
    support = int(max(1, int(region.get("consensus_support", 1))))
    return float(
        (max(SCORE_FLOOR_DENSITY, float(region["density_mean"])) ** params.score_density_exp)
        * (max(SCORE_FLOOR_PEAK, float(region["peak"])) ** params.score_peak_exp)
        * (max(SCORE_FLOOR_EXTENT, float(region["extent"])) ** params.score_extent_exp)
        * (max(SCORE_FLOOR_CONSENSUS, float(support)) ** params.score_consensus_exp)
        * (max(SCORE_FLOOR_PROMINENCE, float(region.get("prominence_m", 0.0))) ** params.score_prominence_exp)
        * (max(SCORE_FLOOR_COMPACTNESS, float(region.get("compactness", 0.0))) ** params.score_compactness_exp)
        * (max(SCORE_FLOOR_SOLIDITY, float(region.get("solidity", 0.0))) ** params.score_solidity_exp)
        * (max(SCORE_FLOOR_AREA, float(region["area_m2"])) ** params.score_area_exp)
    )


def depression_score(region: Dict[str, Any], params: Params) -> float:
    return float(
        (max(SCORE_FLOOR_PEAK, float(region["peak"])) ** params.score_peak_exp)
        * (max(SCORE_FLOOR_PROMINENCE, float(region.get("prominence_m", 0.0))) ** params.score_prominence_exp)
        * (max(SCORE_FLOOR_COMPACTNESS, float(region.get("compactness", 0.0))) ** params.score_compactness_exp)
        * (max(SCORE_FLOOR_SOLIDITY, float(region.get("solidity", 0.0))) ** params.score_solidity_exp)
        * (max(SCORE_FLOOR_AREA, float(region["area_m2"])) ** params.score_area_exp)
    )


def candidate_from_region(
    region: Dict[str, Any],
    cand_id: int,
    score: float,
    lon: float,
    lat: float,
    feature_type: str = "mound",
) -> Candidate:
    is_mound = feature_type == "mound"
    return Candidate(
        cand_id=cand_id,
        px_x=float(region["cx"]),
        px_y=float(region["cy"]),
        peak_relief_m=float(region["peak"]),
        mean_relief_m=float(region["mean"]),
        area_m2=float(region["area_m2"]),
        density=float(region.get("density_mean", 0.0)),
        extent=float(region["extent"]),
        aspect=float(region["aspect"]),
        consensus_support=int(max(1, int(region.get("consensus_support", 1)))) if is_mound else 1,
        prominence_m=float(region.get("prominence_m", 0.0)),
        compactness=float(region.get("compactness", 0.0)),
        solidity=float(region.get("solidity", 0.0)),
        peak_offset_ratio=float(region.get("peak_offset_ratio", 0.0)),
        width_m=float(region["width_m"]),
        height_m=float(region["height_m"]),
        score=float(score),
        lon=float(lon),
        lat=float(lat),
        feature_type=feature_type,
        bbox_px_x0=int(region["x0"]),
        bbox_px_y0=int(region["y0"]),
        bbox_px_x1=int(region["x1"]),
        bbox_px_y1=int(region["y1"]),
    )
