"""The candidate record passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class Candidate:
    cand_id: int
    px_x: float
    px_y: float
    peak_relief_m: float
    mean_relief_m: float
    area_m2: float
    density: float
    extent: float              # bbox fill (0..1)
    aspect: float              # >=1
    consensus_support: int     # number of threshold runs that support this region
    prominence_m: float        # mean relief over region minus local ring mean
    compactness: float         # 4*pi*A/P^2 in [0,1]
    solidity: float            # A / convex_hull_A in [0,1]
    peak_offset_ratio: float   # dist(centroid, peak_pixel) / sqrt(area_pix); low = dome-like
    width_m: float
    height_m: float
    score: float
    lon: float
    lat: float
    cluster_id: int = -1
    dist_to_core_km: Optional[float] = None  # distance to densest candidate within the same cluster
    img_relpath: Optional[str] = None
    feature_type: str = "mound"  # "mound" or "depression"
    # Bounding-box in raster pixel coords (used for polygon export)
    bbox_px_x0: int = 0
    bbox_px_y0: int = 0
    bbox_px_x1: int = 0
    bbox_px_y1: int = 0
    # Prominence detector only: height (m) and radius (m) of the dome fitted on
    # the local quadratic surface, which detection found the candidate ("summit"
    # or "dome"), and the half-height contour as a closed ring of (row, col)
    # pixel-center coordinates.
    dome_m: Optional[float] = None
    dome_radius_m: Optional[float] = None
    detected_by: Optional[str] = None
    footprint_rc: Optional[List[Tuple[float, float]]] = None
    # Prominence detector only: relief (m), the larger of prominence and accepted dome
    # height, which detection thresholds apply to; and footprint regularity in [0, 1].
    # ``score`` is the relief, or relief × regularity with --rank-by-shape.
    relief_m: Optional[float] = None
    regularity: Optional[float] = None
    retention: Optional[float] = None  # share of local relief kept at 2.5 m smoothing (narrow bumps keep little)
    through_ridge: Optional[float] = None  # a ridge running on through the footprint (roads, levees), / own relief
    flank_slope: Optional[float] = None  # steepest slope near the top less the ground's (rock knolls, cut edges)
    likeness: Optional[float] = None  # how likely it is to be a mound by the model in likeness.py, 0 to 1
    linear_m: Optional[float] = None  # linear candidates (detected_by "linear"): fitted ridge height above the ground
    crest_length_m: Optional[float] = None  # ...and the length of its crest
    # What the likeness model read (likeness.feature_row) and the ranking height before the likeness factor,
    # kept so a reviewer's verdicts can re-rank the rest (review.adapted_scores); not exported as columns.
    likeness_features: Optional[Dict[str, float]] = None
    rank_height_m: Optional[float] = None
    point_density: Optional[float] = None  # points per m² gridded around the peak (DTMs built from points); thin data is less certain

