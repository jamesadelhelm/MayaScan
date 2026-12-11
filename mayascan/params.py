"""Pipeline parameters and their defaults."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

DETECTORS = ("prominence", "lrm")


@dataclass
class Params:
    dtm_resolution_m: float = 1.0
    dtm_sparse_fill: bool = True  # fill cells sparse ground leaves empty (pointcloud.fill_sparse_cells); False: --no-sparse-fill

    # SMRF ground-classification parameters (used only when --try-smrf is set).
    # Defaults match PDAL recommendations for low-relief tropical terrain.
    # Increase smrf_scalar / smrf_slope for rougher terrain; decrease smrf_window
    # for denser vegetation or finer detail.
    smrf_scalar: float = 1.25
    smrf_slope: float = 0.15
    smrf_threshold: float = 0.5
    smrf_window: float = 16.0

    # Mound detector. "prominence" ranks summits by how far they stand above the
    # saddle joining them to higher ground, and adds mounds on slopes found by
    # fitting a dome on a quadratic surface (see mayascan/mounds.py).
    # "lrm" is the original local-relief-threshold detector configured below.
    detector: str = "prominence"
    mound_min_prominence_m: float = 0.3
    mound_dome_fit: float = 6.0  # dome height / fit roughness needed; 0 turns dome detection off
    mound_linear_fit: float = 6.0  # linear ridge height / fit roughness needed; 0 turns linear detection off
    mound_min_retention: float = 0.0  # drop candidates keeping less local relief at 2.5 m smoothing (0.3: rough ground); 0 = off
    mound_shape_ranking: bool = False  # True ranks by relief × footprint regularity (--rank-by-shape)
    mound_ridge_demotion: bool = True  # rank candidates on longer ridges (roads, levees) lower; False: --rank-by-height
    mound_steep_demotion: bool = True  # rank steep-faced tops (knolls, boulders) lower; False: --rank-by-height
    mound_likeness_ranking: bool = True  # rank by height × likeness of being a mound; False: --rank-by-height

    # Multi-scale LRM sigmas (pixels)
    lrm_sigmas_small: Tuple[float, ...] = (1.0, 2.0)
    lrm_sigmas_large: Tuple[float, ...] = (8.0, 12.0, 16.0)

    # Candidate detection
    pos_relief_threshold_spec: str = "auto:p96"
    consensus_enabled: bool = True
    consensus_percentiles: Tuple[float, ...] = (95.0, 96.0, 97.0)
    consensus_min_support: int = 2
    consensus_match_radius_m: float = 12.0
    min_region_pixels: int = 20
    morph_open_iters: int = 1
    morph_close_iters: int = 1
    # Region-level terrain filter: drop regions whose slope q75 exceeds this.
    max_slope_deg: float = 20.0

    # Density
    density_sigma_pix: float = 40.0
    min_density_spec: str = "auto:p60"

    # Post-filters (shape/physics)
    min_peak_relief_m: float = 0.30        # Maya residential platforms: 0.2–0.8 m
    min_area_m2: float = 25.0              # e.g. 30
    max_area_m2: float = 1200.0            # upper bound to suppress very large terrain blobs (<=0 disables)
    min_extent: float = 0.38               # bbox fill, 0..1 (e.g. 0.35)
    max_aspect: float = 3.5                # width/height or height/width (e.g. 4.0)
    edge_buffer_m: float = 10.0            # drop regions touching tile edge within this distance
    min_candidate_spacing_m: float = 15.0  # score-ordered de-dup spacing between candidate centers
    prominence_ring_pixels: int = 6        # ring width (pixels) for local prominence estimate
    min_prominence_m: float = 0.10         # region mean relief - local ring mean relief
    min_compactness: float = 0.20          # 4*pi*A/P^2 in [0,1], lower = line-like
    min_solidity: float = 0.50             # A / convex_hull_A in [0,1], lower = fragmented/linear
    max_peak_offset_ratio: float = 0.60   # dist(centroid→peak)/sqrt(area_pix); >0.6 ≈ ridge/slope face

    # Topographic Position Index — suppresses ridge-crest false positives
    tpi_radius_m: float = 50.0            # neighbourhood radius; larger = coarser regional context
    max_tpi_m: float = 0.0               # 0 = disabled; ridge crests score >2 m, flat terrain <0.5 m

    # Depression detection (aguadas, plazas, quarries — negative-relief features)
    detect_depressions: bool = False
    neg_relief_threshold_spec: str = "auto:p96"   # applied to -LRM
    min_depression_depth_m: float = 0.20           # minimum absolute depth (equiv of min_peak for mounds)

    # Clustering
    cluster_eps_m: float = 150.0
    cluster_eps_mode: str = "auto"  # "auto" or "fixed"
    cluster_min_samples: int = 4

    # Outputs
    kml_label_top_n: int = 50
    report_top_n: int = 25

    # Terrain visualizations written to views/ (hillshade, slope, sky-view factor, openness)
    terrain_views: bool = True
    view_radius_m: float = 10.0
    view_directions: int = 16

    # Cutouts / HTML
    html_report: bool = True
    cutout_size_m: float = 140.0  # square window width in meters
    cutout_dpi: int = 160

    # Score
    # score = density^a * peak_relief^b * extent^c * consensus_support^d * prominence^e * compactness^f * solidity^g * area_m2^h
    score_density_exp: float = 1.0
    score_peak_exp: float = 1.0
    score_extent_exp: float = 0.35
    score_consensus_exp: float = 0.40
    score_prominence_exp: float = 0.75
    score_compactness_exp: float = 0.20
    score_solidity_exp: float = 0.20
    score_area_exp: float = 0.50

