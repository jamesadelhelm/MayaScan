"""Detection presets shared by the Streamlit app and the benchmarks.

The mound-prominence preset is the one measured on mapped US mounds (see
docs/VALIDATION.md). The LRM presets configure the original detector; their
values are heuristic starting points that have not been calibrated against
surveyed archaeological features.
"""
from __future__ import annotations

PRESET_MOUNDS = "Mound prominence (Recommended)"
PRESET_BALANCED = "LRM: Balanced"
PRESET_STRICT = "LRM: Strict (Low false positives)"
PRESET_EXPLORATORY = "LRM: Exploratory (High recall)"
PRESET_KARST = "LRM: Karst / Low-relief terrain"
PRESET_MIXED = "LRM: Demo / Mixed terrain"

PRESET_VALUES: dict[str, dict[str, object]] = {
    PRESET_BALANCED: {
        "cfg_detector": "lrm",
        "cfg_mound_min_prominence": 0.30,
        "cfg_pos_thresh": "auto:p96",
        "cfg_min_density": "auto:p60",
        "cfg_density_sigma": 40.0,
        "cfg_max_slope_deg": 20.0,
        "cfg_consensus_enabled": True,
        "cfg_consensus_percentiles": "95,96,97",
        "cfg_consensus_min_support": 2,
        "cfg_consensus_radius_m": 12.0,
        "cfg_min_peak": 0.30,
        "cfg_min_area_m2": 25.0,
        "cfg_max_area_m2": 1200.0,
        "cfg_min_extent": 0.38,
        "cfg_max_aspect": 3.5,
        "cfg_edge_buffer_m": 10.0,
        "cfg_min_spacing_m": 15.0,
        "cfg_min_prominence": 0.10,
        "cfg_min_compactness": 0.20,
        "cfg_min_solidity": 0.50,
        "cfg_max_peak_offset": 0.60,
        "cfg_tpi_radius_m": 50.0,
        "cfg_max_tpi": 2.0,
        "cfg_cluster_eps": "auto",
        "cfg_min_samples": 4,
        "cfg_report_top_n": 30,
        "cfg_label_top_n": 60,
    },
    PRESET_STRICT: {
        "cfg_pos_thresh": "auto:p97",
        "cfg_min_density": "auto:p65",
        "cfg_density_sigma": 45.0,
        "cfg_max_slope_deg": 18.0,
        "cfg_consensus_enabled": True,
        "cfg_consensus_percentiles": "95,96,97",
        "cfg_consensus_min_support": 2,
        "cfg_consensus_radius_m": 10.0,
        "cfg_min_peak": 0.60,
        "cfg_min_area_m2": 35.0,
        "cfg_max_area_m2": 900.0,
        "cfg_min_extent": 0.42,
        "cfg_max_aspect": 3.0,
        "cfg_edge_buffer_m": 12.0,
        "cfg_min_spacing_m": 18.0,
        "cfg_min_prominence": 0.14,
        "cfg_min_compactness": 0.22,
        "cfg_min_solidity": 0.58,
        "cfg_max_peak_offset": 0.50,
        "cfg_tpi_radius_m": 50.0,
        "cfg_max_tpi": 1.5,
        "cfg_cluster_eps": "auto",
        "cfg_min_samples": 5,
        "cfg_report_top_n": 30,
        "cfg_label_top_n": 60,
    },
    PRESET_EXPLORATORY: {
        "cfg_pos_thresh": "auto:p95",
        "cfg_min_density": "auto:p50",
        "cfg_density_sigma": 35.0,
        "cfg_max_slope_deg": 22.0,
        "cfg_consensus_enabled": True,
        "cfg_consensus_percentiles": "94,95,96",
        "cfg_consensus_min_support": 2,
        "cfg_consensus_radius_m": 14.0,
        "cfg_min_peak": 0.35,
        "cfg_min_area_m2": 15.0,
        "cfg_max_area_m2": 1800.0,
        "cfg_min_extent": 0.30,
        "cfg_max_aspect": 4.5,
        "cfg_edge_buffer_m": 8.0,
        "cfg_min_spacing_m": 10.0,
        "cfg_min_prominence": 0.05,
        "cfg_min_compactness": 0.12,
        "cfg_min_solidity": 0.40,
        "cfg_max_peak_offset": 0.70,
        "cfg_tpi_radius_m": 50.0,
        "cfg_max_tpi": 0.0,
        "cfg_cluster_eps": "auto",
        "cfg_min_samples": 3,
        "cfg_report_top_n": 30,
        "cfg_label_top_n": 60,
    },
    PRESET_KARST: {
        # Intended for low-relief karst plateaux: subtle structures (0.2–0.5 m),
        # sinkhole noise in the LRM, irregular platform shapes.
        "cfg_pos_thresh": "auto:p94",
        "cfg_min_density": "auto:p50",
        "cfg_density_sigma": 30.0,
        "cfg_max_slope_deg": 20.0,
        "cfg_consensus_enabled": True,
        "cfg_consensus_percentiles": "93,94,95",
        "cfg_consensus_min_support": 2,
        "cfg_consensus_radius_m": 12.0,
        "cfg_min_peak": 0.28,
        "cfg_min_area_m2": 15.0,
        "cfg_max_area_m2": 2000.0,
        "cfg_min_extent": 0.30,
        "cfg_max_aspect": 4.0,
        "cfg_edge_buffer_m": 8.0,
        "cfg_min_spacing_m": 10.0,
        "cfg_min_prominence": 0.04,
        "cfg_min_compactness": 0.12,
        "cfg_min_solidity": 0.45,
        "cfg_max_peak_offset": 0.65,
        "cfg_tpi_radius_m": 50.0,
        "cfg_max_tpi": 0.0,      # disabled — karst creates confusing local TPI
        "cfg_cluster_eps": "auto",
        "cfg_min_samples": 3,
        "cfg_report_top_n": 30,
        "cfg_label_top_n": 60,
    },
}

# Fixed relief threshold for tiles that mix flat ground with steep bluffs, where
# percentile thresholds are dominated by the slopes. Used for the bundled tile.
PRESET_VALUES[PRESET_MIXED] = {
    **PRESET_VALUES[PRESET_BALANCED],
    "cfg_pos_thresh": "0.35",
    "cfg_min_density": "0",
    "cfg_min_peak": 0.20,
    "cfg_max_tpi": 0.0,
}

# Every LRM preset uses the LRM detector; the recommended preset switches to the
# prominence detector and keeps Balanced values for the (unused) LRM fields.
for _name, _values in PRESET_VALUES.items():
    _values.setdefault("cfg_detector", "lrm")
    _values.setdefault("cfg_mound_min_prominence", 0.30)
    _values.setdefault("cfg_mound_dome_fit", 6.0)
PRESET_VALUES = {
    PRESET_MOUNDS: {**PRESET_VALUES[PRESET_BALANCED], "cfg_detector": "prominence"},
    **PRESET_VALUES,
}
