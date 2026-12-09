"""Presets and Streamlit session state."""
from __future__ import annotations

import streamlit as st

from mayascan.presets import PRESET_MOUNDS, PRESET_VALUES


def apply_preset_to_session(preset_name: str, *, update_selector: bool = True) -> None:
    values = PRESET_VALUES.get(preset_name, PRESET_VALUES[PRESET_MOUNDS])
    for key, val in values.items():
        st.session_state[key] = val
    if update_selector:
        st.session_state["cfg_preset"] = preset_name


def preset_matches_session(preset_name: str) -> bool:
    values = PRESET_VALUES.get(preset_name, PRESET_VALUES[PRESET_MOUNDS])
    for key, val in values.items():
        cur = st.session_state.get(key)
        if isinstance(val, float):
            try:
                if abs(float(cur) - val) > 1e-9:
                    return False
            except Exception:
                return False
        else:
            if str(cur) != str(val):
                return False
    return True


def current_ui_config_snapshot() -> dict[str, object]:
    keys = [
        "cfg_detector",
        "cfg_mound_min_prominence",
        "cfg_mound_dome_fit",
        "cfg_pos_thresh",
        "cfg_min_density",
        "cfg_density_sigma",
        "cfg_max_slope_deg",
        "cfg_consensus_enabled",
        "cfg_consensus_percentiles",
        "cfg_consensus_min_support",
        "cfg_consensus_radius_m",
        "cfg_min_peak",
        "cfg_min_area_m2",
        "cfg_max_area_m2",
        "cfg_min_extent",
        "cfg_max_aspect",
        "cfg_edge_buffer_m",
        "cfg_min_spacing_m",
        "cfg_min_prominence",
        "cfg_min_compactness",
        "cfg_min_solidity",
        "cfg_cluster_eps",
        "cfg_min_samples",
        "cfg_report_top_n",
        "cfg_label_top_n",
        "cfg_annotation_mode",
        "cfg_resolution_m",
        "cfg_smrf_scalar",
        "cfg_smrf_slope",
        "cfg_smrf_threshold",
        "cfg_smrf_window",
        "cfg_max_peak_offset",
        "cfg_tpi_radius_m",
        "cfg_max_tpi",
        "cfg_detect_depressions",
        "cfg_validate_against",
        "cfg_validate_match_radius_m",
    ]
    out: dict[str, object] = {}
    for key in keys:
        out[key] = st.session_state.get(key)
    return out

