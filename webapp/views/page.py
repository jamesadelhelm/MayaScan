"""Page header and session state."""
from __future__ import annotations

import base64

import streamlit as st

from mayascan.presets import PRESET_BALANCED, PRESET_MIXED, PRESET_STRICT, PRESET_VALUES
from webapp.config import DEMO_BBOX, LOGO_PATH, SCRIPT_PATH
from webapp.preset_state import apply_preset_to_session
from webapp.runs import next_default_run_name, normalize_compare_presets, sanitize_run_name


def render_header() -> None:
    st.set_page_config(page_title="MayaScan", layout="wide")

    st.markdown(
        """
<style>
/* Make sure header never looks clipped across browser chrome/zoom variants */
.block-container { padding-top: clamp(2.0rem, 3vh, 2.4rem) !important; padding-bottom: 2rem; }

/* Sidebar spacing */
section[data-testid="stSidebar"] .block-container { padding-top: 1.4rem !important; }

/* Reduce widget gaps slightly */
div[data-testid="stVerticalBlock"] > div { gap: 0.6rem; }

/* Round code blocks */
pre { border-radius: 12px !important; }

/* Tabs padding */
button[data-baseweb="tab"] { padding-top: 8px; padding-bottom: 8px; }
</style>
""",
        unsafe_allow_html=True,
    )

    # Header
    if LOGO_PATH.exists():
        try:
            logo_b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
            header_icon_html = (
                f"<img src='data:image/svg+xml;base64,{logo_b64}' "
                "alt='MayaScan logo' style='width:78px; height:78px; display:block;'/>"
            )
        except Exception:
            header_icon_html = "<div style='font-size:30px; line-height:1;'>🏛️</div>"
    else:
        header_icon_html = "<div style='font-size:30px; line-height:1;'>🏛️</div>"

    st.markdown(
        f"""
<div style="display:flex; align-items:center; gap:12px; margin:0.35rem 0 0.35rem 0;">
  <div>{header_icon_html}</div>
  <div>
    <div style="font-size:30px; font-weight:800; line-height:1.15;">MayaScan</div>
    <div style="color:#555; font-size:14px; margin-top:3px;">
      Upload a LiDAR tile, run the pipeline, and review results (map + ranked candidates).
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if not SCRIPT_PATH.exists():
        st.error(f"Could not find maya_scan.py at: {SCRIPT_PATH}")
        st.stop()


def init_session_state() -> None:
    if "last_run_dir" not in st.session_state:
        st.session_state.last_run_dir = None
    if "last_cmd" not in st.session_state:
        st.session_state.last_cmd = None
    if "last_logs" not in st.session_state:
        st.session_state.last_logs = ""
    if "zip_ready_for_run" not in st.session_state:
        st.session_state.zip_ready_for_run = None
    if "zip_path" not in st.session_state:
        st.session_state.zip_path = None
    if "is_running" not in st.session_state:
        st.session_state.is_running = False
    if "last_preset_selected" not in st.session_state:
        st.session_state.last_preset_selected = None
    if "last_preset_match" not in st.session_state:
        st.session_state.last_preset_match = None
    if "last_ui_config" not in st.session_state:
        st.session_state.last_ui_config = None
    if "last_compare_summary" not in st.session_state:
        st.session_state.last_compare_summary = None
    if "cfg_portfolio_mode" not in st.session_state:
        st.session_state.cfg_portfolio_mode = False
    if "cfg_bbox" not in st.session_state:
        st.session_state.cfg_bbox = DEMO_BBOX
    if "cfg_annotation_mode" not in st.session_state:
        st.session_state.cfg_annotation_mode = False
    if "cfg_run_name" not in st.session_state:
        st.session_state.cfg_run_name = next_default_run_name()
    if "pending_cfg_run_name" not in st.session_state:
        st.session_state.pending_cfg_run_name = None
    pending_run_name = st.session_state.get("pending_cfg_run_name")
    if isinstance(pending_run_name, str) and pending_run_name.strip():
        st.session_state.cfg_run_name = sanitize_run_name(pending_run_name)
        st.session_state.pending_cfg_run_name = None
    if "cfg_compare_presets" not in st.session_state:
        st.session_state.cfg_compare_presets = [PRESET_BALANCED, PRESET_STRICT]
    if not isinstance(st.session_state.cfg_compare_presets, list):
        st.session_state.cfg_compare_presets = [PRESET_BALANCED, PRESET_STRICT]
    else:
        st.session_state.cfg_compare_presets = normalize_compare_presets(st.session_state.cfg_compare_presets)
        if not st.session_state.cfg_compare_presets:
            st.session_state.cfg_compare_presets = [PRESET_BALANCED, PRESET_STRICT]

    if "cfg_preset" not in st.session_state:
        st.session_state.cfg_preset = PRESET_MIXED
    if "cfg_pos_thresh" not in st.session_state:
        apply_preset_to_session(st.session_state.cfg_preset)
    if "cfg_preset_prev" not in st.session_state:
        st.session_state.cfg_preset_prev = st.session_state.cfg_preset
    for _k, _v in PRESET_VALUES.get(st.session_state.cfg_preset, PRESET_VALUES[PRESET_BALANCED]).items():
        if _k not in st.session_state:
            st.session_state[_k] = _v
