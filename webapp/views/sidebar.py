"""Sidebar: inputs, parameters, and run buttons."""
from __future__ import annotations

from types import SimpleNamespace

import streamlit as st

from mayascan.params import DETECTORS
from mayascan.presets import PRESET_VALUES
from mayascan.survey import TILE_ABOVE_KM2, plan_survey
from mayascan.threedep import BBox
from webapp.config import MAX_3DEP_AREA_KM2, MODE_3DEP, MODE_UPLOAD, SOURCE_MODES
from webapp.preset_state import apply_preset_to_session, preset_matches_session
from webapp.runs import list_existing_runs, normalize_compare_presets, resolve_runs_dir, summarize_run_option


def _bbox_feedback(text: str) -> bool:
    """Show the parsed area or the problem; return whether the box can be run."""
    try:
        bbox = BBox.parse(text)
    except ValueError as exc:
        st.caption(f"⚠️ {exc}")
        return False
    if bbox.area_km2 > MAX_3DEP_AREA_KM2:
        st.caption(f"⚠️ {bbox.area_km2:.1f} km² is larger than the {MAX_3DEP_AREA_KM2:g} km² limit.")
        return False
    if bbox.area_km2 > TILE_ABOVE_KM2:
        tiles = len(plan_survey(bbox).tiles)
        st.caption(
            f"{bbox.area_km2:.1f} km², surveyed in {tiles} tiles of 2 km and merged; allow about "
            f"{max(1, round(bbox.area_km2 * 20 / 60))} minutes. Uses the mound prominence detector."
        )
        return True
    st.caption(f"{bbox.area_km2:.2f} km². The download is cached, so reruns on the same box are fast.")
    return True


def render_sidebar() -> SimpleNamespace:
    """Draw the sidebar and return the widget values the page needs."""
    with st.sidebar:
        st.markdown("### 1) Input")
        mode = st.radio("Source", SOURCE_MODES, index=1, horizontal=False)

        uploaded = None
        input_local = ""
        bbox_text = ""
        bbox_ok = False
        if mode == MODE_UPLOAD:
            uploaded = st.file_uploader("LAZ/LAS point cloud or DTM GeoTIFF", type=["laz", "las", "tif", "tiff"])
            st.caption("Saved into `data/lidar/` for this run.")
        elif mode == MODE_3DEP:
            bbox_text = st.text_input(
                "Bounding box (min_lon, min_lat, max_lon, max_lat)",
                key="cfg_bbox",
                help=(
                    "WGS84 degrees, longitude first. In the United States MayaScan finds the USGS 3DEP dataset that "
                    "covers the box and downloads its ground points; in the Netherlands it downloads the AHN DTM "
                    "(CC0), in France IGN's LiDAR HD DTM (Licence Ouverte 2.0), in Scotland and Wales the public-sector LiDAR DTMs (Open Government Licence v3.0), and in Norway Kartverket's 1 m DTM (CC BY 4.0)."
                ),
            )
            bbox_ok = _bbox_feedback(bbox_text)
        else:
            input_local = st.text_input(
                "Local file or folder",
                value="data/lidar/sample.laz",
                help=(
                    "A .laz/.las point cloud or a bare-earth DTM raster (.tif, .vrt, .img, .asc), or a folder of "
                    "either. A folder is surveyed in 2 km tiles and merged into one result. Files in feet or degrees "
                    "are converted to metres."
                ),
            )

        st.divider()
        st.markdown("### 2) Run")
        run_name = st.text_input("Run name", key="cfg_run_name")
        runs_dir = st.text_input("Runs directory", value="runs")
        runs_dir_preview = resolve_runs_dir(runs_dir)

        existing_runs = list_existing_runs(runs_dir_preview)
        run_option_labels = {name: summarize_run_option(runs_dir_preview / name) for name in existing_runs}
        selected_existing_run = st.selectbox(
            "Load existing run",
            options=["(none)"] + existing_runs,
            index=0,
            format_func=lambda name: "(none)" if name == "(none)" else run_option_labels.get(name, name),
            help="Load outputs from a previous run without rerunning the pipeline.",
        )
        if st.button(
            "Load selected run",
            disabled=(selected_existing_run == "(none)" or st.session_state.is_running),
        ):
            loaded_dir = runs_dir_preview / selected_existing_run
            st.session_state.last_run_dir = str(loaded_dir)
            st.session_state.last_cmd = None
            st.session_state.last_logs = ""
            st.session_state.last_preset_selected = None
            st.session_state.last_preset_match = None
            st.session_state.last_ui_config = None
            st.session_state.last_compare_summary = None
            st.session_state.zip_ready_for_run = None
            st.session_state.zip_path = None
            st.success(f"Loaded run: {selected_existing_run}")

        overwrite = st.checkbox(
            "Overwrite run folder",
            value=False,
            help=(
                "If enabled, an existing run folder with the same name is deleted and recreated. "
                "If disabled, MayaScan now auto-generates a unique run name on collision."
            ),
        )
        try_smrf = st.checkbox(
            "Reclassify ground (SMRF)",
            value=False,
            help="Classify ground points with PDAL's SMRF before building the terrain model (DTM). Only needed for files "
            "without a ground class: a classified file is gridded from its own ground points (class 2), which did better "
            "than SMRF on the benchmark. A file with no classification is gridded from the lowest of all its points.",
        )
        if try_smrf:
            with st.expander("SMRF tuning (advanced)", expanded=False):
                smrf_scalar = st.number_input(
                    "SMRF scalar",
                    min_value=0.1, max_value=10.0,
                    value=st.session_state.get("cfg_smrf_scalar", 1.25),
                    step=0.05, key="cfg_smrf_scalar",
                    help="Controls the height threshold scaling. Increase in areas with taller vegetation.",
                )
                smrf_slope = st.number_input(
                    "SMRF slope",
                    min_value=0.01, max_value=1.0,
                    value=st.session_state.get("cfg_smrf_slope", 0.15),
                    step=0.01, key="cfg_smrf_slope",
                    help="Slope filter for ground classification. Lower = stricter on steep terrain.",
                )
                smrf_threshold = st.number_input(
                    "SMRF threshold (m)",
                    min_value=0.05, max_value=5.0,
                    value=st.session_state.get("cfg_smrf_threshold", 0.5),
                    step=0.05, key="cfg_smrf_threshold",
                    help="Height above ground threshold for ground/non-ground classification.",
                )
                smrf_window = st.number_input(
                    "SMRF window (m)",
                    min_value=1.0, max_value=100.0,
                    value=st.session_state.get("cfg_smrf_window", 16.0),
                    step=1.0, key="cfg_smrf_window",
                    help="Moving window size. Larger values help in areas with broad vegetation.",
                )
        else:
            smrf_scalar = st.session_state.get("cfg_smrf_scalar", 1.25)
            smrf_slope = st.session_state.get("cfg_smrf_slope", 0.15)
            smrf_threshold = st.session_state.get("cfg_smrf_threshold", 0.5)
            smrf_window = st.session_state.get("cfg_smrf_window", 16.0)

        resolution_m = st.number_input(
            "DTM resolution (m/pixel)",
            min_value=0.25, max_value=10.0,
            value=st.session_state.get("cfg_resolution_m", 1.0),
            step=0.25, key="cfg_resolution_m",
            help=(
                "Ground model pixel size. Default 1.0 m works well for tiles above ~4 ground pts/m². "
                "Increase to 2–5 m only for very sparse point clouds (<2 pts/m²)."
            ),
        )
        no_html = st.checkbox(
            "Skip HTML report",
            value=False,
            help="If enabled, MayaScan will not generate report.html or cutout image panels.",
        )
        portfolio_mode = st.toggle(
            "Portfolio mode (clean demo view)",
            key="cfg_portfolio_mode",
            help="Hides diagnostics-heavy sections and keeps presentation-focused outputs prominent.",
        )
        annotation_mode = st.toggle(
            "Annotation mode (manual labels)",
            key="cfg_annotation_mode",
            help="Shows analyst-label filters and candidate labeling UI. Keep off for a cleaner review-focused workflow.",
        )

        st.divider()
        st.markdown("### 3) Scientific preset")
        preset_name = st.selectbox(
            "Parameter profile",
            options=list(PRESET_VALUES.keys()),
            key="cfg_preset",
            help="Use presets for reproducible runs, then fine-tune any field below if needed.",
        )
        preset_changed = preset_name != st.session_state.get("cfg_preset_prev")
        if preset_changed:
            apply_preset_to_session(preset_name, update_selector=False)
            st.session_state.cfg_preset_prev = preset_name
            st.success(f"Applied preset automatically: {preset_name}")

        apply_preset_clicked = st.button("Re-apply preset values", width="stretch")
        if apply_preset_clicked:
            apply_preset_to_session(preset_name, update_selector=False)
            st.session_state.cfg_preset_prev = preset_name
            st.success(f"Re-applied preset: {preset_name}")
        preset_match = preset_matches_session(preset_name)
        if preset_match:
            st.caption("Current values match the selected preset.")
        else:
            st.caption("Current values are custom (modified from preset).")

        st.divider()
        st.markdown("### 4) Detection (what becomes a candidate?)")
        detector = st.selectbox(
            "Detector",
            options=list(DETECTORS),
            key="cfg_detector",
            format_func=lambda d: {"prominence": "Mound prominence (recommended)", "lrm": "Local relief threshold (LRM)"}.get(d, d),
            help=(
                "Mound prominence measures every summit by how far it stands above the saddle joining it to "
                "higher ground, which ignores bluff spurs and ridge noses. On mapped mounds at 27 US sites it "
                "found several times as many as the LRM detector. LRM is the original detector."
            ),
        )
        mound_min_prominence = st.number_input(
            "Minimum prominence (m)",
            min_value=0.05,
            max_value=10.0,
            step=0.05,
            key="cfg_mound_min_prominence",
            disabled=detector != "prominence",
            help=(
                "Report candidates that stand at least this high above their saddle, or above the slope fitted "
                "around them. Lower finds smaller mounds and more noise."
            ),
        )
        mound_dome_fit = st.number_input(
            "Mounds on slopes: dome fit",
            min_value=0.0,
            max_value=50.0,
            step=0.5,
            key="cfg_mound_dome_fit",
            disabled=detector != "prominence",
            help=(
                "Finds mounds on hillslopes and ridge crests by fitting a dome above the surrounding slope. "
                "A dome counts when its height is at least this many times the roughness of the fit. "
                "Lower finds more, with more false positives; 0 turns it off."
            ),
        )
        edge_buffer_m = st.number_input(
            "Tile-edge exclusion buffer (m)",
            min_value=0.0,
            max_value=200.0,
            key="cfg_edge_buffer_m",
            step=1.0,
            help=(
                "Drops regions near tile boundaries where partial cutoffs create artifacts. "
                "Set to 0 to disable."
            ),
        )
        with st.expander("LRM detector settings", expanded=detector == "lrm"):
            if detector != "lrm":
                st.caption("Used only when the detector is LRM.")
            pos_thresh = st.text_input(
                "Relief threshold (auto percentile or meters)",
                key="cfg_pos_thresh",
                help=(
                    "Controls how strong a terrain bump must be (in the Local Relief Model) to become a candidate.\n\n"
                    "Examples:\n"
                    "- `auto:p96` = use the 96th percentile of positive relief values in this tile\n"
                    "- `0.25` = fixed 0.25 m relief threshold"
                ),
            )
            min_density = st.text_input(
                "Neighborhood density threshold (auto percentile or 0–1)",
                key="cfg_min_density",
                help=(
                    "After candidates are detected, MayaScan builds a smoothed “feature density” raster.\n"
                    "This removes isolated noise and keeps candidates in locally feature-rich zones.\n\n"
                    "Examples:\n"
                    "- `auto:p60` = keep candidates above the 60th percentile density\n"
                    "- `0.12` = keep candidates where density ≥ 0.12"
                ),
            )
            density_sigma = st.number_input(
                "Density smoothing scale (pixels)",
                min_value=1.0,
                max_value=500.0,
                key="cfg_density_sigma",
                step=1.0,
                help="Smoothing radius for density. Bigger = settlement-scale patterns; smaller = more local sensitivity.",
            )
            max_slope_deg = st.number_input(
                "Maximum region slope q75 (degrees)",
                min_value=0.0,
                max_value=89.0,
                key="cfg_max_slope_deg",
                step=0.5,
                help=(
                    "Candidate regions are rejected if their 75th-percentile slope exceeds this value. "
                    "Lower values suppress steep-slope artifacts."
                ),
            )
            consensus_enabled = st.checkbox(
                "Enable multi-threshold consensus",
                key="cfg_consensus_enabled",
                help=(
                    "Runs candidate extraction across multiple positive-relief thresholds and keeps regions "
                    "supported by repeated detections."
                ),
            )
            consensus_percentiles = st.text_input(
                "Consensus relief percentiles (comma-separated)",
                key="cfg_consensus_percentiles",
                disabled=not consensus_enabled,
                help="Example: `95,96,97`.",
            )
            consensus_min_support = st.number_input(
                "Consensus minimum support",
                min_value=1,
                max_value=10,
                key="cfg_consensus_min_support",
                step=1,
                disabled=not consensus_enabled,
                help="Minimum number of threshold runs that must support a candidate region.",
            )
            consensus_radius_m = st.number_input(
                "Consensus match radius (m)",
                min_value=0.0,
                max_value=100.0,
                key="cfg_consensus_radius_m",
                step=1.0,
                disabled=not consensus_enabled,
                help="Center-distance radius used to match detections across threshold runs.",
            )

            st.markdown("**Shape cleanup**")
            min_peak = st.number_input(
                "Minimum peak relief (m)",
                min_value=0.0,
                max_value=5.0,
                key="cfg_min_peak",
                step=0.05,
                help="Drops candidates whose strongest relief peak is below this (often tiny terrain wiggles).",
            )
            min_area_m2 = st.number_input(
                "Minimum footprint area (m²)",
                min_value=0.0,
                max_value=5000.0,
                key="cfg_min_area_m2",
                step=1.0,
                help="Drops very small candidate patches (area in square meters).",
            )
            max_area_m2 = st.number_input(
                "Maximum footprint area (m²)",
                min_value=0.0,
                max_value=50000.0,
                key="cfg_max_area_m2",
                step=10.0,
                help=(
                    "Drops very large regions that are often broad terrain trends, ridges, or merged artifacts. "
                    "Set to 0 to disable."
                ),
            )
            min_extent = st.number_input(
                "Minimum extent (0–1)",
                min_value=0.0,
                max_value=1.0,
                key="cfg_min_extent",
                step=0.01,
                help="Extent = area / bounding-box-area. Higher = more coherent; lower often = thin/noisy ridges.",
            )
            max_aspect = st.number_input(
                "Maximum elongation (≥1)",
                min_value=1.0,
                max_value=50.0,
                key="cfg_max_aspect",
                step=0.1,
                help="Elongation = max(width/height, height/width). High values are long/skinny shapes (often ridges/edges/artifacts).",
            )
            min_spacing_m = st.number_input(
                "Minimum candidate spacing (m)",
                min_value=0.0,
                max_value=500.0,
                key="cfg_min_spacing_m",
                step=1.0,
                help=(
                    "Score-ordered de-dup radius. Keeps the highest score within each local neighborhood. "
                    "Set to 0 to disable."
                ),
            )
            min_prominence = st.number_input(
                "Minimum local prominence (m)",
                min_value=0.0,
                max_value=5.0,
                key="cfg_min_prominence",
                step=0.01,
                help=(
                    "Prominence compares region mean relief to a surrounding ring. "
                    "Higher values suppress broad background trends and ridge-like artifacts."
                ),
            )
            min_compactness = st.number_input(
                "Minimum compactness (0–1)",
                min_value=0.0,
                max_value=1.0,
                key="cfg_min_compactness",
                step=0.01,
                help=(
                    "Compactness = 4*pi*Area / Perimeter^2. "
                    "Lower values are line-like features (often drainage/ridges)."
                ),
            )
            min_solidity = st.number_input(
                "Minimum solidity (0–1)",
                min_value=0.0,
                max_value=1.0,
                key="cfg_min_solidity",
                step=0.01,
                help=(
                    "Solidity = Area / Convex Hull Area. "
                    "Lower values are fragmented or highly irregular features."
                ),
            )
            max_peak_offset = st.number_input(
                "Maximum peak offset ratio (0 = disabled)",
                min_value=0.0,
                max_value=3.0,
                value=st.session_state.get("cfg_max_peak_offset", 0.60),
                step=0.05,
                key="cfg_max_peak_offset",
                help=(
                    "Peak offset ratio = distance(centroid → LRM peak pixel) / sqrt(area_pixels). "
                    "Low values (< 0.5) characterize dome-shaped mounds with a central high point. "
                    "High values suggest ridge segments, tree-throw mounds, or edge artifacts. "
                    "Set to 0 to disable. Suggested starting point: 0.65."
                ),
            )
            max_tpi = st.number_input(
                "Maximum TPI at candidate (0 = disabled)",
                min_value=0.0,
                max_value=20.0,
                value=st.session_state.get("cfg_max_tpi", 2.0),
                step=0.25,
                key="cfg_max_tpi",
                help=(
                    "Topographic Position Index (TPI) = elevation at the candidate centroid minus the "
                    "mean elevation within the TPI radius. Ridge crests and hilltops score > 2 m; "
                    "candidates on flat or gently rolling terrain score < 0.5 m. "
                    "Enable (e.g. 2.0) to suppress false positives from natural ridges. "
                    "Set to 0 to disable — recommended for hilly terrain where real sites occupy hilltops."
                ),
            )
            tpi_radius_m = st.number_input(
                "TPI radius (m)",
                min_value=10.0,
                max_value=500.0,
                value=st.session_state.get("cfg_tpi_radius_m", 50.0),
                step=10.0,
                key="cfg_tpi_radius_m",
                help="Neighbourhood radius used to compute TPI. Larger values capture broader topographic context.",
            )

        st.divider()
        st.markdown("### 5) Clustering (settlement patterns)")
        cluster_eps = st.text_input("Cluster radius (m)", key="cfg_cluster_eps", help="DBSCAN radius. Use `auto` or a number like `150`.")
        min_samples = st.number_input("Min candidates per cluster", min_value=1, max_value=50, key="cfg_min_samples", step=1)

        st.divider()
        st.markdown("### 6) Outputs")
        report_top_n = st.number_input("Featured candidates (Top N)", min_value=1, max_value=500, key="cfg_report_top_n", step=1)
        label_top_n = st.number_input("KML labeled points (Top N)", min_value=0, max_value=5000, key="cfg_label_top_n", step=5)

        st.divider()
        st.markdown("### 7) Depression detection (optional)")
        st.caption(
            "Run a second pass on the inverted LRM to detect negative-relief features: aguadas (reservoirs), "
            "plazas, quarries, and borrow pits. Depression candidates appear with a dashed blue marker (▼) in the report."
        )
        detect_depressions = st.checkbox(
            "Detect depressions",
            value=st.session_state.get("cfg_detect_depressions", False),
            key="cfg_detect_depressions",
            help="Inverts the LRM and runs the detection pipeline again to find bowl-shaped negative-relief features.",
        )

        st.divider()
        st.markdown("### 8) Validation (optional)")
        st.caption(
            "Provide a CSV (columns: name,lat,lon) or GeoJSON (Point features) with known archaeological "
            "site locations to measure recall. The HTML report will show a validation KPI bar and per-site markers."
        )
        validate_against = st.text_input(
            "Known sites file (path or leave blank)",
            value=st.session_state.get("cfg_validate_against", ""),
            key="cfg_validate_against",
            placeholder="data/known_sites.csv",
            help=(
                "Path to a CSV with columns name,lat,lon or a GeoJSON FeatureCollection of Point features. "
                "Relative paths are resolved from the MayaScan project root."
            ),
        )
        validate_match_radius_m = st.number_input(
            "Match radius (m)",
            min_value=1.0, max_value=500.0,
            value=st.session_state.get("cfg_validate_match_radius_m", 25.0),
            step=5.0, key="cfg_validate_match_radius_m",
            help=(
                "A candidate counts as a hit if its centroid is within this radius of a known site. "
                "25 m is appropriate for structure-level matching at 1 m resolution."
            ),
        )

        st.divider()
        if mode == MODE_UPLOAD:
            input_ready = uploaded is not None
        elif mode == MODE_3DEP:
            input_ready = bbox_ok
        else:
            input_ready = bool(str(input_local).strip())
        if not input_ready:
            if mode == MODE_UPLOAD:
                st.caption("Upload a point cloud or DTM file to enable run actions.")
            elif mode == MODE_3DEP:
                st.caption("Enter a valid bounding box to enable run actions.")
            else:
                st.caption("Enter a local input path to enable run actions.")

        run_btn = st.button(
            "▶ Run MayaScan",
            type="primary",
            key="run_mayascan_btn",
            disabled=st.session_state.is_running or not input_ready,
        )
        st.markdown("### 9) Compare presets")
        compare_presets = st.multiselect(
            "Presets to compare",
            options=list(PRESET_VALUES.keys()),
            key="cfg_compare_presets",
            help="Runs each selected preset on the same input tile and summarizes differences.",
        )
        compare_presets = normalize_compare_presets(compare_presets)
        compare_count = len(compare_presets)
        st.caption(f"{compare_count} preset{'s' if compare_count != 1 else ''} selected.")
        if compare_count < 2:
            st.caption("Select at least two presets to enable comparison.")
        compare_btn = st.button(
            "▶ Run preset comparison",
            key="run_preset_compare_btn",
            disabled=st.session_state.is_running or compare_count < 2 or not input_ready,
            help="Select at least two presets to enable comparison.",
        )
        if st.session_state.is_running:
            st.caption("Run in progress... open `Run details` for live progress.")

    return SimpleNamespace(
        annotation_mode=annotation_mode,
        bbox=bbox_text,
        cluster_eps=cluster_eps,
        compare_btn=compare_btn,
        compare_presets=compare_presets,
        consensus_enabled=consensus_enabled,
        consensus_min_support=consensus_min_support,
        consensus_percentiles=consensus_percentiles,
        consensus_radius_m=consensus_radius_m,
        density_sigma=density_sigma,
        detect_depressions=detect_depressions,
        detector=detector,
        edge_buffer_m=edge_buffer_m,
        input_local=input_local,
        input_ready=input_ready,
        label_top_n=label_top_n,
        max_area_m2=max_area_m2,
        max_aspect=max_aspect,
        max_peak_offset=max_peak_offset,
        max_slope_deg=max_slope_deg,
        max_tpi=max_tpi,
        min_area_m2=min_area_m2,
        min_compactness=min_compactness,
        min_density=min_density,
        min_extent=min_extent,
        min_peak=min_peak,
        min_prominence=min_prominence,
        mound_min_prominence=mound_min_prominence,
        mound_dome_fit=mound_dome_fit,
        min_samples=min_samples,
        min_solidity=min_solidity,
        min_spacing_m=min_spacing_m,
        mode=mode,
        no_html=no_html,
        overwrite=overwrite,
        portfolio_mode=portfolio_mode,
        pos_thresh=pos_thresh,
        preset_match=preset_match,
        preset_name=preset_name,
        report_top_n=report_top_n,
        resolution_m=resolution_m,
        run_btn=run_btn,
        run_name=run_name,
        runs_dir=runs_dir,
        smrf_scalar=smrf_scalar,
        smrf_slope=smrf_slope,
        smrf_threshold=smrf_threshold,
        smrf_window=smrf_window,
        tpi_radius_m=tpi_radius_m,
        try_smrf=try_smrf,
        uploaded=uploaded,
        validate_against=validate_against,
        validate_match_radius_m=validate_match_radius_m,
    )
