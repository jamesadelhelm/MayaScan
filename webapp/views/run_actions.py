"""Running the pipeline from the sidebar buttons."""
from __future__ import annotations

import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

from mayascan.presets import PRESET_BALANCED, PRESET_MOUNDS, PRESET_VALUES
from webapp.command import build_cmd
from webapp.config import REPO_ROOT
from webapp.input_checks import parse_consensus_percentiles_csv, validate_auto_or_numeric, validate_cluster_eps
from webapp.log_parsing import parse_step_from_log_line
from webapp.preset_state import current_ui_config_snapshot
from webapp.quality import run_failure_hints
from webapp.runs import (
    next_default_run_name,
    next_unique_run_name,
    normalize_compare_presets,
    preset_slug,
    read_run_summary,
    resolve_runs_dir,
    resolve_source_args,
    sanitize_run_name,
    unique_stamp,
    write_preset_compare_artifacts,
)
from webapp.ui import render_hint_block


def run_from_ui(ui: SimpleNamespace, tab_runlogs):
    st.session_state.last_compare_summary = None
    runs_dir_path = resolve_runs_dir(ui.runs_dir)
    runs_dir_path.mkdir(parents=True, exist_ok=True)

    safe_run_name = sanitize_run_name(ui.run_name)
    if safe_run_name != ui.run_name.strip():
        st.warning(f"Run name sanitized to `{safe_run_name}` for filesystem safety.")

    pos_thresh_spec = ui.pos_thresh.strip()
    min_density_spec = ui.min_density.strip()
    cluster_eps_spec = ui.cluster_eps.strip()
    consensus_percentiles_spec = str(ui.consensus_percentiles).strip()

    errors: list[str] = []
    ok, err = validate_auto_or_numeric(
        pos_thresh_spec,
        field_name="Relief threshold",
        min_value=0.0,
    )
    if not ok and err:
        errors.append(err)

    ok, err = validate_auto_or_numeric(
        min_density_spec,
        field_name="Neighborhood density threshold",
        min_value=0.0,
        max_value=1.0,
    )
    if not ok and err:
        errors.append(err)

    ok, err = validate_cluster_eps(cluster_eps_spec)
    if not ok and err:
        errors.append(err)

    consensus_vals: list[float] | None = None
    if ui.consensus_enabled:
        consensus_vals, err = parse_consensus_percentiles_csv(consensus_percentiles_spec)
        if err:
            errors.append(err)
        if int(ui.consensus_min_support) < 1:
            errors.append("Consensus minimum support must be >= 1.")
        if float(ui.consensus_radius_m) < 0.0:
            errors.append("Consensus match radius (m) must be >= 0.")
    if float(ui.max_area_m2) > 0.0 and float(ui.max_area_m2) < float(ui.min_area_m2):
        errors.append("Maximum footprint area (m²) must be >= minimum footprint area, or 0 to disable.")

    if errors:
        for e in errors:
            st.error(e)
        render_hint_block(
            "Parameter validation failed.",
            [
                "Use `auto:pNN` (example: `auto:p96`) or a numeric value.",
                "For density, numeric values must stay between 0 and 1.",
                "For cluster radius, use `auto` or a positive number in meters.",
                "For consensus percentiles, use comma-separated values in [0,100] (example: `95,96,97`).",
            ],
            level="warning",
        )
        return None, None, None

    if cluster_eps_spec.lower() == "auto":
        cluster_eps_spec = "auto"
    if ui.consensus_enabled and consensus_vals is not None:
        consensus_percentiles_spec = ",".join(f"{v:g}" for v in consensus_vals)

    source_args = resolve_source_args(ui.mode, ui.uploaded, ui.input_local, ui.bbox)
    if source_args is None:
        return None, None, None

    run_dir = runs_dir_path / safe_run_name
    if run_dir.exists() and not ui.overwrite:
        auto_name = next_unique_run_name(runs_dir_path, safe_run_name)
        st.warning(
            "Run folder already exists for this name. "
            f"Auto-switching to `{auto_name}` so you can run again."
        )
        safe_run_name = auto_name
        run_dir = runs_dir_path / safe_run_name
        st.session_state.pending_cfg_run_name = safe_run_name

    cmd = build_cmd(
        source_args=source_args,
        run_name=safe_run_name,
        runs_dir=runs_dir_path,
        overwrite=ui.overwrite,
        try_smrf=ui.try_smrf,
        detector=str(ui.detector),
        mound_min_prominence=float(ui.mound_min_prominence),
        mound_dome_fit=float(ui.mound_dome_fit),
        pos_thresh=pos_thresh_spec,
        min_density=min_density_spec,
        density_sigma=float(ui.density_sigma),
        max_slope_deg=float(ui.max_slope_deg),
        consensus_enabled=bool(ui.consensus_enabled),
        consensus_percentiles=consensus_percentiles_spec,
        consensus_min_support=int(ui.consensus_min_support),
        consensus_radius_m=float(ui.consensus_radius_m),
        min_peak=float(ui.min_peak),
        min_area_m2=float(ui.min_area_m2),
        max_area_m2=float(ui.max_area_m2),
        min_extent=float(ui.min_extent),
        max_aspect=float(ui.max_aspect),
        edge_buffer_m=float(ui.edge_buffer_m),
        min_spacing_m=float(ui.min_spacing_m),
        min_prominence=float(ui.min_prominence),
        min_compactness=float(ui.min_compactness),
        min_solidity=float(ui.min_solidity),
        cluster_eps=cluster_eps_spec,
        min_samples=int(ui.min_samples),
        report_top_n=int(ui.report_top_n),
        label_top_n=int(ui.label_top_n),
        no_html=ui.no_html,
        resolution_m=float(ui.resolution_m),
        smrf_scalar=float(ui.smrf_scalar),
        smrf_slope=float(ui.smrf_slope),
        smrf_threshold=float(ui.smrf_threshold),
        smrf_window=float(ui.smrf_window),
        max_peak_offset=float(ui.max_peak_offset),
        tpi_radius_m=float(ui.tpi_radius_m),
        max_tpi=float(ui.max_tpi),
        detect_depressions=bool(ui.detect_depressions),
        validate_against=str(ui.validate_against),
        validate_match_radius_m=float(ui.validate_match_radius_m),
    )

    st.session_state.last_run_dir = str(run_dir)
    st.session_state.last_cmd = cmd
    st.session_state.last_preset_selected = ui.preset_name
    st.session_state.last_preset_match = bool(ui.preset_match)
    st.session_state.last_ui_config = current_ui_config_snapshot()
    st.session_state.last_compare_summary = None
    st.session_state.zip_ready_for_run = None
    st.session_state.zip_path = None

    log_lines = []
    with tab_runlogs:
        st.markdown("### Run")
        if ui.portfolio_mode:
            st.caption("Portfolio mode is on. Live diagnostics are hidden for a cleaner presentation.")
        else:
            st.caption("When finished, switch to **Results** to review the map, candidates, and report.")
            with st.expander("Command", expanded=False):
                st.code(" ".join(cmd), language="bash")

        status = st.empty()
        status.info("🏛️ Scanning terrain…")
        progress_bar = st.progress(0.02)
        log_box = None
        if not ui.portfolio_mode:
            with st.expander("Live logs", expanded=True):
                log_box = st.empty()

        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        while True:
            line = proc.stdout.readline() if proc.stdout else ""
            if line:
                log_lines.append(line.rstrip("\n"))
                if log_box is not None:
                    tail = "\n".join(log_lines[-450:])
                    log_box.code(tail, language="text")
                step_info = parse_step_from_log_line(line.rstrip("\n"))
                if step_info:
                    step_idx, step_title = step_info
                    # maya_scan has step 0..7
                    frac = max(0.05, min(0.95, float(step_idx + 1) / 8.0))
                    progress_bar.progress(frac)
                    status.info(f"🏛️ Step {step_idx}: {step_title}")
            if line == "" and proc.poll() is not None:
                break
            time.sleep(0.01)

        rc = proc.returncode

    st.session_state.last_logs = "\n".join(log_lines)

    with tab_runlogs:
        if rc == 0:
            progress_bar.progress(1.0)
            status.success(f"Done ✅  Output folder: {run_dir}")
            st.session_state.pending_cfg_run_name = next_default_run_name()
        else:
            status.error(f"Failed ❌  Exit code: {rc}")
            render_hint_block("Run failed. Try these fixes:", run_failure_hints(st.session_state.last_logs), level="error")

    return run_dir, runs_dir_path, cmd


def compare_from_ui(ui: SimpleNamespace, tab_runlogs, selected_compare_presets: list[str]):
    st.session_state.last_compare_summary = None
    runs_dir_path = resolve_runs_dir(ui.runs_dir)
    runs_dir_path.mkdir(parents=True, exist_ok=True)

    selected_compare_presets = normalize_compare_presets(selected_compare_presets)
    if len(selected_compare_presets) < 2:
        fallback = normalize_compare_presets([PRESET_MOUNDS, PRESET_BALANCED])
        if len(fallback) >= 2:
            selected_compare_presets = fallback
            st.warning(
                "Preset selection was incomplete at run-time. "
                "Defaulting comparison to Balanced + Strict."
            )

    safe_base_name = sanitize_run_name(ui.run_name)
    if len(selected_compare_presets) < 2:
        st.error("Select at least two presets for comparison.")
        return None

    source_args = resolve_source_args(ui.mode, ui.uploaded, ui.input_local, ui.bbox)
    if source_args is None:
        return None

    compare_stamp = unique_stamp()
    run_specs: list[dict[str, object]] = []
    for p_name in selected_compare_presets:
        vals = PRESET_VALUES[p_name]
        suffix = preset_slug(p_name)
        run_name_i = sanitize_run_name(f"{safe_base_name}_{suffix}_{compare_stamp}")
        run_dir_i = runs_dir_path / run_name_i

        cmd_i = build_cmd(
            source_args=source_args,
            run_name=run_name_i,
            runs_dir=runs_dir_path,
            overwrite=ui.overwrite,
            try_smrf=ui.try_smrf,
            detector=str(vals.get("cfg_detector", "lrm")),
            mound_min_prominence=float(vals.get("cfg_mound_min_prominence", 0.3)),
            mound_dome_fit=float(vals.get("cfg_mound_dome_fit", 6.0)),
            pos_thresh=str(vals["cfg_pos_thresh"]),
            min_density=str(vals["cfg_min_density"]),
            density_sigma=float(vals["cfg_density_sigma"]),
            max_slope_deg=float(vals["cfg_max_slope_deg"]),
            consensus_enabled=bool(vals["cfg_consensus_enabled"]),
            consensus_percentiles=str(vals["cfg_consensus_percentiles"]),
            consensus_min_support=int(vals["cfg_consensus_min_support"]),
            consensus_radius_m=float(vals["cfg_consensus_radius_m"]),
            min_peak=float(vals["cfg_min_peak"]),
            min_area_m2=float(vals["cfg_min_area_m2"]),
            max_area_m2=float(vals["cfg_max_area_m2"]),
            min_extent=float(vals["cfg_min_extent"]),
            max_aspect=float(vals["cfg_max_aspect"]),
            edge_buffer_m=float(vals["cfg_edge_buffer_m"]),
            min_spacing_m=float(vals["cfg_min_spacing_m"]),
            min_prominence=float(vals["cfg_min_prominence"]),
            min_compactness=float(vals["cfg_min_compactness"]),
            min_solidity=float(vals["cfg_min_solidity"]),
            max_peak_offset=float(vals.get("cfg_max_peak_offset", 0.60)),
            tpi_radius_m=float(vals.get("cfg_tpi_radius_m", 50.0)),
            max_tpi=float(vals.get("cfg_max_tpi", 0.0)),
            cluster_eps=str(vals["cfg_cluster_eps"]),
            min_samples=int(vals["cfg_min_samples"]),
            report_top_n=int(vals["cfg_report_top_n"]),
            label_top_n=int(vals["cfg_label_top_n"]),
            no_html=ui.no_html,
            resolution_m=float(ui.resolution_m),
            smrf_scalar=float(ui.smrf_scalar),
            smrf_slope=float(ui.smrf_slope),
            smrf_threshold=float(ui.smrf_threshold),
            smrf_window=float(ui.smrf_window),
        )
        run_specs.append(
            {
                "preset": p_name,
                "run_name": run_name_i,
                "run_dir": run_dir_i,
                "cmd": cmd_i,
            }
        )

    log_lines: list[str] = []
    run_summaries: list[dict[str, object]] = []
    n = len(run_specs)

    with tab_runlogs:
        st.markdown("### Preset comparison")
        if ui.portfolio_mode:
            st.caption("Portfolio mode is on. Live diagnostics are hidden for a cleaner presentation.")
        else:
            st.caption("Running selected presets on the same input tile.")
            with st.expander("Commands", expanded=False):
                for spec in run_specs:
                    st.code(" ".join(spec["cmd"]), language="bash")

        status = st.empty()
        progress_bar = st.progress(0.02)
        log_box = None
        if not ui.portfolio_mode:
            with st.expander("Live logs", expanded=True):
                log_box = st.empty()

        for i, spec in enumerate(run_specs):
            preset_i = str(spec["preset"])
            cmd_i = spec["cmd"]
            run_dir_i = Path(spec["run_dir"])
            status.info(f"🏛️ Running {preset_i} ({i + 1}/{n})...")

            proc = subprocess.Popen(
                cmd_i,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            while True:
                line = proc.stdout.readline() if proc.stdout else ""
                if line:
                    msg = line.rstrip("\n")
                    log_lines.append(f"[{preset_i}] {msg}")
                    if log_box is not None:
                        tail = "\n".join(log_lines[-450:])
                        log_box.code(tail, language="text")
                    step_info = parse_step_from_log_line(msg)
                    if step_info:
                        step_idx, step_title = step_info
                        local_frac = max(0.02, min(0.98, float(step_idx + 1) / 8.0))
                        global_frac = ((i + local_frac) / n)
                        progress_bar.progress(max(0.02, min(0.99, global_frac)))
                        status.info(f"🏛️ {preset_i}: Step {step_idx} - {step_title}")
                if line == "" and proc.poll() is not None:
                    break
                time.sleep(0.01)

            rc = proc.returncode
            if rc != 0:
                st.session_state.last_logs = "\n".join(log_lines)
                st.session_state.last_cmd = cmd_i
                st.session_state.last_compare_summary = None
                status.error(f"Failed ❌  {preset_i} exited with code {rc}.")
                render_hint_block("Preset comparison failed. Try these fixes:", run_failure_hints(st.session_state.last_logs), level="error")
                return None

            s = read_run_summary(run_dir_i)
            s["preset"] = preset_i
            s["run_name"] = str(spec["run_name"])
            run_summaries.append(s)
            progress_bar.progress(max(0.02, min(0.99, float(i + 1) / n)))

        progress_bar.progress(1.0)
        status.success("Preset comparison complete ✅")

    baseline = run_summaries[0] if run_summaries else {}
    base_candidates = baseline.get("candidates")
    base_top_score = baseline.get("top_score")
    for s in run_summaries:
        cand = s.get("candidates")
        top = s.get("top_score")
        try:
            s["d_candidates_vs_baseline"] = int(cand) - int(base_candidates) if cand is not None and base_candidates is not None else None
        except Exception:
            s["d_candidates_vs_baseline"] = None
        try:
            s["d_top_score_vs_baseline"] = round(float(top) - float(base_top_score), 4) if top is not None and base_top_score is not None else None
        except Exception:
            s["d_top_score_vs_baseline"] = None

    compare_payload: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "input": " ".join(source_args),
        "base_name": safe_base_name,
        "baseline_preset": baseline.get("preset"),
        "presets": [str(x) for x in selected_compare_presets],
        "runs": run_summaries,
    }
    json_path, md_path = write_preset_compare_artifacts(runs_dir_path, safe_base_name, compare_payload)
    compare_payload["comparison_json"] = str(json_path)
    compare_payload["comparison_md"] = str(md_path)

    focus_preset = (
        PRESET_MOUNDS
        if PRESET_MOUNDS in selected_compare_presets
        else str(selected_compare_presets[0])
    )
    focus_spec = next((s for s in run_specs if str(s["preset"]) == focus_preset), run_specs[0])
    st.session_state.last_run_dir = str(focus_spec["run_dir"])
    st.session_state.last_cmd = focus_spec["cmd"]
    st.session_state.last_logs = "\n".join(log_lines)
    st.session_state.last_preset_selected = focus_preset
    st.session_state.last_preset_match = True
    st.session_state.last_ui_config = dict(PRESET_VALUES.get(focus_preset, {}))
    st.session_state.last_compare_summary = compare_payload
    st.session_state.zip_ready_for_run = None
    st.session_state.zip_path = None
    st.session_state.pending_cfg_run_name = next_default_run_name()
    return compare_payload
