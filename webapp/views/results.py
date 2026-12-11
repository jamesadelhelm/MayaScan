"""Results tab: run summary, filters, and candidate views."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st

from webapp.candidate_data import (
    labels_path_for_run,
    load_candidate_labels,
    load_candidates,
    merge_labels_into_candidates,
)
from webapp.log_parsing import parse_values_used
from webapp.quality import _to_int_or_none, assess_run_quality, quality_action_hints
from webapp.runs import read_text_safely, wait_for_file
from webapp.score_view import score_formula_readable, score_formula_strings
from webapp.ui import render_hint_block
from webapp.views.answer_key_tab import render_answer_key_tab
from webapp.views.result_tabs import (
    render_diagnostics_tab,
    render_files_tab,
    render_map_tab,
    render_plots_tab,
    render_report_tab,
    render_table_tab,
    render_top_candidates_tab,
)
from webapp.views.review_tab import render_review_tab


def _render_run_quality(*, quality, score_formula_readable_str, score_weights_df, used):
    """Settings checks, scoring explanation, and headline metrics."""
    quality_check_help: dict[str, str] = {
        "Candidate count in useful review range": "Enough candidates for review without overwhelming volume.",
        "At least one non-noise cluster": "Verifies DBSCAN found structure beyond all-noise outputs.",
        "Top score threshold": "Checks whether the strongest candidate has meaningful composite signal.",
        "Median score threshold": "Checks whether overall candidate quality is not driven by one outlier.",
        "Noise fraction threshold": "Checks that DBSCAN noise does not dominate kept candidates.",
    }

    detail_rows: list[dict[str, str]] = []
    for item in quality.get("check_details", []):
        if not isinstance(item, dict):
            continue
        passed = item.get("passed")
        if passed is True:
            status = "PASS"
        elif passed is False:
            status = "FAIL"
        else:
            status = "N/A"
        check_label = str(item.get("label", "Check"))
        detail_rows.append(
            {
                "Status": status,
                "Check": check_label,
                "Observed": str(item.get("observed", "—")),
                "Target": str(item.get("target", "—")),
                "Tooltip": quality_check_help.get(check_label, "Quality heuristic check."),
            }
        )
    quality_summary = f"Settings check: {quality['label']} ({quality['passed']}/{quality['total']} parameter checks)"
    with st.expander(quality_summary, expanded=False):
        st.warning(
            "These checks measure whether parameter settings produced a plausible output range. "
            "They do NOT indicate that real archaeological features were found. "
            "Field verification is required before any candidate can be treated as a confirmed site.",
            icon="⚠️",
        )
        if detail_rows:
            detail_df = pd.DataFrame(detail_rows)
            st.dataframe(
                detail_df[["Status", "Check", "Observed", "Target", "Tooltip"]].rename(columns={"Tooltip": "Why it matters"}),
                width="stretch",
                hide_index=True,
            )
        st.caption("Scores are relative within this run only and have no absolute meaning across runs.")
    with st.expander("Scoring formula explanation", expanded=False):
        st.code(score_formula_readable_str, language="text")
        st.caption(
            "Higher exponent means that component influences ranking more strongly. "
            "This score ranks candidates within a run; it is not a probability."
        )
        st.dataframe(score_weights_df, width="stretch", hide_index=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Candidates", used.get("candidates_kept", "—"))
    if used.get("detector") == "prominence":
        m2.metric("Min prominence (m)", used.get("min_prominence_m", "—"))
        dome = used.get("dome_fit")
        m3.metric("Dome fit (σ)", "off" if dome == 0 else (dome if dome is not None else "—"))
    else:
        m2.metric("Relief threshold (m)", used.get("pos_thresh_m", "—"))
        m3.metric("Density threshold", used.get("min_density", "—"))
    m4.metric("Cluster radius (m)", used.get("dbscan_eps_m", "—"))
    m5.metric("Clusters", used.get("clusters_found", "—"))

    if used and used.get("detector") != "prominence":
        st.caption(
            f"Actual values (from process.log): "
            f"relief={used.get('pos_thresh_m','—')} ({used.get('pos_thresh_spec','—')}), "
            f"density={used.get('min_density','—')} ({used.get('min_density_spec','—')}), "
            f"cluster_eps={used.get('dbscan_eps_m','—')} m."
        )
    if quality["needs_tuning"]:
        next_steps = quality_action_hints(quality, used)
        if next_steps:
            render_hint_block("Quick tuning steps for this run", next_steps, level="warning")


def _filter_candidates(*, ui, df):
    """Draw the review filters and return the matching candidates."""
    filtered_df = df
    if df is not None and not df.empty:
        st.markdown("#### Review filters")
        if ui.annotation_mode:
            filter_col1, filter_col2, filter_col3 = st.columns(3)
        else:
            filter_col1, filter_col2 = st.columns(2)
            filter_col3 = None

        min_score_filter: float | None = None
        with filter_col1:
            if "score" in df.columns:
                score_series = pd.to_numeric(df["score"], errors="coerce").dropna()
                if not score_series.empty:
                    score_min = float(score_series.min())
                    score_max = float(score_series.max())
                    if score_max > score_min:
                        step = max((score_max - score_min) / 200.0, 0.001)
                        min_score_filter = st.slider(
                            "Minimum score",
                            min_value=score_min,
                            max_value=score_max,
                            value=score_min,
                            step=step,
                            format="%.3f",
                            help=(
                                "Composite ranking score filter. "
                                "Higher score means higher review priority in this run. "
                                "See 'Scoring formula explanation' above."
                            ),
                        )
                    else:
                        min_score_filter = score_min
                        st.caption(f"All scores are {score_min:.3f}.")
            else:
                st.caption("No score column available; score filter disabled.")

        cluster_label_to_id: dict[str, int] = {}
        selected_cluster_labels: list[str] = ["All clusters"]
        with filter_col2:
            if "cluster_id" in df.columns:
                cluster_ids = sorted(pd.to_numeric(df["cluster_id"], errors="coerce").dropna().astype(int).unique().tolist())
                if len(cluster_ids) <= 1:
                    st.caption("Cluster filter hidden (single cluster/noise group in this run).")
                else:
                    cluster_label_to_id = {
                        ("Noise (-1)" if cid == -1 else f"Cluster {cid}"): cid
                        for cid in cluster_ids
                    }
                    cluster_options = ["All clusters"] + list(cluster_label_to_id.keys())
                    selected_cluster_labels = st.multiselect(
                        "Clusters",
                        options=cluster_options,
                        default=["All clusters"],
                    )
            else:
                st.caption("No cluster_id column available; cluster filter disabled.")

        selected_labels: list[str] | None = None
        if ui.annotation_mode and filter_col3 is not None:
            with filter_col3:
                if "analyst_label" in df.columns:
                    label_options = ["likely", "unlikely", "unknown"]
                    selected_labels = st.multiselect(
                        "Analyst labels",
                        options=label_options,
                        default=label_options,
                    )
                else:
                    st.caption("No analyst labels yet.")

        min_prominence_filter: float | None = None
        min_compactness_filter: float | None = None
        min_solidity_filter: float | None = None
        shape_col1, shape_col2, shape_col3 = st.columns(3)
        with shape_col1:
            if "prominence_m" in df.columns:
                prom_series = pd.to_numeric(df["prominence_m"], errors="coerce").dropna()
                if not prom_series.empty:
                    pmin = float(prom_series.min())
                    pmax = float(prom_series.max())
                    if pmax > pmin:
                        min_prominence_filter = st.slider(
                            "Minimum prominence (m)",
                            min_value=pmin,
                            max_value=pmax,
                            value=pmin,
                            step=max((pmax - pmin) / 200.0, 0.001),
                            format="%.3f",
                        )
                    else:
                        st.caption(f"Prominence: {pmin:.3f} m (all candidates equal)")
                        min_prominence_filter = pmin
        with shape_col2:
            if "compactness" in df.columns:
                min_compactness_filter = st.slider(
                    "Minimum compactness",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.0,
                    step=0.01,
                )
        with shape_col3:
            if "solidity" in df.columns:
                min_solidity_filter = st.slider(
                    "Minimum solidity",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.0,
                    step=0.01,
                )

        filtered_df = df.copy()
        if min_score_filter is not None and "score" in filtered_df.columns:
            filtered_df = filtered_df[pd.to_numeric(filtered_df["score"], errors="coerce") >= float(min_score_filter)]

        if "cluster_id" in filtered_df.columns and "All clusters" not in selected_cluster_labels:
            allowed_ids = [cluster_label_to_id[label] for label in selected_cluster_labels if label in cluster_label_to_id]
            filtered_df = filtered_df[filtered_df["cluster_id"].isin(allowed_ids)]

        if ui.annotation_mode and "analyst_label" in filtered_df.columns and selected_labels:
            filtered_df = filtered_df[
                filtered_df["analyst_label"].astype(str).str.lower().isin([s.lower() for s in selected_labels])
            ]
        elif ui.annotation_mode and "analyst_label" in filtered_df.columns and not selected_labels:
            filtered_df = filtered_df.iloc[0:0]

        if min_prominence_filter is not None and "prominence_m" in filtered_df.columns:
            filtered_df = filtered_df[pd.to_numeric(filtered_df["prominence_m"], errors="coerce") >= float(min_prominence_filter)]
        if min_compactness_filter is not None and "compactness" in filtered_df.columns:
            filtered_df = filtered_df[pd.to_numeric(filtered_df["compactness"], errors="coerce") >= float(min_compactness_filter)]
        if min_solidity_filter is not None and "solidity" in filtered_df.columns:
            filtered_df = filtered_df[pd.to_numeric(filtered_df["solidity"], errors="coerce") >= float(min_solidity_filter)]

        st.caption(f"Showing {len(filtered_df)} of {len(df)} candidates after filters.")
    return filtered_df


def _render_run(run_dir: Path, ui: SimpleNamespace) -> None:
    wait_for_file(run_dir / "candidates.csv", timeout_s=6.0)
    wait_for_file(run_dir / "process.log", timeout_s=6.0)

    process_log = read_text_safely(run_dir / "process.log")
    used = parse_values_used(process_log)

    run_params_path = run_dir / "run_params.json"
    run_params_data: dict | None = None
    if run_params_path.exists():
        try:
            parsed = json.loads(run_params_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                run_params_data = parsed
        except Exception:
            run_params_data = None

    if isinstance(run_params_data, dict):
        params_used = run_params_data.get("params") or {}
        used["detector"] = params_used.get("detector", "lrm")
        for key, name in (("min_prominence_m", "mound_min_prominence_m"), ("dome_fit", "mound_dome_fit")):
            if params_used.get(name) is not None:
                used.setdefault(key, params_used[name])
        kept_from_params = (run_params_data.get("candidate_accounting") or {}).get("kept_candidates")
        if kept_from_params is None:
            kept_from_params = run_params_data.get("candidate_count")  # tiled surveys
        if kept_from_params is not None:
            used.setdefault("candidates_kept", int(kept_from_params))

    df_loaded = load_candidates(run_dir)
    if df_loaded is not None and ui.annotation_mode:
        labels_df = load_candidate_labels(run_dir)
        df = merge_labels_into_candidates(df_loaded, labels_df)
    else:
        df = df_loaded
    quality = assess_run_quality(used, df)
    _, _, score_formula_numeric, _ = score_formula_strings(run_params_data)
    score_formula_readable_str, score_weights_df = score_formula_readable(run_params_data)

    _render_run_quality(quality=quality, score_formula_readable_str=score_formula_readable_str, score_weights_df=score_weights_df, used=used)
    filtered_df = _filter_candidates(ui=ui, df=df)

    report_html = run_dir / "report.html"
    report_md = run_dir / "report.md"
    run_params_json = run_dir / "run_params.json"
    candidates_csv = run_dir / "candidates.csv"
    labels_csv = labels_path_for_run(run_dir)
    geojson = run_dir / "candidates.geojson"
    kml = run_dir / "candidates.kml"
    plots_dir = run_dir / "plots"
    img_dir = run_dir / "html" / "img"

    acct = {}
    if isinstance(run_params_data, dict):
        acct_raw = run_params_data.get("candidate_accounting")
        if isinstance(acct_raw, dict):
            acct = acct_raw
    dropped_edge = _to_int_or_none(acct.get("dropped_edge_buffer", used.get("dropped_edge")))
    dropped_consensus = _to_int_or_none(acct.get("dropped_consensus_support", used.get("dropped_consensus")))
    dropped_density = _to_int_or_none(acct.get("dropped_density", used.get("dropped_density")))
    dropped_post = _to_int_or_none(acct.get("dropped_post_filters", used.get("dropped_post")))
    dropped_spacing = _to_int_or_none(acct.get("dropped_spacing_dedup", used.get("dropped_spacing")))
    kept = _to_int_or_none(acct.get("kept_candidates", used.get("candidates_kept")))

    stage_metrics_raw = {}
    if isinstance(run_params_data, dict):
        sm = run_params_data.get("stage_metrics_sec")
        if isinstance(sm, dict):
            stage_metrics_raw = sm

    res_tabs = st.tabs(["🗺️ Map", "✅ Review", "🏷️ Top candidates", "📋 Table", "🧾 Report", "🧪 Diagnostics", "📄 Files",
                        "📈 Plots", "✍️ Answer key"])

    with res_tabs[0]:
        render_map_tab(df=df, filtered_df=filtered_df)
    with res_tabs[1]:
        render_review_tab(run_dir, df_loaded)
    res_tabs = res_tabs[1:]
    with res_tabs[1]:
        render_top_candidates_tab(ui=ui, df=df, filtered_df=filtered_df, img_dir=img_dir, run_dir=run_dir, run_params_data=run_params_data)
    with res_tabs[2]:
        render_table_tab(df=df, filtered_df=filtered_df)
    with res_tabs[3]:
        render_report_tab(report_html=report_html, run_dir=run_dir)
    with res_tabs[4]:
        render_diagnostics_tab(ui=ui, dropped_consensus=dropped_consensus, dropped_density=dropped_density, dropped_edge=dropped_edge, dropped_post=dropped_post, dropped_spacing=dropped_spacing, kept=kept, quality=quality, run_dir=run_dir, run_params_data=run_params_data, stage_metrics_raw=stage_metrics_raw, used=used)
    with res_tabs[5]:
        render_files_tab(ui=ui, candidates_csv=candidates_csv, geojson=geojson, kml=kml, labels_csv=labels_csv, report_html=report_html, report_md=report_md, run_dir=run_dir, run_params_json=run_params_json)
    with res_tabs[6]:
        render_plots_tab(plots_dir=plots_dir)
    with res_tabs[7]:
        render_answer_key_tab(run_dir)


def render_results(ui: SimpleNamespace) -> None:
    st.markdown("### Review")

    compare_summary = st.session_state.get("last_compare_summary")
    if compare_summary:
        st.caption("Preset comparison results are available in the **Comparison** tab.")

    if not st.session_state.last_run_dir:
        render_hint_block(
            "No run loaded yet.",
            [
                "Choose a point cloud, DTM or 3DEP area in the sidebar.",
                "Pick a scientific preset (Balanced is recommended to start).",
                "Click `Run MayaScan` and return here for map, rankings, and exports.",
            ],
        )
        return

    run_dir = Path(st.session_state.last_run_dir)
    if not run_dir.exists():
        render_hint_block(
            f"Run folder not found: {run_dir}",
            [
                "Load an existing run from the sidebar dropdown.",
                "Or run a new job with a fresh run name.",
                "If this happened after cleanup, regenerate outputs with `Run MayaScan`.",
            ],
            level="warning",
        )
        return

    _render_run(run_dir, ui)
