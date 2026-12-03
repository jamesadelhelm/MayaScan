"""Preset comparison tab."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from webapp.ui import render_hint_block


def render_comparison() -> None:
    st.markdown("### Preset comparison")
    compare_summary = st.session_state.get("last_compare_summary")
    if not compare_summary:
        render_hint_block(
            "No comparison has been run yet.",
            [
                "In the sidebar, choose at least two presets under `Compare presets`.",
                "Click `Run preset comparison`.",
                "Return here for side-by-side bars and deltas.",
            ],
        )
    else:
        baseline = compare_summary.get("baseline_preset")
        if baseline:
            st.caption(f"Baseline preset: {baseline}")

        rows = compare_summary.get("runs", [])
        cmp_df = pd.DataFrame(rows) if isinstance(rows, list) else pd.DataFrame()
        if cmp_df.empty:
            st.warning("Comparison payload exists, but run rows are empty.")
        else:
            for col in ["candidates", "clusters", "noise", "top_score", "mean_score", "median_score", "d_candidates_vs_baseline", "d_top_score_vs_baseline"]:
                if col in cmp_df.columns:
                    cmp_df[col] = pd.to_numeric(cmp_df[col], errors="coerce")

            if "preset" in cmp_df.columns:
                cmp_df = cmp_df.sort_values("preset")

            st.markdown("#### Visual bars")
            bar_cols = [c for c in ["candidates", "clusters", "top_score", "mean_score"] if c in cmp_df.columns]
            if bar_cols and "preset" in cmp_df.columns:
                st.bar_chart(cmp_df.set_index("preset")[bar_cols], width="stretch")
            else:
                st.info("No plottable comparison metrics found.")

            if "preset" in cmp_df.columns:
                st.markdown("#### Delta vs baseline")
                for _, row in cmp_df.iterrows():
                    p_name = str(row.get("preset", "preset"))
                    if baseline and p_name == str(baseline):
                        continue
                    with st.expander(f"{p_name} vs baseline", expanded=False):
                        c1, c2, c3 = st.columns(3)
                        cand = row.get("candidates")
                        d_cand = row.get("d_candidates_vs_baseline")
                        top = row.get("top_score")
                        d_top = row.get("d_top_score_vs_baseline")
                        med = row.get("median_score")
                        c1.metric(
                            "Candidates",
                            "—" if pd.isna(cand) else f"{int(cand)}",
                            None if pd.isna(d_cand) else f"{int(d_cand):+d}",
                        )
                        c2.metric(
                            "Top score",
                            "—" if pd.isna(top) else f"{float(top):.3f}",
                            None if pd.isna(d_top) else f"{float(d_top):+.3f}",
                        )
                        c3.metric(
                            "Median score",
                            "—" if pd.isna(med) else f"{float(med):.3f}",
                        )

            st.markdown("#### Full comparison table")
            show_cols = [
                c for c in [
                    "preset",
                    "run_name",
                    "candidates",
                    "clusters",
                    "noise",
                    "top_score",
                    "mean_score",
                    "median_score",
                    "d_candidates_vs_baseline",
                    "d_top_score_vs_baseline",
                ]
                if c in cmp_df.columns
            ]
            if show_cols:
                st.dataframe(cmp_df[show_cols], width="stretch")

            if "run_dir" in cmp_df.columns and "preset" in cmp_df.columns:
                st.markdown("#### Open one compared run in Results")
                run_options: dict[str, str] = {}
                for _, row in cmp_df.iterrows():
                    preset_label = str(row.get("preset", "preset"))
                    run_name_label = str(row.get("run_name", "run"))
                    run_dir_label = str(row.get("run_dir", ""))
                    if not run_dir_label:
                        continue
                    run_options[f"{preset_label} — {run_name_label}"] = run_dir_label
                if run_options:
                    selected_run_label = st.selectbox(
                        "Comparison run",
                        options=list(run_options.keys()),
                        key="cmp_run_selector",
                    )
                    if st.button("Load selected comparison run", key="load_cmp_run_btn"):
                        st.session_state.last_run_dir = run_options[selected_run_label]
                        st.success(f"Loaded `{selected_run_label}` into Results.")
                        st.rerun()

        cjson = compare_summary.get("comparison_json")
        cmd = compare_summary.get("comparison_md")
        d1, d2 = st.columns(2)
        with d1:
            if cjson:
                p = Path(str(cjson))
                if p.exists():
                    st.download_button(
                        "Download comparison JSON",
                        data=p.read_bytes(),
                        file_name=p.name,
                        mime="application/json",
                    )
        with d2:
            if cmd:
                p = Path(str(cmd))
                if p.exists():
                    st.download_button(
                        "Download comparison markdown",
                        data=p.read_bytes(),
                        file_name=p.name,
                        mime="text/markdown",
                    )
