"""Tabs inside the Results view."""
from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from mayascan.log import LOG
from mayascan.qgis_project import project_path, try_write_qgis_project
from webapp.candidate_data import upsert_candidate_label
from webapp.command import parse_cmd_settings
from webapp.embeds import inline_report_images_and_basemap, leaflet_map_html
from webapp.quality import to_float_or_none, tuning_hints_from_filter_waterfall
from webapp.runs import read_text_safely, wait_for_file, zip_run_dir
from webapp.score_view import build_provenance_text, score_breakdown_df
from webapp.ui import render_hint_block


def render_map_tab(*, df, filtered_df):
    if filtered_df is None or filtered_df.empty:
        if df is not None and not df.empty:
            render_hint_block(
                "No candidates match current filters.",
                [
                    "Lower the minimum score slider.",
                    "Include more clusters (or choose All clusters).",
                    "If needed, rerun with less strict cleanup thresholds.",
                ],
            )
        else:
            render_hint_block(
                "No candidates available for this run.",
                [
                    "Open **Run details** to confirm the run completed successfully.",
                    "Try a less strict preset (`Balanced` or `Exploratory`).",
                    "Lower `min_peak`, `min_area_m2`, or `min_extent` slightly and rerun.",
                ],
                level="warning",
            )
    else:
        st.markdown("#### Candidates map")
        components.html(leaflet_map_html(filtered_df), height=740, scrolling=False)
        st.caption("Street and Satellite layers are available in the top-right map control. Click points for details.")


def render_top_candidates_tab(*, ui, df, filtered_df, img_dir, run_dir, run_params_data):
    if filtered_df is None or filtered_df.empty:
        if df is not None and not df.empty:
            render_hint_block(
                "No candidates match current filters.",
                [
                    "Lower minimum score.",
                    "Reset cluster filter to All clusters.",
                ],
            )
        else:
            render_hint_block(
                "No candidate table found yet.",
                [
                    "Run MayaScan first, then return to Results.",
                    "If run already finished, check `runs/<run_name>/candidates.csv` exists.",
                ],
                level="warning",
            )
    else:
        topn = min(30, len(filtered_df))
        top = filtered_df.sort_values("score", ascending=False).head(topn).copy()
        top_base_cols = [
            "cand_id",
            "score",
            "density",
            "peak_relief_m",
            "consensus_support",
            "prominence_m",
            "area_m2",
            "extent",
            "aspect",
            "compactness",
            "solidity",
            "cluster_id",
            "lat",
            "lon",
        ]
        if ui.annotation_mode:
            top_base_cols.insert(12, "analyst_label")
        top_cols = [
            c
            for c in top_base_cols
            if c in top.columns
        ]
        top_display = top[top_cols].copy()
        for fcol, ndigits in {
            "score": 3,
            "density": 3,
            "peak_relief_m": 2,
            "prominence_m": 2,
            "area_m2": 1,
            "extent": 3,
            "aspect": 2,
            "compactness": 3,
            "solidity": 3,
            "lat": 6,
            "lon": 6,
        }.items():
            if fcol in top_display.columns:
                top_display[fcol] = pd.to_numeric(top_display[fcol], errors="coerce").round(ndigits)
        st.dataframe(top_display, width="stretch", hide_index=True)

        if "cand_id" not in top.columns:
            st.info("No cand_id column available for candidate inspection.")
        else:
            top_view = top.copy()
            top_view["_cand_id_int"] = pd.to_numeric(top_view["cand_id"], errors="coerce").astype("Int64")
            top_view = top_view.dropna(subset=["_cand_id_int"]).copy()
            top_view["_cand_id_int"] = top_view["_cand_id_int"].astype(int)

            if top_view.empty:
                st.info("No valid cand_id values available for candidate inspection.")
            else:
                option_ids = top_view["_cand_id_int"].tolist()

                def _label_for_cid(cid: int) -> str:
                    row = top_view[top_view["_cand_id_int"] == cid].iloc[0]
                    try:
                        score_val = float(row.get("score"))
                        return f"Candidate {cid} (score {score_val:.3f})"
                    except Exception:
                        return f"Candidate {cid}"

                selected_cid = st.selectbox(
                    "Inspect candidate",
                    options=option_ids,
                    format_func=_label_for_cid,
                    key=f"inspect_cand_{run_dir.name}",
                )

                selected_row = top_view[top_view["_cand_id_int"] == int(selected_cid)].iloc[0]
                st.markdown("#### Candidate detail")
                detail_tab_labels = ["Summary"]
                if ui.annotation_mode:
                    detail_tab_labels.append("Label")
                detail_tab_labels.extend(["Explainability", "Panel"])
                detail_tabs = st.tabs(detail_tab_labels)
                explain_idx = 2 if ui.annotation_mode else 1
                panel_idx = 3 if ui.annotation_mode else 2

                with detail_tabs[0]:
                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric(
                        "Score",
                        f"{float(selected_row['score']):.3f}" if "score" in selected_row else "—",
                        help=(
                            "Composite ranking metric used by MayaScan. "
                            "Higher means higher review priority within this run. "
                            "See 'Scoring formula explanation' near the top of Results."
                        ),
                    )
                    s2.metric("Peak relief (m)", f"{float(selected_row['peak_relief_m']):.2f}" if "peak_relief_m" in selected_row else "—")
                    s3.metric("Support", f"{int(selected_row['consensus_support'])}" if "consensus_support" in selected_row and pd.notna(selected_row["consensus_support"]) else "—")
                    s4.metric("Prominence (m)", f"{float(selected_row['prominence_m']):.2f}" if "prominence_m" in selected_row else "—")
                    s5, s6, s7, s8 = st.columns(4)
                    s5.metric("Area (m²)", f"{float(selected_row['area_m2']):.1f}" if "area_m2" in selected_row else "—")
                    s6.metric("Extent", f"{float(selected_row['extent']):.3f}" if "extent" in selected_row else "—")
                    s7.metric("Compactness", f"{float(selected_row['compactness']):.3f}" if "compactness" in selected_row else "—")
                    s8.metric("Solidity", f"{float(selected_row['solidity']):.3f}" if "solidity" in selected_row else "—")
                    if "cluster_id" in selected_row and pd.notna(selected_row["cluster_id"]):
                        st.caption(f"Cluster: {int(selected_row['cluster_id'])}")
                    if "lat" in selected_row and "lon" in selected_row and pd.notna(selected_row["lat"]) and pd.notna(selected_row["lon"]):
                        lat = float(selected_row["lat"])
                        lon = float(selected_row["lon"])
                        st.markdown(f"[Open in Google Maps](https://www.google.com/maps?q={lat:.8f},{lon:.8f})")

                if ui.annotation_mode:
                    with detail_tabs[1]:
                        cur_label = str(selected_row.get("analyst_label", "unknown")).strip().lower()
                        if cur_label not in {"likely", "unlikely", "unknown"}:
                            cur_label = "unknown"
                        cur_note = str(selected_row.get("analyst_note", "") or "")
                        cur_updated = str(selected_row.get("analyst_updated_utc", "") or "")
                        label_options = ["unknown", "likely", "unlikely"]
                        default_idx = label_options.index(cur_label) if cur_label in label_options else 0

                        with st.form(key=f"label_form_{run_dir.name}_{int(selected_cid)}", clear_on_submit=False):
                            new_label = st.selectbox("Classification", options=label_options, index=default_idx)
                            new_note = st.text_input("Notes (optional)", value=cur_note, max_chars=500)
                            save_label = st.form_submit_button("Save label")

                        if cur_updated:
                            st.caption(f"Last label update: {cur_updated}")

                        if save_label:
                            lat_v = to_float_or_none(selected_row.get("lat"))
                            lon_v = to_float_or_none(selected_row.get("lon"))
                            score_v = to_float_or_none(selected_row.get("score"))
                            labels_path = upsert_candidate_label(
                                run_dir=run_dir,
                                cand_id=int(selected_cid),
                                label=new_label,
                                note=new_note,
                                lat=lat_v,
                                lon=lon_v,
                                score=score_v,
                            )
                            st.success(f"Saved label to {labels_path.name}.")
                            st.rerun()

                with detail_tabs[explain_idx]:
                    breakdown = score_breakdown_df(selected_row, run_params_data)
                    if breakdown is not None:
                        st.caption(
                            "Component-level contribution for this candidate "
                            "(each term = component_value ^ exponent)."
                        )
                        st.dataframe(
                            breakdown[["component", "raw_value", "exponent", "term"]],
                            width="stretch",
                            hide_index=True,
                        )
                        st.bar_chart(
                            breakdown.set_index("component")[["term_norm"]],
                            width="stretch",
                        )
                        est_score = float(breakdown.attrs.get("estimated_score", 0.0))
                        obs_score = to_float_or_none(selected_row.get("score"))
                        if obs_score is not None:
                            st.caption(
                                f"Estimated score from components: {est_score:.6f} | "
                                f"Observed score: {obs_score:.6f}."
                            )
                    else:
                        st.caption("Score breakdown is unavailable for this candidate row.")

                with detail_tabs[panel_idx]:
                    if img_dir.exists():
                        panel_path = img_dir / f"cand_{int(selected_cid):04d}_panel.png"
                        if panel_path.exists():
                            try:
                                st.image(
                                    str(panel_path),
                                    caption=f"Candidate {int(selected_cid)} panel (LRM + hillshade)",
                                    width="stretch",
                                )
                            except Exception:
                                st.warning(f"Candidate panel could not be displayed: `{panel_path.name}`")
                        else:
                            render_hint_block(
                                "No cutout panel found for this candidate.",
                                [
                                    "Only top-ranked candidates get cutouts.",
                                    "Increase `Featured candidates (Top N)` and rerun.",
                                    "Ensure HTML output is enabled (disable `Skip HTML report`).",
                                ],
                            )
                    else:
                        render_hint_block(
                            "No cutout image folder found for this run.",
                            [
                                "Enable HTML output and rerun to generate cutouts.",
                            ],
                            level="warning",
                        )


def render_table_tab(*, df, filtered_df):
    if filtered_df is None or filtered_df.empty:
        if df is not None and not df.empty:
            st.info("No candidates match the current filters.")
        else:
            st.info("No candidates.csv found yet.")
    else:
        table_df = filtered_df.sort_values("score", ascending=False).copy()
        for fcol, ndigits in {
            "score": 3,
            "density": 3,
            "peak_relief_m": 2,
            "prominence_m": 2,
            "area_m2": 1,
            "extent": 3,
            "aspect": 2,
            "compactness": 3,
            "solidity": 3,
            "lat": 6,
            "lon": 6,
        }.items():
            if fcol in table_df.columns:
                table_df[fcol] = pd.to_numeric(table_df[fcol], errors="coerce").round(ndigits)
        st.dataframe(table_df, width="stretch", hide_index=True)


def render_report_tab(*, report_html, run_dir):
    if report_html.exists():
        st.markdown("#### Report (interactive)")
        rcol1, rcol2 = st.columns([1, 2])
        with rcol1:
            st.download_button(
                "Download report.html",
                data=report_html.read_bytes(),
                file_name=report_html.name,
                mime="text/html",
                key=f"download_report_tab_{run_dir.name}",
            )
        with rcol2:
            st.caption(f"Source file: `{report_html}`")

        report_height = st.slider(
            "Report viewport height (px)",
            min_value=780,
            max_value=1800,
            value=1240,
            step=40,
            key=f"report_height_{run_dir.name}",
        )
        html_inlined = inline_report_images_and_basemap(
            str(report_html),
            str(run_dir),
            report_html.stat().st_mtime_ns,
        )
        if html_inlined.strip():
            components.html(html_inlined, height=int(report_height), scrolling=True)
        else:
            st.warning("report.html exists but could not be loaded as text.")
    else:
        render_hint_block(
            "No report.html found for this run.",
            [
                "You may have enabled `Skip HTML report`.",
                "Rerun with HTML enabled to generate interactive report + cutouts.",
            ],
        )


def render_diagnostics_tab(*, ui, dropped_consensus, dropped_density, dropped_edge, dropped_post, dropped_spacing, kept, quality, run_dir, run_params_data, stage_metrics_raw, used):
    st.markdown("#### Diagnostics")
    with st.expander("Quality rationale", expanded=False):
        for label, ok in quality["checks"]:
            st.write(f"{'✅' if ok else '⚠️'} {label}")
        st.caption("This is a triage heuristic for review confidence, not archaeological validation.")

    if ui.annotation_mode:
        st.caption("Analyst labels are manual review notes and are not used as a primary run-quality metric.")

    if any(v is not None for v in [dropped_edge, dropped_consensus, dropped_density, dropped_post, dropped_spacing, kept]):
        st.markdown("##### Filter waterfall")
        wf_rows = [
            {"stage": "Dropped edge", "count": int(dropped_edge or 0)},
            {"stage": "Dropped consensus", "count": int(dropped_consensus or 0)},
            {"stage": "Dropped density", "count": int(dropped_density or 0)},
            {"stage": "Dropped post-filters", "count": int(dropped_post or 0)},
            {"stage": "Dropped spacing dedup", "count": int(dropped_spacing or 0)},
            {"stage": "Kept candidates", "count": int(kept or 0)},
        ]
        wf_df = pd.DataFrame(wf_rows)
        st.bar_chart(wf_df.set_index("stage"), width="stretch")
        st.caption("Use this to diagnose whether strictness is coming from edge/density/shape/spacing filters.")
        tuning_hints = tuning_hints_from_filter_waterfall(
            dropped_edge=dropped_edge,
            dropped_consensus=dropped_consensus,
            dropped_density=dropped_density,
            dropped_post=dropped_post,
            dropped_spacing=dropped_spacing,
            kept=kept,
        )
        if tuning_hints:
            render_hint_block("Tuning suggestions from this run", tuning_hints, level="info")

    if stage_metrics_raw:
        stage_rows: list[dict[str, object]] = []
        for k, v in stage_metrics_raw.items():
            try:
                fv = float(v)
            except Exception:
                continue
            stage_rows.append({"stage": str(k), "seconds": fv})
        if stage_rows:
            stage_df = pd.DataFrame(stage_rows).sort_values("seconds", ascending=False)
            st.markdown("##### Runtime profile")
            st.bar_chart(stage_df.set_index("stage")[["seconds"]], width="stretch")
            total_rt = next((r["seconds"] for r in stage_rows if str(r["stage"]) == "total_runtime_sec"), None)
            if isinstance(total_rt, float):
                st.caption(f"Total runtime: {total_rt:.2f} sec")

    if not ui.portfolio_mode:
        with st.expander("Run settings used", expanded=False):
            settings_data: dict[str, object] = {"run_dir": str(run_dir)}
            settings_data["ui_preset_selected"] = st.session_state.get("last_preset_selected")
            settings_data["ui_preset_match"] = st.session_state.get("last_preset_match")
            if st.session_state.last_cmd:
                settings_data["command"] = parse_cmd_settings(st.session_state.last_cmd)
            if st.session_state.get("last_ui_config"):
                settings_data["ui_config_snapshot"] = st.session_state["last_ui_config"]
            if run_params_data is not None:
                settings_data["run_params_json"] = run_params_data
            if used:
                settings_data["resolved_from_log"] = {
                    "relief_threshold_m": used.get("pos_thresh_m"),
                    "relief_threshold_spec": used.get("pos_thresh_spec"),
                    "min_density": used.get("min_density"),
                    "min_density_spec": used.get("min_density_spec"),
                    "dbscan_eps_m": used.get("dbscan_eps_m"),
                    "dbscan_min_samples": used.get("dbscan_min_samples"),
                    "candidates_kept": used.get("candidates_kept"),
                    "clusters_found": used.get("clusters_found"),
                    "clusters_noise": used.get("clusters_noise"),
                    "dropped_edge": used.get("dropped_edge"),
                    "dropped_consensus": used.get("dropped_consensus"),
                    "dropped_density": used.get("dropped_density"),
                    "dropped_post": used.get("dropped_post"),
                    "dropped_spacing": used.get("dropped_spacing"),
                }

            report_md_path = run_dir / "report.md"
            if report_md_path.exists():
                m = re.search(r"- Input:\s*`([^`]+)`", read_text_safely(report_md_path))
                if m:
                    settings_data["input"] = m.group(1)
            st.json(settings_data)

    with st.expander("Provenance (copy / paste)", expanded=False):
        prov_text = build_provenance_text(
            run_dir=run_dir,
            command=st.session_state.last_cmd,
            used=used,
            run_params_data=run_params_data,
            preset_name=st.session_state.get("last_preset_selected"),
            preset_match=st.session_state.get("last_preset_match"),
        )
        st.text_area("Provenance block", value=prov_text, height=220, key=f"prov_{run_dir.name}")
        st.download_button(
            "Download provenance.txt",
            data=prov_text.encode("utf-8"),
            file_name=f"{run_dir.name}_provenance.txt",
            mime="text/plain",
        )


def render_files_tab(*, ui, candidates_csv, geojson, kml, labels_csv, report_html, report_md, run_dir, run_params_json):
    st.markdown("#### Key outputs")
    st.code(str(run_dir), language="text")

    cols = st.columns(3)
    with cols[0]:
        st.write("**Candidates table**")
        if candidates_csv.exists():
            st.success("candidates.csv")
            st.download_button(
                "Download candidates.csv",
                data=candidates_csv.read_bytes(),
                file_name=candidates_csv.name,
                mime="text/csv",
            )
        else:
            st.warning("candidates.csv not found")
        if ui.annotation_mode and labels_csv.exists():
            st.success("candidate_labels.csv")
            st.download_button(
                "Download candidate_labels.csv",
                data=labels_csv.read_bytes(),
                file_name=labels_csv.name,
                mime="text/csv",
            )

    with cols[1]:
        st.write("**GIS exports**")
        gpkg = run_dir / "candidates.gpkg"
        if gpkg.exists():
            st.success("candidates.gpkg (QGIS / ArcGIS)")
            st.download_button(
                "Download candidates.gpkg",
                data=gpkg.read_bytes(),
                file_name=gpkg.name,
                mime="application/geopackage+sqlite3",
            )
        qgs = project_path(run_dir)
        if qgs.exists():
            st.success(f"{qgs.name} (QGIS project)")
            st.caption("Open it in QGIS for the terrain views, candidates and answer key, styled; or drag "
                       f"`{qgs.with_suffix('.qlr').name}` onto a project you already have open. Both point to "
                       "files in the run folder, so use them there or from the run ZIP below.")
        views_dir = run_dir / "views"
        if views_dir.is_dir() and any(views_dir.glob("*.tif")):
            st.caption(f"Terrain view GeoTIFFs (hillshade, slope, sky-view factor, openness): `{views_dir}`")
        if geojson.exists():
            st.success("candidates.geojson")
            st.download_button(
                "Download candidates.geojson",
                data=geojson.read_bytes(),
                file_name=geojson.name,
                mime="application/geo+json",
            )
        if kml.exists():
            st.success("candidates.kml")
            st.download_button(
                "Download candidates.kml",
                data=kml.read_bytes(),
                file_name=kml.name,
                mime="application/vnd.google-earth.kml+xml",
            )

    with cols[2]:
        st.write("**Reports**")
        if report_html.exists():
            st.success("report.html")
            st.download_button(
                "Download report.html",
                data=report_html.read_bytes(),
                file_name=report_html.name,
                mime="text/html",
            )
        if report_md.exists():
            st.success("report.md")
            st.download_button(
                "Download report.md",
                data=report_md.read_bytes(),
                file_name=report_md.name,
                mime="text/markdown",
            )
        if run_params_json.exists():
            st.success("run_params.json")
            st.download_button(
                "Download run_params.json",
                data=run_params_json.read_bytes(),
                file_name=run_params_json.name,
                mime="application/json",
            )

    st.divider()
    st.markdown("#### Download everything")
    zip_path = run_dir.parent / f"{run_dir.name}_outputs.zip"
    if st.button("Prepare run outputs (.zip)", key=f"prepare_zip_{run_dir.name}"):
        with st.spinner("Preparing ZIP archive..."):
            try_write_qgis_project(run_dir, LOG)  # older runs get one; picks up a new answer key
            zip_run_dir(run_dir, zip_path)
        st.session_state.zip_ready_for_run = str(run_dir)
        st.session_state.zip_path = str(zip_path)

    zip_ready = (
        st.session_state.get("zip_ready_for_run") == str(run_dir)
        and st.session_state.get("zip_path")
        and Path(st.session_state["zip_path"]).exists()
    )

    if zip_ready:
        zip_ready_path = Path(st.session_state["zip_path"])
        st.download_button(
            label="Download run outputs (.zip)",
            data=zip_ready_path.read_bytes(),
            file_name=zip_ready_path.name,
            mime="application/zip",
        )
    else:
        st.caption('Click "Prepare run outputs (.zip)" to generate the archive.')


def render_plots_tab(*, plots_dir):
    st.markdown("#### Plots")
    if plots_dir.exists():
        time.sleep(0.15)
        pngs = sorted(plots_dir.glob("*.png"))
        if not pngs:
            st.info("No plot PNGs found.")
        else:
            for p in pngs:
                if not wait_for_file(p, timeout_s=2.0, poll_s=0.1):
                    st.caption(f"Skipping plot not ready yet: `{p.name}`")
                    continue
                try:
                    st.image(str(p), caption=p.name, width="stretch")
                except Exception:
                    st.warning(f"Skipped unreadable plot image: `{p.name}`")
    else:
        st.info("plots/ folder not found.")
