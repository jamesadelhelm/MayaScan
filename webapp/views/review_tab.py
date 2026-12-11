"""Review tab: go through a run's candidates in rank order and record a verdict on each.

Verdicts are written to the run's candidates.gpkg (mayascan.review), where QGIS shows and edits the same column.
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import streamlit as st  # noqa: E402
from pyproj import CRS, Transformer  # noqa: E402

from mayascan.answer_key import available_views, review_image, run_dtm_path  # noqa: E402
from mayascan.review import (  # noqa: E402
    ADAPT_MIN,
    FEATURES_FILE,
    VERDICT_LABELS,
    VERDICTS,
    adapted_order,
    adapted_scores,
    can_adapt,
    gpkg_path,
    import_legacy_labels,
    next_unreviewed,
    ranked_ids,
    read_verdicts,
    set_verdict,
    summarize,
    verdicts_csv,
)

WINDOWS_M = (60, 120, 240)
ORIGINAL, LEARNED = "Original ranking", "Learned from your verdicts"
THIN_POINTS = 1.0  # ground points per m² under which the DTM is thin
RIDGE = 0.5  # through_ridge over which a candidate may be a hump on a road or bank
STEEP = 0.4  # flank_slope over which the ranking lowers a candidate: a face steeper than earth stands


@st.cache_data(show_spinner=False)
def _image(run_dir: str, x: float, y: float, half_m: float, view: str, mtime_ns: int):
    return review_image(Path(run_dir), x - half_m, y - half_m, 2 * half_m, view, margin_m=0.0)


@st.cache_data(show_spinner=False)
def _dtm_crs(dtm: str, mtime_ns: int) -> str | None:
    with rasterio.open(dtm) as src:
        return src.crs.to_wkt() if src.crs else None


def _panel(ax, img, extent, view: str, title: str) -> None:
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    if not np.isfinite(img).any():
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return
    if view == "local_relief":
        v = max(0.3, float(np.nanpercentile(np.abs(img), 99)))
        ax.imshow(img, cmap="RdBu_r", vmin=-v, vmax=v, extent=extent, interpolation="nearest")
    else:
        lo, hi = np.nanpercentile(img, [2, 98])
        cmap = "gray_r" if view == "openness_negative" else "gray"
        ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi if hi > lo else lo + 1e-6, extent=extent, interpolation="nearest")


def _figure(run_dir: Path, x: float, y: float, half_m: float, views: list[tuple[str, str]], radius_m: float,
            others: list[tuple[float, float, int]], mtime_ns: int) -> bytes:
    fig, axes = plt.subplots(1, len(views), figsize=(4.2 * len(views), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (view, title) in zip(axes, views):
        img, extent = _image(str(run_dir), x, y, half_m, view, mtime_ns)
        _panel(ax, img, extent, view, title)
        ax.add_patch(plt.Circle((x, y), radius_m, fill=False, color="#ffd400", lw=1.4))
        for ox, oy, rank in others:
            ax.plot(ox, oy, "o", ms=4, mfc="none", mec="#ff7f00")
            ax.annotate(str(rank), (ox, oy), xytext=(3, 3), textcoords="offset points", fontsize=7, color="#ff7f00")
        ax.set_xlim(x - half_m, x + half_m)
        ax.set_ylim(y - half_m, y + half_m)
    x0, y0 = x - 0.92 * half_m, y - 0.9 * half_m
    axes[0].plot([x0, x0 + 20], [y0, y0], color="k", lw=3, solid_capstyle="butt")
    axes[0].annotate("20 m", (x0, y0), xytext=(0, 4), textcoords="offset points", fontsize=8,
                     bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    plt.close(fig)
    return buf.getvalue()


def _fmt(row: pd.Series, key: str, fmt: str = "{:.2f}", unit: str = "") -> str:
    v = row.get(key)
    try:
        if v is None or pd.isna(v):
            return "—"
        return fmt.format(float(v)) + unit
    except (TypeError, ValueError):
        return str(v)


@st.cache_data(show_spinner=False, max_entries=8)
def _adapted(run_dir: str, mtime: int, calls: tuple) -> dict | None:
    from mayascan.review import Verdict

    return adapted_scores(Path(run_dir), {c: Verdict(v) for c, v in calls})


def render_review_tab(run_dir: Path, df: pd.DataFrame | None) -> None:
    st.caption(
        "Go through the candidates in rank order and record what each one is. Verdicts are saved in the run's "
        "candidates.gpkg, so they also show (and can be edited) in QGIS. The counts below are the ranking's "
        "precision on your own ground: how many of the top candidates you judged to be mounds.")
    gpkg = gpkg_path(run_dir)
    if not gpkg.is_file() or df is None or df.empty:
        st.info("This run has no candidates to review (candidates.gpkg and candidates.csv).")
        return
    dtm = run_dtm_path(run_dir)
    if dtm is None:
        st.info("This run has no DTM (dtm.tif or dtm.vrt) to show the candidates on.")
        return
    if import_legacy_labels(run_dir):
        st.toast("Labels from the earlier labelling tool were copied into the review.")

    order = ranked_ids(gpkg)
    verdicts = read_verdicts(gpkg)
    rows = {int(r.cand_id): r for r in df.itertuples(index=False) if pd.notna(r.cand_id)}
    order = [c for c in order if c in rows]
    if not order:
        st.info("No candidate in candidates.gpkg matches candidates.csv.")
        return

    bands = summarize(order, verdicts)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reviewed", f"{len(verdicts)} / {len(order)}")
    m2.metric("Mounds", sum(v.verdict == "mound" for v in verdicts.values()))
    m3.metric("Not mounds", sum(v.verdict == "not_mound" for v in verdicts.values()))
    m4.metric("Unsure", sum(v.verdict == "unsure" for v in verdicts.values()))
    with st.expander("Mounds among the top candidates", expanded=False):
        st.dataframe(pd.DataFrame([{
            "Candidates": f"all {b.top}" if b.top == len(order) else f"top {b.top}", "Reviewed": b.reviewed,
            "Mound": b.mounds, "Not a mound": b.not_mounds, "Unsure": b.unsure,
            "Mounds among decided": "—" if b.precision is None else f"{b.precision:.0%}"} for b in bands]),
            hide_index=True, width="stretch")
        st.caption("Review from the top without skipping, so each row counts every candidate above its cut-off.")
        st.download_button("Download verdicts (CSV)", verdicts_csv(gpkg), file_name=f"{run_dir.name}_verdicts.csv",
                           mime="text/csv")

    key = f"review_pos_{run_dir.name}"
    if (run_dir / FEATURES_FILE).is_file():
        scores = _adapted(str(run_dir), (run_dir / FEATURES_FILE).stat().st_mtime_ns,
                          tuple(sorted((c, v.verdict) for c, v in verdicts.items()))) if can_adapt(verdicts) else None
        if scores is None:
            st.caption(f"Once you have called {ADAPT_MIN} candidates mounds and {ADAPT_MIN} not mounds, the rest can be "
                       "ranked again from your verdicts.")
        elif st.radio("Order", (ORIGINAL, LEARNED), horizontal=True, key=f"review_order_{run_dir.name}",
                      on_change=lambda: st.session_state.pop(key, None),
                      help="Learned: candidates like the ones you called mounds move up, like the ones you rejected "
                           "down (a correction of the likeness model fitted on your verdicts). The counts above always "
                           "use the original ranking.") == LEARNED:
            order = adapted_order(order, scores)
    if key not in st.session_state:
        first = next_unreviewed(order, verdicts, -1)
        st.session_state[key] = 0 if first is None else first
    pos = min(max(0, int(st.session_state[key])), len(order) - 1)

    n1, n2, n3, n4 = st.columns([1, 1, 2, 1.4])
    if n1.button("◀ Previous", disabled=pos == 0):
        st.session_state[key] = pos - 1
        st.rerun()
    if n2.button("Next ▶", disabled=pos == len(order) - 1):
        st.session_state[key] = pos + 1
        st.rerun()
    rank = n3.number_input("Rank", min_value=1, max_value=len(order), value=pos + 1, step=1,
                           key=f"review_rank_{run_dir.name}_{pos}")
    if int(rank) - 1 != pos:
        st.session_state[key] = int(rank) - 1
        st.rerun()
    nxt = next_unreviewed(order, verdicts, pos)
    if n4.button("Next unreviewed", disabled=nxt is None):
        st.session_state[key] = nxt
        st.rerun()

    cid = order[pos]
    row = pd.Series(rows[cid]._asdict())
    crs_wkt = _dtm_crs(str(dtm), dtm.stat().st_mtime_ns)
    if not crs_wkt:
        st.info("The run's DTM has no coordinate system, so candidates cannot be placed on it.")
        return
    to_grid = Transformer.from_crs("EPSG:4326", CRS.from_wkt(crs_wkt), always_xy=True)
    x, y = to_grid.transform(float(row["lon"]), float(row["lat"]))

    left, right = st.columns([3, 1.2])
    with right:
        current = verdicts.get(cid)
        st.markdown(f"**Rank {pos + 1}** of {len(order)} · candidate {cid}")
        st.markdown(f"Verdict: **{VERDICT_LABELS[current.verdict] if current else 'not reviewed'}**")
        height = row.get("relief_m") if pd.notna(row.get("relief_m", np.nan)) else row.get("peak_relief_m")
        facts = [("Height", "—" if height is None or pd.isna(height) else f"{float(height):.2f} m"),
                 ("Area", _fmt(row, "area_m2", "{:.0f}", " m²")),
                 ("Found by", str(row.get("detected_by") or "—")),
                 ("Likeness of a mound", _fmt(row, "likeness")),
                 ("Flank slope", _fmt(row, "flank_slope")),
                 ("Ridge through it", _fmt(row, "through_ridge")),
                 ("Ground points", _fmt(row, "point_density", "{:.1f}", " /m²"))]
        st.markdown("\n".join(f"- {k}: {v}" for k, v in facts))
        tr, pdens = row.get("through_ridge"), row.get("point_density")
        if tr is not None and pd.notna(tr) and float(tr) > RIDGE:
            st.warning("A ridge runs on through it: possibly a road, rail bed, levee or field bank.")
        fs = row.get("flank_slope")
        if fs is not None and pd.notna(fs) and float(fs) > STEEP:
            st.warning("A face much steeper than the ground around it: possibly bedrock, a boulder or a cut edge.")
        if pdens is not None and pd.notna(pdens) and float(pdens) < THIN_POINTS:
            st.warning("Few ground points here: the terrain under it is less certain.")
        note = st.text_input("Note (optional)", value=current.note if current else "", max_chars=300,
                             key=f"review_note_{run_dir.name}_{cid}")
        b1, b2, b3 = st.columns(3)
        clicked = None
        if b1.button("Mound", type="primary", key=f"rv_m_{cid}"):
            clicked = "mound"
        if b2.button("Not a mound", key=f"rv_n_{cid}"):
            clicked = "not_mound"
        if b3.button("Unsure", key=f"rv_u_{cid}"):
            clicked = "unsure"
        if current and st.button("Clear verdict", key=f"rv_c_{cid}"):
            set_verdict(gpkg, cid, None)
            st.rerun()
        if clicked in VERDICTS:
            set_verdict(gpkg, cid, clicked, note)
            verdicts = read_verdicts(gpkg)
            nxt = next_unreviewed(order, verdicts, pos)
            st.session_state[key] = min(pos + 1, len(order) - 1) if nxt is None else nxt
            st.rerun()
        st.markdown(f"[Open in Google Maps](https://www.google.com/maps?q={float(row['lat']):.7f},{float(row['lon']):.7f})")

    with left:
        half = st.radio("Window", WINDOWS_M, index=1, horizontal=True, format_func=lambda w: f"{w} m",
                        key=f"review_window_{run_dir.name}") / 2
        views = [("hillshade_multi", "Hillshade (16 directions)"), ("local_relief", "Local relief")]
        if "openness_negative" in available_views(run_dir):
            views.append(("openness_negative", "Negative openness"))
        area = row.get("area_m2")
        radius = float(np.sqrt(float(area) / np.pi)) if area is not None and pd.notna(area) else 5.0
        ox, oy = to_grid.transform(np.array([float(rows[c].lon) for c in order]),
                                   np.array([float(rows[c].lat) for c in order]))
        near = np.nonzero((np.abs(ox - x) < half) & (np.abs(oy - y) < half))[0]
        others = [(float(ox[i]), float(oy[i]), int(i) + 1) for i in near if i != pos]
        st.image(_figure(run_dir, x, y, half, views, radius, others, dtm.stat().st_mtime_ns), width="stretch")
        st.caption("Yellow: this candidate's footprint (as a circle of its area). Orange: other candidates, "
                   "with their ranks.")
