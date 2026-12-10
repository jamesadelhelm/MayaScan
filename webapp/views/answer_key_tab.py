"""Answer key tab: mark structures cell by cell, blind to the detector by default, and score runs against the key."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import rasterio
import streamlit as st
from pyproj import CRS

from mayascan.answer_key import (
    CERTAINTIES,
    DEFAULT_MATCH_M,
    TYPES,
    AnswerKey,
    available_views,
    cell_id,
    cells_with_data,
    review_image,
    run_candidates_xy,
    run_dtm_path,
    score_run,
)
from mayascan.log import LOG
from mayascan.qgis_project import try_write_qgis_project

TYPE_COLORS = {"mound": "#e4572e", "platform": "#f3a712", "building": "#a8c686", "linear": "#669bbc", "other": "#c879ff"}
CLICK_GRID_MAX = 40_000  # invisible click targets per image


@st.cache_data(show_spinner=False)
def _grid_info(dtm_path: str, mtime_ns: int, cell_m: float):
    with rasterio.open(dtm_path) as src:
        valid = src.read_masks(1) > 0
        transform = src.transform
        crs_wkt = src.crs.to_wkt() if src.crs else None
    return cells_with_data(valid, transform, cell_m), crs_wkt, abs(transform.a)


@st.cache_data(show_spinner=False)
def _image(run_dir: str, x0: float, y0: float, cell_m: float, view: str, mtime_ns: int):
    return review_image(Path(run_dir), x0, y0, cell_m, view)


def default_key_path(run_dir: Path) -> Path:
    return run_dir.parent / "answer_keys" / f"{run_dir.name}.geojson"


def _figure(img, extent, x0, y0, cell_m, key: AnswerKey, cands, res):
    left, right, bottom, top = extent
    h, w = img.shape
    relief = "relief" in st.session_state.get("ak_view", "local_relief")
    if not np.isfinite(img).any():
        lo, hi = 0.0, 1.0
    elif relief:  # symmetric about level ground, and never stretched so far that flat ground looks rough
        v = max(0.3, float(np.nanpercentile(np.abs(img), 99)))
        lo, hi = -v, v
    else:
        lo, hi = np.nanpercentile(img, [2, 98])
    xs = left + (np.arange(w) + 0.5) * (right - left) / w
    ys = top - (np.arange(h) + 0.5) * (top - bottom) / h
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=img, x=xs, y=ys, colorscale="RdBu_r" if relief else "Greys_r", zmin=lo, zmax=hi, showscale=False, hoverinfo="skip"))
    # Click targets: an invisible point on every cell (every few cells for large images).
    step = max(1, int(np.ceil(np.sqrt(h * w / CLICK_GRID_MAX))))
    gx, gy = np.meshgrid(xs[::step], ys[::step])
    fig.add_trace(go.Scattergl(x=gx.ravel(), y=gy.ravel(), mode="markers", name="click",
                               marker=dict(size=max(4, 2 * step), opacity=0.0), hoverinfo="none", showlegend=False))
    fig.add_shape(type="rect", x0=x0, x1=x0 + cell_m, y0=y0, y1=y0 + cell_m, line=dict(color="#ffd400", width=2))
    for t in TYPES:
        pts = [s for s in key.structures if s.type == t and left <= s.x < right and bottom <= s.y < top]
        if pts:
            fig.add_trace(go.Scatter(
                x=[s.x for s in pts], y=[s.y for s in pts], mode="markers", name=t,
                marker=dict(size=14, color=TYPE_COLORS[t], symbol=["circle" if s.certainty == "certain" else "circle-open"
                                                                   for s in pts], line=dict(color="black", width=1.5)),
                customdata=[s.id for s in pts], hovertemplate=f"{t}<extra></extra>",
            ))
    if cands is not None and len(cands):
        fig.add_trace(go.Scatter(x=cands[:, 0], y=cands[:, 1], mode="markers", name="detector candidates",
                                 marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color="#00e5ff", width=2),
                                             symbol="square-open"), hoverinfo="skip"))
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=0, b=0), dragmode=False, clickmode="event+select",
                      legend=dict(orientation="h", y=-0.02), uirevision="keep")
    fig.update_xaxes(range=[left, right], showticklabels=False, constrain="domain")
    fig.update_yaxes(range=[bottom, top], showticklabels=False, scaleanchor="x", scaleratio=1)
    return fig


def _selected_points(event) -> list:
    """The clicked points of a plotly chart event (a dict-like object in recent Streamlit)."""
    if event is None:
        return []
    selection = event.get("selection") if isinstance(event, dict) else getattr(event, "selection", None)
    if selection is None:
        return []
    points = selection.get("points") if isinstance(selection, dict) else getattr(selection, "points", None)
    return list(points or [])


def handle_click(points: list, key: AnswerKey, cell, type_: str, certainty: str, seen: bool, res: float) -> str:
    """Apply a click to the key: "removed", "added", "outside" or "" (nothing clicked)."""
    if not points:
        return ""
    p = points[0]
    sid = p.get("customdata")
    if isinstance(sid, list):
        sid = sid[0] if sid else None
    if sid:  # a structure marker
        before = len(key.structures)
        key.structures = [s for s in key.structures if s.id != sid]
        return "removed" if len(key.structures) < before else ""
    x, y = float(p["x"]), float(p["y"])
    if not (cell[0] <= x < cell[0] + key.cell_m and cell[1] <= y < cell[1] + key.cell_m):
        return "outside"
    if key.remove_near(x, y, radius_m=max(2.0, 3 * res)) is not None:  # right next to a marker: undo it
        return "removed"
    key.add(x, y, type_, certainty, seen_candidates=seen)
    return "added"


def render_answer_key_tab(run_dir: Path) -> None:
    st.markdown("#### Answer key")
    st.caption(
        "Mark every structure you can see in each cell, then mark the cell reviewed. Recall and precision are "
        "counted only in reviewed cells, so finish a cell before moving on. Candidates are hidden by default so the "
        "key does not lean toward the detector; structures marked after showing them are recorded as such."
    )
    dtm = run_dtm_path(run_dir)
    if dtm is None:
        st.info("This run has no DTM (dtm.tif or dtm.vrt) to review.")
        return

    c1, c2 = st.columns([3, 1])
    key_path = Path(c1.text_input("Answer key file", value=str(default_key_path(run_dir)), key=f"ak_path_{run_dir}"))
    if not key_path.exists():
        cell_m = c2.selectbox("Cell size (m)", [50.0, 100.0, 200.0], index=1, key="ak_new_cell")
        with rasterio.open(dtm) as src:
            crs = CRS.from_wkt(src.crs.to_wkt()) if src.crs else None
        if crs is None:
            st.error("The run's DTM has no CRS.")
            return
        if st.button("Create answer key", type="primary"):
            AnswerKey(crs, float(cell_m)).save(key_path)
            try_write_qgis_project(run_dir, LOG, key_path)  # so the run's QGIS project shows the key
            st.rerun()
        st.caption(f"A new key uses the run's grid ({crs.name}) and is saved as GeoJSON, so it also opens in QGIS.")
        return
    try:
        key = AnswerKey.load(key_path)
    except (OSError, ValueError) as exc:
        st.error(f"Could not read the answer key: {exc}")
        return

    cells, crs_wkt, res = _grid_info(str(dtm), dtm.stat().st_mtime_ns, key.cell_m)
    if crs_wkt is None or not CRS.from_wkt(crs_wkt).equals(key.crs, ignore_axis_order=True):
        st.error(f"This key's grid is in {key.crs.name}; the run's DTM is in another CRS. Use a run of the same area "
                 "and CRS, or a new key.")
        return
    if not cells:
        st.info("The DTM has no cell with enough data to review.")
        return

    reviewed_here = [c for c in cells if key.is_reviewed(*c)]
    state_key = f"ak_cell_{key_path}"
    if state_key not in st.session_state or st.session_state[state_key] >= len(cells):
        st.session_state[state_key] = next((i for i, c in enumerate(cells) if not key.is_reviewed(*c)), 0)
    i = st.session_state[state_key]
    cell = cells[i]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cells reviewed", f"{len(reviewed_here)} / {len(cells)}")
    m2.metric("Structures marked", len(key.structures))
    m3.metric("This cell", f"{i + 1} of {len(cells)}")
    m4.metric("Cell", cell_id(*cell))

    views = available_views(run_dir)
    o1, o2, o3, o4 = st.columns([2, 1.3, 1.3, 1.4])
    view = o1.selectbox("View", list(views), format_func=views.get, key="ak_view")
    type_ = o2.selectbox("Type", TYPES, key="ak_type")
    certainty = o3.radio("Certainty", CERTAINTIES, horizontal=True, key="ak_certainty")
    seen_flag = f"ak_seen_{key_path}_{cell_id(*cell)}"
    show = o4.toggle("Show detector candidates", key=f"ak_show_{cell_id(*cell)}",
                     help="Once shown for a cell, structures added there are recorded as seen with candidates.")
    if show:
        st.session_state[seen_flag] = True
    seen = bool(st.session_state.get(seen_flag, False))

    img, extent = _image(str(run_dir), cell[0], cell[1], key.cell_m, view, dtm.stat().st_mtime_ns)
    cands = None
    if show and (run_dir / "candidates.csv").exists():
        xy = np.array(run_candidates_xy(run_dir, key.crs), dtype=float).reshape(-1, 2)
        left, right, bottom, top = extent
        cands = xy[(xy[:, 0] >= left) & (xy[:, 0] < right) & (xy[:, 1] >= bottom) & (xy[:, 1] < top)]

    click_key = f"ak_click_{key_path}_{st.session_state.get('ak_clicks', 0)}"
    event = st.plotly_chart(_figure(img, extent, cell[0], cell[1], key.cell_m, key, cands, res),
                            on_select="rerun", selection_mode=("points",), key=click_key,
                            config={"displayModeBar": False, "scrollZoom": False}, use_container_width=True)
    outcome = handle_click(_selected_points(event), key, cell, type_, certainty, seen, res)
    if outcome == "outside":
        st.toast("Click inside the yellow cell; the margin belongs to the neighbouring cells.")
    if outcome in ("added", "removed"):
        key.save(key_path)
    if outcome:
        st.session_state["ak_clicks"] = st.session_state.get("ak_clicks", 0) + 1  # a fresh chart clears the selection
        st.rerun()
    st.caption("Click the image to mark a structure (filled: certain, open: probable). Click a marker to remove it. "
               "The yellow square is the cell; the margin around it is for context.")

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("◀ Previous cell", disabled=i == 0):
        st.session_state[state_key] = i - 1
        st.rerun()
    done = key.is_reviewed(*cell)
    if b2.button("Undo reviewed" if done else "✔ Cell reviewed, next", type="secondary" if done else "primary"):
        if done:
            key.unmark_reviewed(*cell)
        else:
            key.mark_reviewed(*cell, seen_candidates=seen)
            st.session_state[state_key] = next(
                (j for j in list(range(i + 1, len(cells))) + list(range(0, i)) if not key.is_reviewed(*cells[j])), i)
        key.save(key_path)
        st.rerun()
    if b3.button("Next cell ▶", disabled=i >= len(cells) - 1):
        st.session_state[state_key] = i + 1
        st.rerun()
    if b4.button("Next unreviewed"):
        st.session_state[state_key] = next((j for j, c in enumerate(cells) if not key.is_reviewed(*c)), i)
        st.rerun()

    with st.expander("Score this run against the key", expanded=bool(key.reviewed)):
        if not key.reviewed:
            st.caption("Mark cells reviewed to score.")
        elif not (run_dir / "candidates.csv").exists():
            st.caption("This run has no candidates.csv.")
        else:
            s1, s2 = st.columns(2)
            match_m = s1.number_input("Match radius (m)", min_value=1.0, max_value=50.0, value=DEFAULT_MATCH_M, step=1.0)
            certain_only = s2.checkbox("Certain structures only")
            result = score_run(run_dir, key, float(match_m), certain_only)
            st.markdown(result.as_markdown(float(match_m)))
            st.caption(
                "Only reviewed cells count. 'Random candidates would get' is the rate the same number of candidates, "
                "placed at random on the reviewed data, would reach. Blind structures were marked with candidates "
                "hidden; they give the fairest recall. Score other runs of the same area with "
                f"`python -m mayascan.answer_key RUN_DIR {key_path}`."
            )
