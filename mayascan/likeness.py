"""How likely a candidate is to be a mound: a learned model over what the detector measures of it.

Mound.likeness is the probability, from gradient-boosted trees, that a candidate is a registered or
mapped mound. The trees read the detector's own measurements of the candidate (height, footprint,
template fits, retention, flank slope, regularity, ridge) and a description of the terrain within 30 m
of its top (context_features): how the ground falls away from the top ring by ring, how evenly it falls
in eight directions, how round the rings are, the slope and roughness of the ground around it, and the
curvature of the top. They were fitted on the tuning sites of the US, Dutch, Scottish, Welsh and
Norwegian benchmarks, each weighted equally, by benchmarks/fit_likeness.py, which writes the trees to
likeness_model.json beside this module. Only numpy is needed to evaluate them.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .mounds import Mound

MODEL_PATH = Path(__file__).with_name("likeness_model.json")
CONTEXT_M = 30.0  # the terrain described reaches this far from the top
GROUND_M = (20.0, 30.0)  # the ground plane is fitted to this ring
RING_STEP_M = 1.0  # the fall from the top is measured in rings this wide...
RINGS = 20  # ...out to this many of them
SECTOR_REACH_M = (1.0, 15.0)  # in each of 8 directions, the lowest point this far out
MAX_GAP_SHARE = 0.1  # with more nodata than this in the window, the terrain is not described
SOURCES = ("summit", "dome", "linear")


def _finite(v: Optional[float], default: float = 0.0) -> float:
    return float(v) if v is not None and math.isfinite(v) else default


def likeness_terms(m: "Mound", res_m: float) -> Dict[str, float]:
    """The detector's measurements of a candidate, transformed as the model reads them."""
    log_area = math.log(max(_finite(m.area_m2, 1.0), 1.0))
    return {
        "log_height": math.log(max(_finite(m.score_m), 0.05)),  # relief (m)
        "log_area": log_area,  # footprint at half height (m²)
        "log_area_sq": log_area * log_area,
        # how cleanly a mound template fits the top: a dome, or a straight ridge for long mounds
        "shape_fit": min(max(_finite(m.dome_fit), _finite(m.ridge_fit), 0.0), 20.0) / 10.0,
        "retention": min(max(_finite(m.retention, 1.0), -1.0), 2.0),  # relief kept when smoothed at 2.5 m
        "flank_slope": _finite(m.flank_slope),  # steepest flank less the slope of the ground around
        "regularity": _finite(m.regularity(res_m), 1.0),  # convex footprint, top on its midline
        "ground_roughness": math.log1p(max(_finite(m.ground_roughness), 0.0)),  # RMS of the ground 18–30 m out
        "through_ridge": math.log1p(max(_finite(m.through_ridge), 0.0)),
    }


class _Window:
    """Masks and the ground-plane solver for one cell size."""

    def __init__(self, res_m: float):
        self.half = int(math.ceil(CONTEXT_M / res_m))
        rr, cc = np.mgrid[-self.half:self.half + 1, -self.half:self.half + 1].astype(float)
        self.rr, self.cc = rr, cc
        d = np.hypot(rr, cc) * res_m
        ang = np.arctan2(rr, cc)
        self.ground = (d >= GROUND_M[0]) & (d <= GROUND_M[1])
        design = np.c_[rr[self.ground], cc[self.ground], np.ones(int(self.ground.sum()))]
        self.solve = np.linalg.pinv(design)
        half_ring = max(RING_STEP_M, res_m) / 2  # at least a cell wide, so no ring is empty on coarse rasters
        self.top = d <= max(1.5, half_ring)
        self.rings = [(d >= k * RING_STEP_M - half_ring) & (d < k * RING_STEP_M + half_ring) for k in range(1, RINGS + 1)]
        self.round = {k: (d >= k - half_ring) & (d < k + half_ring) for k in (3, 6, 10, 15)}
        reach = (d >= SECTOR_REACH_M[0]) & (d <= SECTOR_REACH_M[1])
        self.sectors = []
        for k in range(8):
            off = np.abs(((ang - k * math.pi / 4) + math.pi) % (2 * math.pi) - math.pi)
            s = reach & (off < math.pi / 8)
            self.sectors.append((s, d[s]))
        self.inner = d <= max(3.0, res_m)
        self.outer = (d >= 4.0) & (d <= max(10.0, 4.0 + 2 * res_m))


@lru_cache(maxsize=8)
def _window(res_m: float) -> _Window:
    return _Window(res_m)


def context_names() -> List[str]:
    names = ["top", "bg_slope", "ann_rough"] + [f"p{k}" for k in range(1, RINGS + 1)]
    names += [f"ring_sd{k}" for k in (3, 6, 10, 15)]
    names += ["drop_min", "drop_2", "drop_med", "drop_max", "closed03", "dist_med", "lap_top", "lap_ring"]
    return names


def context_features(dtm: np.ndarray, row: int, col: int, res_m: float) -> Dict[str, float]:
    """The terrain within CONTEXT_M of a top, described about a plane fitted to the ground around it.

    All NaN when the window leaves the raster or holds more than MAX_GAP_SHARE nodata (the model
    has a branch for that). Heights are in metres, slopes in m/m, curvature in 1/m.
    """
    w = _window(float(res_m))
    h = w.half
    nan = {k: math.nan for k in context_names()}
    if row - h < 0 or col - h < 0 or row + h >= dtm.shape[0] or col + h >= dtm.shape[1]:
        return nan
    win = np.asarray(dtm[row - h:row + h + 1, col - h:col + h + 1], dtype=float)
    gaps = ~np.isfinite(win)
    if gaps.mean() > MAX_GAP_SHARE:
        return nan
    if gaps.any():
        win = np.where(gaps, np.nanmedian(win), win)
    a, b, c0 = w.solve @ win[w.ground]
    res = win - (a * w.rr + b * w.cc + c0)
    top = float(res[w.top].mean())
    f: Dict[str, float] = {"top": top, "bg_slope": math.hypot(a, b) / res_m, "ann_rough": float(np.std(res[w.ground]))}
    for k, ring in enumerate(w.rings, start=1):
        f[f"p{k}"] = float(res[ring].mean()) - top
    for k, ring in w.round.items():
        f[f"ring_sd{k}"] = float(np.std(res[ring]))
    drops, dists = [], []
    for s, d in w.sectors:
        v = res[s]
        i = int(np.argmin(v))
        drops.append(top - float(v[i]))
        dists.append(float(d[i]))
    drops.sort()
    f.update(drop_min=drops[0], drop_2=drops[1], drop_med=float(np.median(drops)), drop_max=drops[-1],
             closed03=float(sum(x >= 0.3 for x in drops)), dist_med=float(np.median(dists)))
    lap = (np.roll(res, 1, 0) + np.roll(res, -1, 0) + np.roll(res, 1, 1) + np.roll(res, -1, 1) - 4 * res) / (res_m * res_m)
    f["lap_top"] = float(lap[w.inner].mean())
    f["lap_ring"] = float(lap[w.outer].mean())
    return f


def feature_row(m: "Mound", res_m: float, ranking_height_m: float, context: Dict[str, float]) -> Dict[str, float]:
    """Everything the model reads about one candidate. ``ranking_height_m`` is its height for ranking
    before the likeness factor (mounds.rank_height with likeness off)."""
    f = likeness_terms(m, res_m)
    f["log_rank_height"] = math.log(max(_finite(ranking_height_m), 0.01))
    f["dome_fit"] = _finite(m.dome_fit)
    for s in SOURCES:
        f[f"is_{s}"] = float(m.source == s)
    f.update(context)
    return f


class TreeModel:
    """Gradient-boosted trees (from scikit-learn's HistGradientBoostingClassifier), evaluated with numpy."""

    def __init__(self, spec: dict):
        self.features: List[str] = list(spec["features"])
        self.baseline = float(spec["baseline"])
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in spec["trees"]]

    def raw(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1, len(self.features))
        out = np.full(len(x), self.baseline)
        rows = np.arange(len(x))
        for t in self.trees:
            node = np.zeros(len(x), dtype=np.int64)
            while True:
                inner = ~t["leaf"][node].astype(bool)
                if not inner.any():
                    break
                n = node[inner]
                v = x[rows[inner], t["feature"][n]]
                left = np.where(np.isnan(v), t["missing_left"][n].astype(bool), v <= t["threshold"][n])
                node[inner] = np.where(left, t["left"][n], t["right"][n])
            out += t["value"][node]
        return out

    def probability(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(self.raw(x), -50.0, 50.0)))

    def matrix(self, rows: Sequence[Dict[str, float]]) -> np.ndarray:
        return np.array([[r.get(k, math.nan) for k in self.features] for r in rows], dtype=float).reshape(
            -1, len(self.features))


@lru_cache(maxsize=1)
def model() -> TreeModel:
    return TreeModel(json.loads(MODEL_PATH.read_text(encoding="utf-8")))


def score_candidates(mounds: Sequence["Mound"], dtm: np.ndarray, res_m: float, ranking_heights: Sequence[float]) -> None:
    """Set each candidate's likeness (and keep the terrain description it was computed from)."""
    if not mounds:
        return
    rows = []
    for m, h in zip(mounds, ranking_heights):
        m.context = context_features(dtm, m.peak_row, m.peak_col, res_m)
        m.features = feature_row(m, res_m, h, m.context)
        rows.append(m.features)
    tm = model()
    for m, p in zip(mounds, tm.probability(tm.matrix(rows))):
        m.likeness = float(p)
