"""Spacing de-duplication and DBSCAN clustering in meters."""
from __future__ import annotations

import math
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from pyproj import CRS
from rasterio.transform import xy as pix2map_xy

from mayascan.candidate import Candidate
from mayascan.geo import project_points_to_meters
from mayascan.log import LOG
from mayascan.params import Params

try:
    from sklearn.cluster import DBSCAN  # type: ignore
    from sklearn.neighbors import NearestNeighbors  # type: ignore
except Exception:
    DBSCAN = None  # noqa
    NearestNeighbors = None  # noqa


def _auto_dbscan_eps(coords_m: np.ndarray, min_samples: int) -> float:
    if NearestNeighbors is None or coords_m.shape[0] < max(10, min_samples + 1):
        return 150.0
    k = max(2, int(min_samples))
    nn = NearestNeighbors(n_neighbors=min(k + 1, coords_m.shape[0]))
    nn.fit(coords_m)
    dists, _ = nn.kneighbors(coords_m)
    kth = np.sort(dists[:, -1].astype("float64"))

    fallback = float(np.percentile(kth, 80))
    if kth.size < 4 or not np.all(np.isfinite(kth)) or float(kth[-1]) <= float(kth[0]):
        return float(np.clip(fallback, 40.0, 250.0))

    x = np.linspace(0.0, 1.0, kth.size)
    y = (kth - kth[0]) / max(1e-9, float(kth[-1] - kth[0]))
    knee_idx = int(np.argmax(y - x))
    eps = float(kth[knee_idx])
    if knee_idx <= 0 or knee_idx >= kth.size - 1:
        eps = fallback
    return float(np.clip(eps, 40.0, 250.0))


def dedupe_candidates_by_spacing(
    candidates: List[Candidate],
    src_crs: CRS,
    dtm_transform: Any,
    min_spacing_m: float,
) -> Tuple[List[Candidate], int]:
    """
    Score-ordered non-maximum suppression by center spacing in meters.
    Keeps highest-scoring candidate within each local neighborhood.
    """
    if min_spacing_m <= 0.0 or len(candidates) < 2:
        return candidates, 0

    xs_map: List[float] = []
    ys_map: List[float] = []
    for c in candidates:
        x_map, y_map = pix2map_xy(dtm_transform, c.px_y, c.px_x)
        xs_map.append(float(x_map))
        ys_map.append(float(y_map))

    xs = np.array(xs_map, dtype="float64")
    ys = np.array(ys_map, dtype="float64")
    xs_m, ys_m, _ = project_points_to_meters(src_crs, xs, ys)

    order = np.argsort(np.array([-c.score for c in candidates], dtype="float64"))
    keep_mask = np.zeros(len(candidates), dtype=bool)
    kept_idx: List[int] = []
    spacing2 = float(min_spacing_m * min_spacing_m)
    dropped = 0

    for idx in order:
        if kept_idx:
            d2 = (xs_m[kept_idx] - xs_m[idx]) ** 2 + (ys_m[kept_idx] - ys_m[idx]) ** 2
            if float(np.min(d2)) < spacing2:
                dropped += 1
                continue
        keep_mask[idx] = True
        kept_idx.append(int(idx))

    kept = [c for i, c in enumerate(candidates) if bool(keep_mask[i])]
    return kept, dropped


def cluster_candidates_meters(xs_m: np.ndarray, ys_m: np.ndarray, params: Params) -> np.ndarray:
    if DBSCAN is None:
        msg = "sklearn not installed; clustering disabled (cluster_id=-1)."
        LOG.warning(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
        return np.full(xs_m.shape[0], -1, dtype=int)

    coords = np.column_stack([xs_m, ys_m]).astype("float32")

    eps = float(params.cluster_eps_m)
    if params.cluster_eps_mode == "auto":
        eps = _auto_dbscan_eps(coords, int(params.cluster_min_samples))
        LOG.info("DBSCAN eps auto-chosen: %.1f m (min_samples=%d)", eps, params.cluster_min_samples)
    else:
        LOG.info("DBSCAN eps fixed: %.1f m (min_samples=%d)", eps, params.cluster_min_samples)

    model = DBSCAN(eps=eps, min_samples=int(params.cluster_min_samples))
    labels = model.fit_predict(coords)

    out = labels.copy()
    next_id = 1
    mapping: Dict[int, int] = {}
    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        mapping[lab] = next_id
        next_id += 1
    for i, lab in enumerate(labels):
        out[i] = mapping.get(lab, -1)
    return out.astype(int)


def assign_cluster_core_distances(candidates: List[Candidate], xs_m: np.ndarray, ys_m: np.ndarray) -> None:
    """
    Compute distance to the densest candidate within the same cluster.
    Noise candidates do not get a cluster-core distance.
    """
    if not candidates:
        return

    cluster_to_core_idx: Dict[int, int] = {}
    for idx, cand in enumerate(candidates):
        cid = int(cand.cluster_id)
        if cid == -1:
            continue
        cur = cluster_to_core_idx.get(cid)
        if cur is None:
            cluster_to_core_idx[cid] = idx
            continue
        if (cand.density, cand.score) > (candidates[cur].density, candidates[cur].score):
            cluster_to_core_idx[cid] = idx

    for idx, cand in enumerate(candidates):
        cid = int(cand.cluster_id)
        if cid == -1:
            cand.dist_to_core_km = None
            continue
        core_idx = cluster_to_core_idx.get(cid)
        if core_idx is None:
            cand.dist_to_core_km = None
            continue
        dx = float(xs_m[idx] - xs_m[core_idx])
        dy = float(ys_m[idx] - ys_m[core_idx])
        cand.dist_to_core_km = float(math.hypot(dx, dy) / 1000.0)

