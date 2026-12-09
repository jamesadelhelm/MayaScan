"""Diagnostic plots and candidate cutouts."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np

from mayascan.candidate import Candidate
from mayascan.log import LOG
from mayascan.params import Params
from mayascan.terrain import hillshade


def _bins(values: np.ndarray, n: int = 30) -> dict:
    """Histogram arguments that survive values spread over a span too small for n bins."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"bins": n}
    lo, hi = float(v.min()), float(v.max())
    if hi - lo <= 1e-6 * max(1.0, abs(hi)):
        return {"bins": 1, "range": (lo - 0.5, hi + 0.5)}
    return {"bins": n}


def make_plots(out_dir: Path, lrm: np.ndarray, density: np.ndarray, candidates: List[Candidate]) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 8))
    plt.imshow(density, cmap="gray", vmin=0.0, vmax=1.0)
    plt.title("Settlement Density (normalized)")
    plt.colorbar()
    p = plots_dir / "density.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote density PNG: %s", p)

    plt.figure(figsize=(10, 8))
    # robust clip for display only
    lrm_vals = lrm[np.isfinite(lrm)]
    if lrm_vals.size:
        lo, hi = np.percentile(lrm_vals, [2, 98])
    else:
        lo, hi = -1.0, 1.0
    lo, hi = float(lo), float(hi)
    if hi <= lo:
        lo, hi = -1.0, 1.0
    lrm_show = np.clip(np.where(np.isfinite(lrm), lrm, 0.0), lo, hi)
    plt.imshow(lrm_show, cmap="gray", vmin=lo, vmax=hi)
    xs = [c.px_x for c in candidates]
    ys = [c.px_y for c in candidates]
    plt.scatter(xs, ys, s=12)
    plt.title("Candidates overlay on combined LRM")
    p = plots_dir / "candidates_overlay.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote overlay PNG: %s", p)

    scores = np.array([c.score for c in candidates], dtype=float)
    peaks = np.array([c.peak_relief_m for c in candidates], dtype=float)
    supports = np.array([c.consensus_support for c in candidates], dtype=float)
    prominence = np.array([c.prominence_m for c in candidates], dtype=float)
    areas = np.array([c.area_m2 for c in candidates], dtype=float)
    extents = np.array([c.extent for c in candidates], dtype=float)
    aspects = np.array([c.aspect for c in candidates], dtype=float)
    compactness = np.array([c.compactness for c in candidates], dtype=float)
    solidity = np.array([c.solidity for c in candidates], dtype=float)

    plt.figure(figsize=(10, 5))
    plt.hist(scores[scores > 0], **_bins(scores[scores > 0]))
    plt.title("Score distribution (score>0)")
    plt.xlabel("score")
    plt.ylabel("count")
    p = plots_dir / "score_hist.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote plot: %s", p)

    plt.figure(figsize=(10, 5))
    plt.hist(peaks, **_bins(peaks))
    plt.title("Peak relief distribution")
    plt.xlabel("peak relief (m)")
    plt.ylabel("count")
    p = plots_dir / "peak_relief_hist.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote plot: %s", p)

    plt.figure(figsize=(10, 5))
    plt.hist(supports, bins=max(5, int(np.max(supports)) + 1 if supports.size else 5))
    plt.title("Consensus support distribution")
    plt.xlabel("support count")
    plt.ylabel("count")
    p = plots_dir / "consensus_support_hist.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote plot: %s", p)

    plt.figure(figsize=(10, 5))
    plt.hist(prominence, **_bins(prominence))
    plt.title("Local prominence distribution")
    plt.xlabel("prominence (m)")
    plt.ylabel("count")
    p = plots_dir / "prominence_hist.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote plot: %s", p)

    plt.figure(figsize=(10, 5))
    plt.hist(areas, **_bins(areas))
    plt.title("Area distribution")
    plt.xlabel("area (m^2)")
    plt.ylabel("count")
    p = plots_dir / "area_hist.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote plot: %s", p)

    plt.figure(figsize=(10, 5))
    plt.hist(extents, bins=30, range=(0, 1))
    plt.title("Extent distribution (bbox fill)")
    plt.xlabel("extent (0..1)")
    plt.ylabel("count")
    p = plots_dir / "extent_hist.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote plot: %s", p)

    plt.figure(figsize=(10, 5))
    plt.hist(aspects, **_bins(aspects))
    plt.title("Aspect ratio distribution (>=1)")
    plt.xlabel("aspect")
    plt.ylabel("count")
    p = plots_dir / "aspect_hist.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote plot: %s", p)

    plt.figure(figsize=(10, 5))
    plt.hist(compactness, bins=30, range=(0, 1))
    plt.title("Compactness distribution (4*pi*A/P^2)")
    plt.xlabel("compactness (0..1)")
    plt.ylabel("count")
    p = plots_dir / "compactness_hist.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote plot: %s", p)

    plt.figure(figsize=(10, 5))
    plt.hist(solidity, bins=30, range=(0, 1))
    plt.title("Solidity distribution (area / convex_hull_area)")
    plt.xlabel("solidity (0..1)")
    plt.ylabel("count")
    p = plots_dir / "solidity_hist.png"
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close()
    LOG.info("Wrote plot: %s", p)


def _clamp_window(x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x0c = max(0, min(w, x0))
    y0c = max(0, min(h, y0))
    x1c = max(0, min(w, x1))
    y1c = max(0, min(h, y1))
    if x1c <= x0c:
        x1c = min(w, x0c + 1)
    if y1c <= y0c:
        y1c = min(h, y0c + 1)
    return x0c, y0c, x1c, y1c


def generate_candidate_panels(
    out_dir: Path,
    run_name: str,
    dtm: np.ndarray,
    lrm: np.ndarray,
    params: Params,
    candidates: List[Candidate],
    top_n: int,
    res_m: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    img_dir = out_dir / "html" / "img"
    img_dir.mkdir(parents=True, exist_ok=True)

    hs = hillshade(dtm, res_m=res_m)

    sorted_c = sorted(candidates, key=lambda c: c.score, reverse=True)
    take = sorted_c[: max(0, int(top_n))]

    half_pix = int(round((params.cutout_size_m / res_m) / 2.0))
    LOG.info("Generating cutouts: size=%.1fm (~%d px), top_n=%d", params.cutout_size_m, half_pix * 2, len(take))

    H, W = lrm.shape[:2]

    for c in take:
        cx = int(round(c.px_x))
        cy = int(round(c.px_y))

        x0, y0, x1, y1 = _clamp_window(cx - half_pix, cy - half_pix, cx + half_pix, cy + half_pix, W, H)

        lrm_crop = lrm[y0:y1, x0:x1]
        hs_crop = hs[y0:y1, x0:x1]

        vals = lrm_crop[np.isfinite(lrm_crop)]
        if vals.size:
            lo, hi = np.percentile(vals, [2, 98])
        else:
            lo, hi = -1.0, 1.0
        lo = float(lo)
        hi = float(hi)
        if hi <= lo:
            lo, hi = -1.0, 1.0
        lrm_show = np.clip(np.where(np.isfinite(lrm_crop), lrm_crop, 0.0), lo, hi)

        fig = plt.figure(figsize=(10, 5))
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.imshow(lrm_show, cmap="gray", vmin=lo, vmax=hi)
        ax1.scatter([cx - x0], [cy - y0], s=18)
        ax1.set_title("LRM")
        ax1.set_axis_off()

        ax2 = fig.add_subplot(1, 2, 2)
        ax2.imshow(hs_crop, cmap="gray", vmin=0.0, vmax=1.0)
        ax2.scatter([cx - x0], [cy - y0], s=18)
        ax2.set_title("Hillshade")
        ax2.set_axis_off()

        fig.suptitle(
            f"{run_name} — cand {c.cand_id} | score {c.score:.3f} | dens {c.density:.3f} | "
            f"peak {c.peak_relief_m:.2f}m | prom {c.prominence_m:.2f}m | extent {c.extent:.2f}",
            fontsize=10,
        )

        fname = f"cand_{c.cand_id:04d}_panel.png"
        out_path = img_dir / fname
        fig.tight_layout()
        fig.savefig(out_path, dpi=int(params.cutout_dpi), bbox_inches="tight")
        plt.close(fig)

        c.img_relpath = f"html/img/{fname}"

