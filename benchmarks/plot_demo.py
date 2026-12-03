#!/usr/bin/env python3
"""Render assets/demo_effigy.png from a finished run of the bundled sample tile.

Usage: python benchmarks/plot_demo.py runs/demo
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Transformer  # noqa: E402

from benchmarks.effigy_mounds import KNOWN_MOUNDS  # noqa: E402
from mayascan.terrain import hillshade, load_raster  # noqa: E402


def main(run_dir: Path) -> None:
    dtm, prof = load_raster(run_dir / "dtm.tif")
    lrm, _ = load_raster(run_dir / "lrm.tif")
    to_map = Transformer.from_crs("EPSG:4326", prof["crs"], always_xy=True)
    inv = ~prof["transform"]

    def to_px(lon: float, lat: float) -> tuple[float, float]:
        return inv * to_map.transform(lon, lat)

    cands = pd.read_csv(run_dir / "candidates.csv")
    cand_px = [to_px(r.lon, r.lat) for r in cands.itertuples()]
    mound_px = [to_px(lon, lat) for _, lat, lon in KNOWN_MOUNDS]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), constrained_layout=True)
    axes[0].imshow(hillshade(dtm, 1.0), cmap="gray")
    axes[0].set_title("Hillshade of the LiDAR ground model")
    im = axes[1].imshow(lrm, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_title("Multi-scale Local Relief Model")
    fig.colorbar(im, ax=axes[1], label="local relief (m)", shrink=0.8)
    for ax in axes:
        ax.scatter(*zip(*cand_px), s=110, facecolors="none", edgecolors="#f59e0b", linewidths=2,
                   label="MayaScan candidate")
        ax.scatter(*zip(*mound_px), s=130, marker="x", c="#16a34a", linewidths=3, label="Known mound (OSM)")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(loc="lower left", framealpha=0.95)
    fig.savefig(REPO / "assets" / "demo_effigy.png", dpi=90)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
