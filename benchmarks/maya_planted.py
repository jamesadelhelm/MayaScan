#!/usr/bin/env python3
"""
Planted Maya-like structures: how often house mounds and platforms are found and ranked.

No public Maya LiDAR comes with a georeferenced map of structures (docs/VALIDATION.md), so this
benchmark plants idealized ones into real terrain and checks which the detector reports:

- house mounds: low rectangular platforms 0.2-0.8 m high, 4-12 m across, with slumped edges 1-2 m wide;
- platforms: 1-3 m high, 10-30 m across, with flat tops and sides 2-4 m wide;

both at random orientations, eight of each per DTM, at least 60 m apart, 45 m from the edge of the
data and 50 m from mapped mounds. A structure is found when a candidate's top lies on it or within
5 m of it. Recall is given at the default output and among the top 25 candidates per km², where
planted structures must outrank the real terrain (and any real, unmapped structures in it).

The terrain is the US mound benchmark's tuning or test DTMs, or any 1 m DTMs given with --dtm, such as
a MayaScan run's dtm.tif over Maya lowland forest. Only totals are printed, no positions.

The likeness model is trained with structures made by this generator (benchmarks/fit_likeness.py,
on other benchmarks' ground), so these recalls show that such shapes are not pushed down; they are
upper bounds for real, eroded structures, not a measure of them.

Run:
    python benchmarks/maya_planted.py --split tune
    python benchmarks/maya_planted.py --dtm runs/SOME_RUN/dtm.tif --seeds 6
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import us_mounds  # noqa: E402

from mayascan import pipeline  # noqa: E402
from mayascan.mounds import MoundSettings, detect_mounds, rank_height  # noqa: E402
from mayascan.params import Params  # noqa: E402
from mayascan.threedep import default_cache_dir  # noqa: E402

KINDS = {  # ranges drawn uniformly: long and short side (m), height (m), width of the sloping edge (m)
    "house": {"long": (5.0, 12.0), "short": (4.0, 9.0), "height": (0.2, 0.8), "edge": (1.0, 2.0)},
    "platform": {"long": (12.0, 30.0), "short": (10.0, 25.0), "height": (1.0, 3.0), "edge": (2.0, 4.0)},
}
PER_KIND = 8
SPACING_M = 60.0
EDGE_M = 45.0
AWAY_FROM_TRUTH_M = 50.0
MATCH_PAD_M = 5.0
BUDGET = 25
REACH_PX = 25  # a structure's half-diagonal stays within this many cells of its centre


def plant(dtm: np.ndarray, truth: list[dict], rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    """Add structures to a 1 m DTM; return the new DTM and the planted structures."""
    valid = np.isfinite(dtm)
    h, w = dtm.shape
    yy, xx = np.mgrid[:h, :w]
    ok = ndi.binary_erosion(valid, iterations=int(EDGE_M), border_value=0)
    for t in truth:
        ok &= (yy - t["row"]) ** 2 + (xx - t["col"]) ** 2 > AWAY_FROM_TRUTH_M**2
    cells = np.argwhere(ok)
    rng.shuffle(cells)
    out = dtm.astype(np.float32).copy()
    planted: list[dict] = []
    want = [k for k in KINDS for _ in range(PER_KIND)]
    for r, c in cells:
        if not want:
            break
        if any((r - p["row"]) ** 2 + (c - p["col"]) ** 2 < SPACING_M**2 for p in planted):
            continue
        kind = want.pop()
        s = KINDS[kind]
        a, b = rng.uniform(*s["long"]), rng.uniform(*s["short"])
        long_m, short_m = max(a, b), min(a, b)
        height, edge, angle = rng.uniform(*s["height"]), rng.uniform(*s["edge"]), rng.uniform(0.0, math.pi)
        r0, r1, c0, c1 = max(0, r - REACH_PX), min(h, r + REACH_PX + 1), max(0, c - REACH_PX), min(w, c + REACH_PX + 1)
        u, v = _along_across(yy[r0:r1, c0:c1], xx[r0:r1, c0:c1], r, c, angle)
        inside = np.minimum(long_m / 2 - np.abs(u), short_m / 2 - np.abs(v))  # distance in from the nearest side
        t = np.clip(inside / edge, 0.0, 1.0)
        out[r0:r1, c0:c1] += (height * t * t * (3 - 2 * t)).astype(np.float32)  # smoothstep up to a flat top
        planted.append({"row": float(r), "col": float(c), "kind": kind, "long": long_m, "short": short_m,
                        "height": height, "angle": angle})
    out[~valid] = np.nan
    return out, planted


def _along_across(rows, cols, r: float, c: float, angle: float):
    dy, dx = rows - r, cols - c
    return dx * math.cos(angle) + dy * math.sin(angle), -dx * math.sin(angle) + dy * math.cos(angle)


def on_structure(rows: np.ndarray, cols: np.ndarray, p: dict) -> np.ndarray:
    """Which of the points (row, col) lie on the planted structure or within MATCH_PAD_M of it."""
    u, v = _along_across(np.asarray(rows, float), np.asarray(cols, float), p["row"], p["col"], p["angle"])
    return (np.abs(u) <= p["long"] / 2 + MATCH_PAD_M) & (np.abs(v) <= p["short"] / 2 + MATCH_PAD_M)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["tune", "test", "all"], default="tune", help="US mound benchmark sites to plant in")
    ap.add_argument("--dtm", type=Path, action="append", help="Plant in this 1 m DTM instead (repeatable)")
    ap.add_argument("--seeds", type=int, default=1, help="Plantings per DTM")
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.ERROR)

    if args.dtm:
        terrains = [(p.name, (lambda p=p: p), []) for p in args.dtm]
    else:
        doc = json.loads(us_mounds.TRUTH.read_text(encoding="utf-8"))
        terrains = [(s["id"], (lambda s=s: us_mounds.site_dtm(s, args.cache_dir)),
                     [f for f in doc["features"] if f["properties"]["site"] == s["id"]])
                    for s in doc["sites"] if args.split in ("all", s["split"])]
    params = Params(terrain_views=False, html_report=False)
    cut = params.mound_min_prominence_m
    tally = {k: [0, 0, 0] for k in KINDS}
    area, cost = 0.0, 0
    for name, dtm_fn, feats in terrains:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                terrain = pipeline._build_terrain(dtm_fn(), Path(tmp), params)
        except Exception as exc:  # one bad download should not stop the run
            print(f"{name}: skipped ({exc})", file=sys.stderr)
            continue
        if abs(terrain.res_m - 1.0) > 1e-6:
            print(f"{name}: skipped (resolution {terrain.res_m:g} m; give a 1 m DTM, such as a MayaScan run's dtm.tif)",
                  file=sys.stderr)
            continue
        truth = us_mounds.truth_in_pixels(feats, terrain) if feats else []
        km2 = float(np.isfinite(terrain.dtm).sum()) / 1e6
        area += km2 * args.seeds
        cost += sum(m.score_m >= cut for m in detect_mounds(terrain.dtm, 1.0, MoundSettings())) * args.seeds
        for seed in range(args.seeds):
            rng = np.random.default_rng(zlib.crc32(f"maya:{name}:{seed}".encode()))
            planted_dtm, planted = plant(terrain.dtm, truth, rng)
            found = detect_mounds(planted_dtm, 1.0, MoundSettings(min_prominence_m=0.05))
            rows = np.array([m.peak_row for m in found], float)
            cols = np.array([m.peak_col for m in found], float)
            default = np.array([m.score_m >= cut for m in found], bool)
            top = np.zeros(len(found), bool)
            top[np.argsort([-rank_height(m) for m in found], kind="stable")[:max(1, round(BUDGET * km2))]] = True
            for p in planted:
                on = on_structure(rows, cols, p) if len(found) else np.zeros(0, bool)
                t = tally[p["kind"]]
                t[0] += 1
                t[1] += bool((on & default).any())
                t[2] += bool((on & top).any())
        print(f"{name:<28} done", file=sys.stderr, flush=True)

    where = f"{len(args.dtm)} DTM(s)" if args.dtm else f"{args.split} sites of the US mound benchmark"
    print(f"\n### Planted Maya-like structures: {where}, {args.seeds} planting(s) each, {area:.1f} km²\n")
    print(f"| Structure | Planted | Default output | Top {BUDGET} / km² |")
    print("|---|---|---|---|")
    for kind, (n, d, t) in tally.items():
        print(f"| {kind} | {n} | {d}/{n} = {d / max(n, 1):.0%} | {t}/{n} = {t / max(n, 1):.0%} |")
    print(f"\nDefault output on the unmodified DTMs: {cost / max(area, 1e-9):.0f} candidates per km².")


if __name__ == "__main__":
    main()
