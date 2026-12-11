#!/usr/bin/env python3
"""
Planted-mound benchmark: how recall depends on the slope a mound sits on.

Mapped mounds are mostly on level ground, so the US mound benchmark says
little about mounds on hillslopes and ridge crests. This benchmark plants
synthetic mounds into the real 1 m DTMs of the US mound sites and checks
which ones the detector reports, with and without the dome fit.

- Mounds are smooth domes (cos² profile), 0.4-1.2 m high and 8-16 m across,
  or linear mounds 0.4-1.0 m high and 28-66 m long.
- Up to four of each kind are planted per slope class (0-3%, 3-7%, 7-12%,
  12-20% and 20-35%, measured on the DTM smoothed over 10 m), at least 60 m
  apart, 45 m from the box edge and 50 m from mapped mounds.
- A planted mound is found if a reported candidate lies within its radius
  plus 5 m of its crest: its centre, or anywhere along the top of a linear
  mound (until December 2026, only near the centre of a linear mound). Recall is given at the default output, and at the top 25
  candidates per km², where planted mounds must outrank the real terrain.
- The cost is the number of candidates per km² on the unmodified DTMs.

The planted mounds are idealized and the same shape as the dome template,
so these recalls are upper bounds for real mounds of the same size.

Run (uses the DTMs cached by benchmarks/us_mounds.py, downloading if needed):
    python benchmarks/slope_mounds.py --split tune
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import tempfile
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import us_mounds  # noqa: E402

from mayascan import pipeline  # noqa: E402
from mayascan.mounds import MoundSettings, detect_mounds, fill_nodata, rank_height  # noqa: E402
from mayascan.params import Params  # noqa: E402
from mayascan.threedep import default_cache_dir  # noqa: E402

SLOPE_CLASSES = ((0, 3), (3, 7), (7, 12), (12, 20), (20, 35))
KINDS = ("round", "linear")
PER_CLASS = 4
SPACING_M = 60.0
EDGE_M = 45.0
AWAY_FROM_TRUTH_M = 50.0
MATCH_PAD_M = 5.0
BUDGET = 25


def slope_percent(z: np.ndarray, res_m: float) -> np.ndarray:
    gy, gx = np.gradient(ndi.gaussian_filter(z, 10.0 / res_m), res_m)
    return np.hypot(gy, gx) * 100.0


def plant(dtm: np.ndarray, truth: list[dict], rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    """Add mounds to a 1 m DTM; return the new DTM and the planted mounds."""
    valid = np.isfinite(dtm)
    z = fill_nodata(dtm.astype(np.float32))
    slope = slope_percent(z, 1.0)
    h, w = z.shape
    yy, xx = np.mgrid[:h, :w]
    edge = int(EDGE_M)
    ok = ndi.binary_erosion(valid, iterations=edge, border_value=0)
    for t in truth:
        ok &= (yy - t["row"]) ** 2 + (xx - t["col"]) ** 2 > AWAY_FROM_TRUTH_M**2
    out = dtm.astype(np.float32).copy()
    planted: list[dict] = []
    for ci, (lo, hi) in enumerate(SLOPE_CLASSES):
        cells = np.argwhere(ok & (slope >= lo) & (slope < hi))
        rng.shuffle(cells)
        n = 0
        for r, c in cells:
            if n >= PER_CLASS * len(KINDS):
                break
            if any((r - p["row"]) ** 2 + (c - p["col"]) ** 2 < SPACING_M**2 for p in planted):
                continue
            kind = KINDS[n % len(KINDS)]
            radius = rng.uniform(4.0, 8.0)
            half, angle = 0.0, 0.0
            if kind == "round":
                height = rng.uniform(0.4, 1.2)
                d = np.hypot(yy - r, xx - c)
            else:
                height = rng.uniform(0.4, 1.0)
                half, angle = rng.uniform(10.0, 25.0), rng.uniform(0.0, math.pi)
                u = (xx - c) * math.cos(angle) + (yy - r) * math.sin(angle)
                v = -(xx - c) * math.sin(angle) + (yy - r) * math.cos(angle)
                d = np.hypot(np.clip(np.abs(u) - half, 0, None), v)
            out += np.where(d < radius, height * np.cos(np.pi * d / (2 * radius)) ** 2, 0.0).astype(np.float32)
            planted.append({"row": float(r), "col": float(c), "r_px": radius + MATCH_PAD_M, "cls": ci, "kind": kind,
                            "half": half, "angle": angle})
            n += 1
    out[~valid] = np.nan
    return out, planted


def candidates(dtm: np.ndarray, settings: MoundSettings) -> list[tuple[float, float, float, float, float, float]]:
    """(row, col, height, then three rankings: by height, by height × regularity, and the default).

    The default output cuts on height and ranks as the pipeline does (ridges and linear candidates
    lower); --rank-by-height and --rank-by-shape rank by the others."""
    deep = replace(settings, min_prominence_m=0.05)  # rank deep; cut for the default output
    return [(m.row, m.col, m.score_m, rank_height(m, False, False, False), rank_height(m) * m.regularity(1.0), rank_height(m))
            for m in detect_mounds(dtm, 1.0, deep)]


def distance_to_crest(rows: np.ndarray, cols: np.ndarray, p: dict) -> np.ndarray:
    """Distance from points to a planted mound's crest: its centre, or for a linear mound the line along its top."""
    dy, dx = rows - p["row"], cols - p["col"]
    half, angle = p.get("half", 0.0), p.get("angle", 0.0)
    u = dx * math.cos(angle) + dy * math.sin(angle)
    v = -dx * math.sin(angle) + dy * math.cos(angle)
    return np.hypot(np.clip(np.abs(u) - half, 0, None), v)


def found(cands: list[tuple], planted: list[dict]) -> list[bool]:
    """A planted mound is found by a candidate within its radius plus MATCH_PAD_M of its crest: anywhere
    along the top of a linear mound, whose highest point can fall anywhere on its flat crest."""
    pts = np.array([(c[0], c[1]) for c in cands]).reshape(-1, 2)
    return [bool(len(pts)) and bool(distance_to_crest(pts[:, 0], pts[:, 1], p).min() <= p["r_px"]) for p in planted]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("tune", "test", "all"), default="tune")
    ap.add_argument("--seeds", type=int, default=2, help="Plantings per site")
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    ap.add_argument("--rank-by-shape", action="store_true", help="Rank the top candidates by height × regularity")
    ap.add_argument("--rank-by-height", action="store_true", help="Rank the top candidates by height alone")
    ap.add_argument("--min-retention", type=float, default=0.0, help="As --mound-min-retention (default 0, off)")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.ERROR)

    truth_doc = json.loads(us_mounds.TRUTH.read_text(encoding="utf-8"))
    sites = [s for s in truth_doc["sites"] if args.split in ("all", s["split"])]
    params = Params(terrain_views=False, html_report=False)
    variants = {
        "summits only": MoundSettings(min_dome_fit=0.0, min_linear_fit=0.0, min_retention=args.min_retention),
        "summits + dome fit": MoundSettings(min_dome_fit=params.mound_dome_fit, min_linear_fit=0.0,
                                            min_retention=args.min_retention),
        "summits + dome + linear fit": MoundSettings(min_dome_fit=params.mound_dome_fit,
                                                     min_linear_fit=params.mound_linear_fit,
                                                     min_retention=args.min_retention),
    }
    cut = params.mound_min_prominence_m
    tally = {v: {} for v in variants}
    cost = {v: 0 for v in variants}
    area = 0.0
    for site in sites:
        feats = [f for f in truth_doc["features"] if f["properties"]["site"] == site["id"]]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                terrain = pipeline._build_terrain(us_mounds.site_dtm(site, args.cache_dir), Path(tmp), params)
        except Exception as exc:  # one bad download should not stop the run
            print(f"{site['id']}: skipped ({exc})", file=sys.stderr)
            continue
        if abs(terrain.res_m - 1.0) > 1e-6:
            print(f"{site['id']}: skipped (resolution {terrain.res_m} m)", file=sys.stderr)
            continue
        dtm = terrain.dtm
        truth = us_mounds.truth_in_pixels(feats, terrain)
        km2 = np.isfinite(dtm).sum() / 1e6
        area += km2
        for name, settings in variants.items():
            cost[name] += sum(c[2] >= cut for c in candidates(dtm, settings))
        for seed in range(args.seeds):
            rng = np.random.default_rng(zlib.crc32(f"{site['id']}:{seed}".encode()))
            planted_dtm, planted = plant(dtm, truth, rng)
            for name, settings in variants.items():
                cands = candidates(planted_dtm, settings)
                default = [c for c in cands if c[2] >= cut]
                rank_col = 4 if args.rank_by_shape else 3 if args.rank_by_height else 5  # 5: the default ranking
                top = sorted(cands, key=lambda c: -c[rank_col])[: max(1, round(BUDGET * km2))]
                for p, hit_d, hit_t in zip(planted, found(default, planted), found(top, planted)):
                    key = (p["kind"], p["cls"])
                    n, d, t = tally[name].get(key, (0, 0, 0))
                    tally[name][key] = (n + 1, d + hit_d, t + hit_t)
        print(f"{site['id']:<28} done", file=sys.stderr, flush=True)

    print(f"\n### Planted mounds: {len(sites)} {args.split} sites, {args.seeds} plantings each, {area:.1f} km²\n")
    head = " | ".join(f"{lo}–{hi}%" for lo, hi in SLOPE_CLASSES)
    for label, idx in (("Default output", 1), (f"Top {BUDGET} per km²", 2)):
        print(f"**{label}**\n")
        print(f"| Detector | Mound | {head} | Candidates / km² |")
        print("|---|---|" + "---|" * len(SLOPE_CLASSES) + "---|")
        for name in variants:
            for kind in KINDS:
                cells = []
                for ci in range(len(SLOPE_CLASSES)):
                    n, *hits = tally[name].get((kind, ci), (0, 0, 0))
                    cells.append(f"{hits[idx - 1]}/{n}" if n else "–")
                print(f"| {name} | {kind} | " + " | ".join(cells) + f" | {cost[name] / area:.0f} |")
        print()


if __name__ == "__main__":
    main()
