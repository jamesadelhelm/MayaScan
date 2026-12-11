#!/usr/bin/env python3
"""
Fit the mound-likeness model (mayascan/mounds.py, LIKENESS_COEF) on the benchmarks' tuning sites.

For every tuning site of the US, Dutch, Scottish, Welsh and Norwegian benchmarks, the detector is
run as the benchmarks run it (every candidate at least 0.05 m high), and each candidate's terms
(mounds.likeness_terms) are recorded with a label: 1 if it lies within a mapped or registered
mound's scoring radius, else 0. Labels are noisy: unmapped and unregistered mounds count as 0.

A logistic regression on those terms, each benchmark weighted equally, gives the coefficients.
To check that the model carries over to ground it has not seen, it is also fitted five times
leaving one benchmark out, and that benchmark's candidates are re-ranked by
height × P(mound) and scored at 10, 25 and 50 candidates per km², against the ranking without it.
Test sites are never read.

Run (benchmark data cached as by the benchmarks themselves; terms cached in
~/.cache/mayascan/likeness/<benchmark>.json, delete them after a detector change):
    python benchmarks/fit_likeness.py
or record each benchmark's terms in parallel first with --only us, --only nl, ...
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl_barrows as nl  # noqa: E402
import no_gravhauger as ng  # noqa: E402
import scot_cairns as sc  # noqa: E402
import us_mounds as um  # noqa: E402
import wales_barrows as wb  # noqa: E402

from mayascan import mounds as M  # noqa: E402
from mayascan import pipeline  # noqa: E402
from mayascan.params import Params  # noqa: E402
from mayascan.threedep import default_cache_dir  # noqa: E402

BENCHMARKS = ("us", "nl", "scot", "wales", "no")
BUDGETS = (10, 25, 50)
TERMS = tuple(M.LIKENESS_COEF)


def tuning_sites(bench: str, cache: Path):
    """(site id, DTM path, function from terrain to truth in pixels) for each tuning site."""
    if bench == "us":
        truth = json.loads(um.TRUTH.read_text(encoding="utf-8"))
        for s in truth["sites"]:
            if s["split"] == "tune":
                feats = [f for f in truth["features"] if f["properties"]["site"] == s["id"]]
                yield s["id"], lambda s=s: um.site_dtm(s, cache), lambda t, f=feats: um.truth_in_pixels(f, t)
    elif bench == "nl":
        for s in nl.group_sites(nl.register_barrows(cache / "nl")):
            if s["split"] == "tune":
                yield s["id"], lambda s=s: nl.site_dtm(s, cache / "nl"), lambda t, s=s: nl.truth_in_pixels(s["barrows"], t)
    elif bench == "scot":
        tiles = sc.dtm_tiles(cache / "scot")
        mounds = [m for m in sc.single_mounds(cache / "scot")
                  if any(t["box"][0] <= m["x"] < t["box"][2] and t["box"][1] <= m["y"] < t["box"][3] for t in tiles)]
        for s in nl.group_sites(mounds, prefix="sm-"):
            if s["split"] == "tune":
                yield (s["id"], lambda s=s: sc.site_dtm(s, cache / "scot", tiles),
                       lambda t, s=s: nl.truth_in_pixels(s["barrows"], t))
    elif bench == "wales":
        for s in wb.group_sites(wb.single_mounds(cache / "wales")):
            if s["split"] == "tune":
                yield s["id"], lambda s=s: wb.site_dtm(s, cache), lambda t, s=s: nl.truth_in_pixels(s["barrows"], t)
    elif bench == "no":
        for s in ng.sample_sites(ng.register_mounds(cache / "norway")):
            if s["split"] == "tune":
                yield s["id"], lambda s=s: ng.site_dtm(s, cache), lambda t, s=s: nl.truth_in_pixels(s["barrows"], t)


def site_terms(dtm: Path, truth_fn) -> dict | None:
    """Every candidate's terms, ranking score without likeness, position and label at one site."""
    params = Params(terrain_views=False, html_report=False, mound_min_prominence_m=0.05)
    with tempfile.TemporaryDirectory() as tmp:
        terrain = pipeline._build_terrain(dtm, Path(tmp), params)
        truth = truth_fn(terrain)
        if not truth:
            return None
        res = float(terrain.res_m)
        found = M.detect_mounds(terrain.dtm, res, pipeline.mound_settings(params))
        valid = np.isfinite(terrain.dtm)
    cands = []
    for m in found:
        label = any(math.hypot(m.peak_row - t["row"], m.peak_col - t["col"]) <= t["r_px"] for t in truth)
        cands.append({"r": m.peak_row, "c": m.peak_col, "score": M.rank_height(m, likeness=False),
                      "terms": M.likeness_terms(m, res), "label": int(label)})
    return {"km2": float(valid.sum() * res * res / 1e6), "truth": truth, "cands": cands}


def benchmark_terms(bench: str, cache: Path, out: Path) -> list[dict]:
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    sites = []
    for sid, dtm_fn, truth_fn in tuning_sites(bench, cache):
        try:
            r = site_terms(dtm_fn(), truth_fn)
        except Exception as exc:  # one bad download should not stop the run
            print(f"{sid}: skipped ({exc})", file=sys.stderr, flush=True)
            continue
        if r:
            sites.append({"site": sid, **r})
            print(f"{bench} {sid}: {len(r['cands'])} candidates", file=sys.stderr, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sites), encoding="utf-8")
    return sites


def matrix(sites: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    rows = [[c["terms"][k] for k in TERMS] for s in sites for c in s["cands"]]
    return np.asarray(rows, float).reshape(-1, len(TERMS)), np.asarray([c["label"] for s in sites for c in s["cands"]], float)


def fit(data: dict[str, list[dict]], benches: list[str]):
    from sklearn.linear_model import LogisticRegression

    xs, ys, ws = [], [], []
    for b in benches:
        x, y = matrix(data[b])
        xs.append(x), ys.append(y), ws.append(np.full(len(y), 1.0 / max(1, len(y))))
    w = np.concatenate(ws)
    return LogisticRegression(C=1.0, max_iter=5000).fit(np.vstack(xs), np.concatenate(ys), sample_weight=w * len(w) / w.sum())


def recall(sites: list[dict], model=None) -> list[int]:
    """Mounds found among the top candidates per km², ranked by score (× P(mound) with a model)."""
    hits = [0] * len(BUDGETS)
    for s in sites:
        if not s["cands"]:
            continue
        score = np.array([c["score"] for c in s["cands"]])
        if model is not None:
            score = score * model.predict_proba(matrix([s])[0])[:, 1]
        order = np.argsort(-score, kind="stable")
        rr = np.array([s["cands"][i]["r"] for i in order], float)
        cc = np.array([s["cands"][i]["c"] for i in order], float)
        for t in s["truth"]:
            hit = np.hypot(rr - t["row"], cc - t["col"]) <= t["r_px"]
            if hit.any():
                first = int(np.argmax(hit))
                for i, b in enumerate(BUDGETS):
                    hits[i] += first < max(1, round(b * s["km2"]))
    return hits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    ap.add_argument("--only", choices=BENCHMARKS, help="Only record this benchmark's terms (to run them in parallel)")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.WARNING)

    if args.only:
        benchmark_terms(args.only, args.cache_dir, args.cache_dir / "likeness" / f"{args.only}.json")
        return
    data = {b: benchmark_terms(b, args.cache_dir, args.cache_dir / "likeness" / f"{b}.json") for b in BENCHMARKS}
    print("Leaving one benchmark out (tuning sites; top 10 / 25 / 50 candidates per km²):\n")
    print("| Benchmark | Mounds | Without likeness | Height × P(mound), fitted on the other four |")
    print("|---|---|---|---|")
    for b in BENCHMARKS:
        n = sum(len(s["truth"]) for s in data[b])
        before = recall(data[b])
        after = recall(data[b], fit(data, [o for o in BENCHMARKS if o != b]))
        print(f"| {b} | {n} | {' / '.join(map(str, before))} | {' / '.join(map(str, after))} |")
    model = fit(data, list(BENCHMARKS))
    print(f"\nFitted on all five:\nLIKENESS_INTERCEPT = {model.intercept_[0]:.4f}\nLIKENESS_COEF = {{")
    for k, v in zip(TERMS, model.coef_[0]):
        print(f'    "{k}": {v:.4f},')
    print("}")


if __name__ == "__main__":
    main()
