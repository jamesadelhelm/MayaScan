#!/usr/bin/env python3
"""
Fit the mound-likeness model (mayascan/likeness.py, written to mayascan/likeness_model.json) on the
benchmarks' tuning sites.

For every tuning site of the US, Dutch, Scottish, Welsh and Norwegian benchmarks, the detector is
run as the benchmarks run it (every candidate at least 0.05 m high), and each candidate's features
(likeness.feature_row: the detector's measurements and the terrain within 30 m) are recorded with a
label: 1 if it lies within a mapped or registered mound's scoring radius, else 0. Labels are noisy:
unmapped and unregistered mounds count as 0.

The registers hold few small mounds, and most small round bumps on their ground are vegetation, rocks
or noise, so trees fitted on them alone learn that small means unlikely: small mounds keep less of
their relief when smoothed. Mounds of the planted benchmark (benchmarks/slope_mounds.py: round,
0.4-1.2 m high and 8-16 m across, or linear) are therefore planted into the tuning DTMs of the Dutch,
Scottish, Welsh and Norwegian benchmarks, and the candidate found on each is added as a positive,
together weighing PLANTED_WEIGHT of one benchmark. None are planted on US sites, where the planted
benchmark measures the result. The same is done with the house mounds and platforms of
benchmarks/maya_planted.py (rectangular and flat-topped, shapes the registers hardly hold), weighing
MAYA_WEIGHT of one benchmark.

Gradient-boosted trees on those features, each benchmark weighted equally, give the model. To check
that it carries over to ground it has not seen, it is also fitted five times leaving one benchmark
out, and that benchmark's candidates are re-ranked by height × P(mound) and scored at 10, 25 and 50
candidates per km², against the ranking without it. Test sites are never read.

Run (benchmark data cached as by the benchmarks themselves; features cached in
~/.cache/mayascan/likeness/<benchmark>.json, delete them after a detector change):
    python benchmarks/fit_likeness.py
or record each benchmark's features in parallel first with --only us, --only nl, ...
With --extra NAME=PATH (repeatable), candidates recorded elsewhere, such as mapped Maya structures from
benchmarks/maya_labels.py --record, are fitted on as a further benchmark and left out in turn like the others.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import maya_planted as mp  # noqa: E402
import nl_barrows as nl  # noqa: E402
import no_gravhauger as ng  # noqa: E402
import scot_cairns as sc  # noqa: E402
import slope_mounds as sm  # noqa: E402
import us_mounds as um  # noqa: E402
import wales_barrows as wb  # noqa: E402

from mayascan import likeness as L  # noqa: E402
from mayascan import mounds as M  # noqa: E402
from mayascan import pipeline  # noqa: E402
from mayascan.params import Params  # noqa: E402
from mayascan.threedep import default_cache_dir  # noqa: E402

BENCHMARKS = ("us", "nl", "scot", "wales", "no")
BUDGETS = (10, 25, 50)
CACHE_VERSION = 4  # bump when the recorded features change
PLANTED_WEIGHT = 0.1  # all planted positives together weigh this much of one benchmark (chosen on the tuning sites)
MAYA_WEIGHT = 0.02  # ...and all planted house mounds and platforms this much (chosen on the tuning sites)
PLANTED_ON = ("nl", "scot", "wales", "no")  # never on US sites, where benchmarks/slope_mounds.py measures them
TREES = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, min_samples_leaf=200,
             early_stopping=False, random_state=0)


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


def _describe_only(mounds, dtm, res_m, heights) -> None:
    """Stands in for likeness.score_candidates while recording: the features need no model."""
    for m in mounds:
        m.context = L.context_features(dtm, m.peak_row, m.peak_col, res_m)


def _detect(dtm: np.ndarray, res: float, params: Params) -> list:
    scorer, M.score_candidates = M.score_candidates, _describe_only
    try:
        return M.detect_mounds(dtm, res, pipeline.mound_settings(params))
    finally:
        M.score_candidates = scorer


def planted_terms(dtm: np.ndarray, res: float, truth: list[dict], params: Params, seed: str) -> list[dict]:
    """Plant the planted benchmark's mounds into a 1 m DTM; the features of the best candidate on each."""
    if abs(res - 1.0) > 1e-6:
        return []
    planted_dtm, planted = sm.plant(dtm, truth, np.random.default_rng(zlib.crc32(seed.encode())))
    found = _detect(planted_dtm, res, params)
    if not found:
        return []
    rows, cols = np.array([m.row for m in found]), np.array([m.col for m in found])
    out = []
    for p in planted:
        near = np.flatnonzero(sm.distance_to_crest(rows, cols, p) <= p["r_px"])
        if len(near):
            m = max((found[i] for i in near), key=lambda m: M.rank_height(m, likeness=False))
            out.append({"kind": p["kind"], "f": L.feature_row(m, res, M.rank_height(m, likeness=False), m.context)})
    return out


def planted_maya_terms(dtm: np.ndarray, res: float, truth: list[dict], params: Params, seed: str) -> list[dict]:
    """Plant benchmarks/maya_planted.py's house mounds and platforms into a 1 m DTM; the features of the best
    candidate on each."""
    if abs(res - 1.0) > 1e-6:
        return []
    planted_dtm, planted = mp.plant(dtm, truth, np.random.default_rng(zlib.crc32(seed.encode())))
    found = _detect(planted_dtm, res, params)
    if not found:
        return []
    rows, cols = np.array([m.peak_row for m in found]), np.array([m.peak_col for m in found])
    out = []
    for p in planted:
        near = np.flatnonzero(mp.on_structure(rows, cols, p))
        if len(near):
            m = max((found[i] for i in near), key=lambda m: M.rank_height(m, likeness=False))
            out.append({"kind": p["kind"], "f": L.feature_row(m, res, M.rank_height(m, likeness=False), m.context)})
    return out


def site_terms(dtm: Path, truth_fn, plant_seed: str | None = None) -> dict | None:
    """Every candidate's features, ranking height without likeness, position and label at one site,
    and with ``plant_seed``, the features of mounds planted into it (planted_terms)."""
    params = Params(terrain_views=False, html_report=False, mound_min_prominence_m=0.05)
    with tempfile.TemporaryDirectory() as tmp:
        terrain = pipeline._build_terrain(dtm, Path(tmp), params)
        truth = truth_fn(terrain)
        if not truth:
            return None
        res = float(terrain.res_m)
        found = _detect(terrain.dtm, res, params)
        planted = planted_terms(terrain.dtm, res, truth, params, plant_seed) if plant_seed else []
        maya = planted_maya_terms(terrain.dtm, res, truth, params, "maya-" + plant_seed) if plant_seed else []
        valid = np.isfinite(terrain.dtm)
    cands = []
    for m in found:
        label = any(math.hypot(m.peak_row - t["row"], m.peak_col - t["col"]) <= t["r_px"] for t in truth)
        h = M.rank_height(m, likeness=False)
        cands.append({"r": m.peak_row, "c": m.peak_col, "score": h, "label": int(label),
                      "f": L.feature_row(m, res, h, m.context)})
    return {"km2": float(valid.sum() * res * res / 1e6), "truth": truth, "cands": cands, "planted": planted,
            "planted_maya": maya}


def benchmark_terms(bench: str, cache: Path, out: Path) -> list[dict]:
    if out.exists():
        stored = json.loads(out.read_text(encoding="utf-8"))
        if isinstance(stored, dict) and stored.get("version") == CACHE_VERSION:
            return stored["sites"]
    sites = []
    for sid, dtm_fn, truth_fn in tuning_sites(bench, cache):
        try:
            r = site_terms(dtm_fn(), truth_fn, f"aug:{bench}:{sid}" if bench in PLANTED_ON else None)
        except Exception as exc:  # one bad download should not stop the run
            print(f"{sid}: skipped ({exc})", file=sys.stderr, flush=True)
            continue
        if r:
            sites.append({"site": sid, **r})
            print(f"{bench} {sid}: {len(r['cands'])} candidates", file=sys.stderr, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"version": CACHE_VERSION, "sites": sites}), encoding="utf-8")
    return sites


def feature_names(data: dict[str, list[dict]]) -> list[str]:
    for sites in data.values():
        for s in sites:
            for c in s["cands"]:
                return sorted(c["f"])
    raise SystemExit("No candidates recorded")


def matrix(sites: list[dict], names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    rows = [[c["f"].get(k, math.nan) for k in names] for s in sites for c in s["cands"]]
    return (np.asarray(rows, float).reshape(-1, len(names)),
            np.asarray([c["label"] for s in sites for c in s["cands"]], float))


def fit(data: dict[str, list[dict]], benches: list[str], names: list[str]):
    from sklearn.ensemble import HistGradientBoostingClassifier

    xs, ys, ws = [], [], []
    for b in benches:
        x, y = matrix(data[b], names)
        xs.append(x), ys.append(y), ws.append(np.full(len(y), 1.0 / max(1, len(y))))
    for key, weight in (("planted", PLANTED_WEIGHT), ("planted_maya", MAYA_WEIGHT)):
        planted = [p["f"] for b in benches for s in data[b] for p in s.get(key, [])]
        if planted and weight > 0:
            xs.append(np.array([[f.get(k, math.nan) for k in names] for f in planted], float))
            ys.append(np.ones(len(planted))), ws.append(np.full(len(planted), weight / len(planted)))
    w = np.concatenate(ws)
    return HistGradientBoostingClassifier(**TREES).fit(
        np.vstack(xs), np.concatenate(ys), sample_weight=w * len(w) / w.sum())


def export(model, names: list[str]) -> dict:
    """The fitted trees as plain arrays, for likeness.TreeModel."""
    trees = []
    for (pred,) in model._predictors:
        n = pred.nodes
        trees.append({"feature": n["feature_idx"].tolist(), "threshold": n["num_threshold"].tolist(),
                      "missing_left": n["missing_go_to_left"].tolist(), "left": n["left"].tolist(),
                      "right": n["right"].tolist(), "leaf": n["is_leaf"].tolist(), "value": n["value"].tolist()})
    return {"features": names, "baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def recall(sites: list[dict], names: list[str] | None = None, model=None) -> list[int]:
    """Mounds found among the top candidates per km², ranked by score (× P(mound) with a model)."""
    hits = [0] * len(BUDGETS)
    for s in sites:
        if not s["cands"]:
            continue
        score = np.array([c["score"] for c in s["cands"]])
        if model is not None:
            score = score * model.predict_proba(matrix([s], names)[0])[:, 1]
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
    ap.add_argument("--only", choices=BENCHMARKS, help="Only record this benchmark's features (to run them in parallel)")
    ap.add_argument("--no-write", action="store_true", help=f"Do not write {L.MODEL_PATH.name}")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=PATH",
                    help="Also fit on candidates recorded elsewhere, as a further benchmark (such as "
                         "benchmarks/maya_labels.py --record); repeatable")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.WARNING)

    if args.only:
        benchmark_terms(args.only, args.cache_dir, args.cache_dir / "likeness" / f"{args.only}.json")
        return
    data = {b: benchmark_terms(b, args.cache_dir, args.cache_dir / "likeness" / f"{b}.json") for b in BENCHMARKS}
    benches = list(BENCHMARKS)
    for spec in args.extra:
        name, _, path = spec.partition("=")
        stored = json.loads(Path(path).read_text(encoding="utf-8"))
        if stored.get("version") != CACHE_VERSION:
            raise SystemExit(f"{path} was recorded with other features (version {stored.get('version')}, "
                             f"now {CACHE_VERSION}): record it again")
        data[name] = stored["sites"]
        benches.append(name)
    names = feature_names(data)
    print("Leaving one benchmark out (tuning sites; top 10 / 25 / 50 candidates per km²):\n")
    print("| Benchmark | Mounds | Without likeness | Height × P(mound), fitted on the others |")
    print("|---|---|---|---|")
    for b in benches:
        n = sum(len(s["truth"]) for s in data[b])
        before = recall(data[b])
        after = recall(data[b], names, fit(data, [o for o in benches if o != b], names))
        print(f"| {b} | {n} | {' / '.join(map(str, before))} | {' / '.join(map(str, after))} |", flush=True)
    model = fit(data, benches, names)
    spec = export(model, names)
    x = np.vstack([matrix(data[b], names)[0][:2000] for b in benches])
    ours = L.TreeModel(spec).probability(x)
    assert np.allclose(ours, model.predict_proba(x)[:, 1], atol=1e-9), "tree export does not match scikit-learn"
    print(f"\nFitted on all {len(benches)}: {len(spec['trees'])} trees over {len(names)} features.")
    if not args.no_write:
        L.MODEL_PATH.write_text(json.dumps(spec, separators=(",", ":")), encoding="utf-8")
        print(f"Wrote {L.MODEL_PATH}")


if __name__ == "__main__":
    main()
