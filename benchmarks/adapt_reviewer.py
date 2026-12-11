#!/usr/bin/env python3
"""
Re-ranking from a reviewer's verdicts (mayascan.review.adapted_scores), simulated on the tuning sites.

Each benchmark stands in for a new survey region. Its candidates are ranked by height × the likeness
model fitted on the other four benchmarks (as benchmarks/fit_likeness.py checks it), so the model has
never seen the region. A simulated reviewer then judges the top FIRST candidates per km² at every site,
calling a candidate a mound when it lies on a mapped or registered mound (so, unlike a real reviewer,
it calls unregistered mounds "not a mound"). The correction MayaScan fits on a reviewer's verdicts
(review.corrected_probability) is fitted on those calls, the reviewed candidates stay first, and the
rest are re-ranked. Printed: mounds found among the top 25 and 50 candidates per km², before and after.

Run after benchmarks/fit_likeness.py has recorded the features (cached in ~/.cache/mayascan/likeness):
    python benchmarks/adapt_reviewer.py --first 10
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fit_likeness as fl  # noqa: E402

from mayascan import review  # noqa: E402
from mayascan.threedep import default_cache_dir  # noqa: E402


def found(sites: list[dict], scores: list[np.ndarray], budget: float) -> int:
    n = 0
    for s, sc in zip(sites, scores):
        top = np.argsort(-sc, kind="stable")[:max(1, round(budget * s["km2"]))]
        rr = np.array([s["cands"][i]["r"] for i in top], float)
        cc = np.array([s["cands"][i]["c"] for i in top], float)
        n += sum(bool((np.hypot(rr - t["row"], cc - t["col"]) <= t["r_px"]).any()) for t in s["truth"])
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    ap.add_argument("--first", type=float, default=10.0, help="Candidates per km² the reviewer judges (default 10)")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.WARNING)
    data = {b: fl.benchmark_terms(b, args.cache_dir, args.cache_dir / "likeness" / f"{b}.json") for b in fl.BENCHMARKS}
    names = fl.feature_names(data)
    print(f"Reviewer judges the top {args.first:g} candidates per km²; mounds found among the top 25 / 50 per km²:\n")
    print("| Benchmark | Mounds | Judged (on a mound) | Likeness model | Re-ranked from the verdicts |")
    print("|---|---|---|---|---|")
    totals = np.zeros(4, int)
    for b in fl.BENCHMARKS:
        sites = [s for s in data[b] if s["cands"]]
        model = fl.fit(data, [o for o in fl.BENCHMARKS if o != b], names)
        xs = [fl.matrix([s], names)[0] for s in sites]
        ps = [model.predict_proba(x)[:, 1] for x in xs]
        base = [np.array([c["score"] for c in s["cands"]]) * p for s, p in zip(sites, ps)]
        judged = [np.argsort(-sc, kind="stable")[:max(1, round(args.first * s["km2"]))] for s, sc in zip(sites, base)]
        x = np.vstack([review.model_inputs(p, x) for p, x in zip(ps, xs)])
        offsets = np.cumsum([0] + [len(s["cands"]) for s in sites])
        rows = np.concatenate([o + j for o, j in zip(offsets, judged)])
        labels = np.concatenate([[s["cands"][i]["label"] for i in j] for s, j in zip(sites, judged)]).astype(int)
        q = review.corrected_probability(x, rows, labels)
        adapted = []
        for k, (s, sc, j) in enumerate(zip(sites, base, judged)):
            a = np.array([c["score"] for c in s["cands"]]) * q[offsets[k]:offsets[k + 1]]
            a[j] = 1e9 + sc[j]  # judged candidates stay first, in their order
            adapted.append(a)
        before = [found(sites, base, 25), found(sites, base, 50)]
        after = [found(sites, adapted, 25), found(sites, adapted, 50)]
        totals += before + after
        print(f"| {b} | {sum(len(s['truth']) for s in sites)} | {len(labels)} ({labels.sum()}) | "
              f"{before[0]} / {before[1]} | {after[0]} / {after[1]} |", flush=True)
    print(f"| all | | | {totals[0]} / {totals[1]} | {totals[2]} / {totals[3]} |")


if __name__ == "__main__":
    main()
