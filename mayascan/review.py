"""A reviewer's verdict on each candidate, kept in the run's candidates.gpkg.

The candidates layer of every run's GeoPackage has a ``verdict`` column (mound,
not_mound, unsure, or empty while unreviewed), a ``verdict_note`` and the time of
the last change, so a run can be reviewed in the app or by editing the layer in
QGIS, and both see the same verdicts. Review in rank order: the summary counts how
many of the top candidates a reviewer called mounds, which is the precision of the
ranking on the reviewer's own ground, where no map of known sites exists.

Once a reviewer has called at least ADAPT_MIN candidates mounds and as many not mounds, the rest can
be ranked again from those verdicts (adapted_scores): a regularized logistic correction of the
likeness model, fitted on the reviewed candidates' features (likeness_features.json), so that
candidates like the ones the reviewer called mounds rise. On the benchmarks, with registered mounds
standing in for a reviewer of the top 10 candidates per km², it finds 29 more of 1,312 mounds among
the top 25 per km² (most in Wales; docs/VALIDATION.md). The precision summary always uses the
original ranking.

Run ``python -m mayascan.review RUN`` for that summary, with ``--adapt`` to also write
adapted_ranking.csv.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sqlite3
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

VERDICTS = ("mound", "not_mound", "unsure")
VERDICT_LABELS = {"mound": "Mound", "not_mound": "Not a mound", "unsure": "Unsure"}
REVIEW_COLUMNS = (("verdict", "TEXT"), ("verdict_note", "TEXT"), ("reviewed_utc", "TEXT"))
LAYER = "candidates"
FEATURES_FILE = "likeness_features.json"  # written by every run (exports.write_likeness_features)
ADAPT_MIN = 3  # mounds and not-mounds each needed before the ranking can be adapted
ADAPT_C = 0.1  # inverse regularization of the correction (chosen on the benchmarks' tuning sites)
LEGACY_LABELS = "candidate_labels.csv"  # the app's earlier likely/unlikely labels
_LEGACY = {"likely": "mound", "unlikely": "not_mound"}


@dataclass
class Verdict:
    verdict: str
    note: str = ""
    reviewed_utc: str = ""


def gpkg_path(run_dir: Path) -> Path:
    return Path(run_dir) / "candidates.gpkg"


def _connect(gpkg: Path) -> sqlite3.Connection:
    if not Path(gpkg).is_file():
        raise FileNotFoundError(f"No GeoPackage at {gpkg}")
    con = sqlite3.connect(str(gpkg), timeout=10)
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (LAYER,)).fetchone():
        con.close()
        raise ValueError(f"{gpkg} has no {LAYER} layer")
    return con


def ensure_review_columns(gpkg: Path) -> None:
    """Add the review columns to a GeoPackage written before they existed."""
    con = _connect(gpkg)
    try:
        have = {row[1] for row in con.execute(f'PRAGMA table_info("{LAYER}")')}
        for name, sql_type in REVIEW_COLUMNS:
            if name not in have:
                con.execute(f'ALTER TABLE "{LAYER}" ADD COLUMN "{name}" {sql_type}')
        con.commit()
    finally:
        con.close()


def read_verdicts(gpkg: Path) -> Dict[int, Verdict]:
    """Verdicts by cand_id; unreviewed candidates and values other than the three verdicts are left out."""
    ensure_review_columns(gpkg)
    con = _connect(gpkg)
    try:
        rows = con.execute(f'SELECT cand_id, verdict, verdict_note, reviewed_utc FROM "{LAYER}"').fetchall()
    finally:
        con.close()
    out: Dict[int, Verdict] = {}
    for cand_id, verdict, note, when in rows:
        v = (verdict or "").strip().lower().replace(" ", "_")
        if cand_id is not None and v in VERDICTS:
            out[int(cand_id)] = Verdict(v, note or "", when or "")
    return out


def set_verdict(gpkg: Path, cand_id: int, verdict: Optional[str], note: str = "") -> None:
    """Record a verdict (None clears it)."""
    if verdict is not None and verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)} or None, not {verdict!r}")
    ensure_review_columns(gpkg)
    when = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if verdict else None
    note = ((note or "").strip() or None) if verdict else None
    con = _connect(gpkg)
    try:
        cur = con.execute(f'UPDATE "{LAYER}" SET verdict = ?, verdict_note = ?, reviewed_utc = ? WHERE cand_id = ?',
                          (verdict, note, when, int(cand_id)))
        if cur.rowcount == 0:
            raise KeyError(f"No candidate {cand_id} in {gpkg}")
        con.commit()
    finally:
        con.close()


def import_legacy_labels(run_dir: Path) -> int:
    """Copy the app's earlier likely/unlikely labels into the GeoPackage where it has no verdict yet."""
    legacy = Path(run_dir) / LEGACY_LABELS
    gpkg = gpkg_path(run_dir)
    if not legacy.is_file() or not gpkg.is_file():
        return 0
    have = read_verdicts(gpkg)
    n = 0
    with legacy.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            verdict = _LEGACY.get((row.get("label") or "").strip().lower())
            try:
                cand_id = int(float(row.get("cand_id") or ""))
            except ValueError:
                continue
            if verdict and cand_id not in have:
                try:
                    set_verdict(gpkg, cand_id, verdict, row.get("note") or "")
                except KeyError:
                    continue
                n += 1
    return n


def ranked_ids(gpkg: Path) -> List[int]:
    """Candidate ids in rank order (highest score first)."""
    con = _connect(gpkg)
    try:
        rows = con.execute(f'SELECT cand_id, score FROM "{LAYER}"').fetchall()
    finally:
        con.close()
    rows = [(int(c), float(s) if s is not None else float("-inf")) for c, s in rows if c is not None]
    return [c for c, _ in sorted(rows, key=lambda r: (-r[1], r[0]))]


def can_adapt(verdicts: Dict[int, Verdict]) -> bool:
    """Enough verdicts of both kinds to re-rank from them."""
    calls = [v.verdict for v in verdicts.values()]
    return calls.count("mound") >= ADAPT_MIN and calls.count("not_mound") >= ADAPT_MIN


def model_inputs(likeness: Sequence[Optional[float]], features: Sequence[Sequence[Optional[float]]]) -> np.ndarray:
    """The correction's inputs: the likeness model's log-odds, then every feature it read (missing as 0)."""
    p = np.clip(np.array([0.5 if v is None else float(v) for v in likeness], dtype=float), 1e-4, 1 - 1e-4)
    x = np.array([[0.0 if v is None or not math.isfinite(float(v)) else float(v) for v in row] for row in features],
                 dtype=float).reshape(len(p), -1)
    return np.c_[np.log(p / (1 - p)), x]


def corrected_probability(x: np.ndarray, labelled: Sequence[int], labels: Sequence[int]) -> np.ndarray:
    """P(mound) for every row of ``x`` (model_inputs) from a logistic correction fitted on the rows
    ``labelled`` with ``labels`` (1 mound, 0 not), standardized on them, regularized by ADAPT_C."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rows = np.asarray(labelled, dtype=int)
    scaler = StandardScaler().fit(x[rows])
    model = LogisticRegression(C=ADAPT_C, max_iter=5000).fit(scaler.transform(x[rows]), np.asarray(labels))
    return model.predict_proba(scaler.transform(x))[:, 1]


def adapted_scores(run_dir: Path, verdicts: Dict[int, Verdict]) -> Optional[Dict[int, float]]:
    """Every candidate's score re-ranked from the reviewer's verdicts, or None when the run has no
    likeness features (runs from before them, LRM runs) or the verdicts are too few (can_adapt).

    The correction is a logistic regression on the reviewed candidates (mound 1, not a mound 0; unsure
    ones are left out) over the likeness model's log-odds and every feature it read, standardized, with
    strong regularization (ADAPT_C), so a few verdicts move the ranking only as far as they agree. The
    adapted score is the ranking height before the likeness factor × the corrected probability.
    """
    path = Path(run_dir) / FEATURES_FILE
    if not path.is_file() or not can_adapt(verdicts):
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in doc.get("candidates", []) if r.get("rank_height_m") is not None]
    ids = [int(r["cand_id"]) for r in rows]
    labelled = [(i, 1 if verdicts[c].verdict == "mound" else 0) for i, c in enumerate(ids)
                if c in verdicts and verdicts[c].verdict in ("mound", "not_mound")]
    labels = [lab for _, lab in labelled]
    if labels.count(1) < ADAPT_MIN or labels.count(0) < ADAPT_MIN:  # verdicts on candidates without features
        return None
    x = model_inputs([r.get("likeness") for r in rows], [r["x"] for r in rows])
    q = corrected_probability(x, [i for i, _ in labelled], labels)
    return {c: float(r["rank_height_m"]) * float(p) for c, r, p in zip(ids, rows, q)}


def adapted_order(order: Sequence[int], scores: Dict[int, float]) -> List[int]:
    """``order`` re-sorted by adapted score (candidates without one keep their place at the end)."""
    rank = {c: i for i, c in enumerate(order)}
    return sorted(order, key=lambda c: (-scores[c] if c in scores else math.inf, rank[c]))


def write_adapted_csv(run_dir: Path, order: Sequence[int], scores: Dict[int, float],
                      verdicts: Dict[int, Verdict]) -> Path:
    """adapted_ranking.csv: every candidate by adapted rank, with its original rank and verdict."""
    original = {c: i for i, c in enumerate(order, start=1)}
    path = Path(run_dir) / "adapted_ranking.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["adapted_rank", "cand_id", "original_rank", "adapted_score", "verdict"])
        for k, c in enumerate(adapted_order(order, scores), start=1):
            w.writerow([k, c, original[c], f"{scores[c]:.4f}" if c in scores else "",
                        verdicts[c].verdict if c in verdicts else ""])
    return path


def _point_lonlat(blob: Optional[bytes]) -> tuple:
    """(lon, lat) of a GeoPackage point geometry, or empty values."""
    if not blob or blob[:2] != b"GP":
        return ("", "")
    envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get((blob[3] >> 1) & 0b111, 0)
    wkb = blob[8 + envelope:]
    endian = "<" if wkb[0] == 1 else ">"
    lon, lat = struct.unpack(endian + "dd", wkb[5:21])
    return (round(lon, 8), round(lat, 8))


def next_unreviewed(order: Sequence[int], verdicts: Dict[int, Verdict], after: int) -> Optional[int]:
    """Position in ``order`` of the first unreviewed candidate after position ``after``, wrapping around."""
    n = len(order)
    for k in range(1, n + 1):
        i = (after + k) % n
        if order[i] not in verdicts:
            return i
    return None


def verdicts_csv(gpkg: Path) -> str:
    """Every candidate by rank with its verdict, as CSV text."""
    con = _connect(gpkg)
    try:
        ensure_review_columns(gpkg)
        rows = {int(c): (score, *_point_lonlat(geom)) for c, score, geom in
                con.execute(f'SELECT cand_id, score, geom FROM "{LAYER}"') if c is not None}
    finally:
        con.close()
    verdicts = read_verdicts(gpkg)
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["rank", "cand_id", "score", "lon", "lat", "verdict", "verdict_note", "reviewed_utc"])
    for rank, cid in enumerate(ranked_ids(gpkg), 1):
        v = verdicts.get(cid)
        w.writerow([rank, cid, *rows[cid], v.verdict if v else "", v.note if v else "", v.reviewed_utc if v else ""])
    return out.getvalue()


@dataclass
class Band:
    top: int  # the first `top` candidates by rank
    reviewed: int
    mounds: int
    not_mounds: int
    unsure: int

    @property
    def precision(self) -> Optional[float]:
        """Share called mounds among those decided (unsure left out); None if none is decided."""
        decided = self.mounds + self.not_mounds
        return self.mounds / decided if decided else None


def summarize(order: Sequence[int], verdicts: Dict[int, Verdict], tops: Iterable[int] = (10, 25, 50, 100)) -> List[Band]:
    """Counts of verdicts among the top candidates, for each cut-off and for the whole list."""
    bands = []
    for top in sorted({min(t, len(order)) for t in tops if t > 0} | {len(order)}):
        vs = [verdicts[c].verdict for c in order[:top] if c in verdicts]
        bands.append(Band(top, len(vs), vs.count("mound"), vs.count("not_mound"), vs.count("unsure")))
    return bands


def summary_table(bands: Sequence[Band], total: int) -> str:
    lines = ["| Candidates (by rank) | Reviewed | Mound | Not a mound | Unsure | Mounds among decided |",
             "|---|---|---|---|---|---|"]
    for b in bands:
        p = "—" if b.precision is None else f"{b.precision:.0%}"
        name = f"all {total}" if b.top == total else f"top {b.top}"
        lines.append(f"| {name} | {b.reviewed} | {b.mounds} | {b.not_mounds} | {b.unsure} | {p} |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mayascan.review",
                                 description="Summarize a reviewer's verdicts on a run's candidates, by rank.")
    ap.add_argument("run_dir", type=Path, help="A run folder (with candidates.gpkg) or the GeoPackage itself")
    ap.add_argument("--adapt", action="store_true",
                    help="Also re-rank the candidates from the verdicts and write adapted_ranking.csv in the run folder")
    args = ap.parse_args(argv)
    gpkg = args.run_dir if args.run_dir.suffix.lower() == ".gpkg" else gpkg_path(args.run_dir)
    if not gpkg.is_file():
        ap.error(f"no candidates.gpkg in {args.run_dir}")
    if args.run_dir.is_dir():
        import_legacy_labels(args.run_dir)
    order = ranked_ids(gpkg)
    verdicts = read_verdicts(gpkg)
    print(summary_table(summarize(order, verdicts), len(order)))
    if args.adapt:
        run_dir = gpkg.parent
        scores = adapted_scores(run_dir, verdicts)
        if scores is None:
            print(f"\nCannot re-rank yet: needs {FEATURES_FILE} in the run (written since MayaScan 0.5) and at least "
                  f"{ADAPT_MIN} candidates called mounds and {ADAPT_MIN} called not mounds.")
            return 1
        print(f"\nRe-ranked from the verdicts: {write_adapted_csv(run_dir, order, scores, verdicts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
