"""A reviewer's verdict on each candidate, kept in the run's candidates.gpkg.

The candidates layer of every run's GeoPackage has a ``verdict`` column (mound,
not_mound, unsure, or empty while unreviewed), a ``verdict_note`` and the time of
the last change, so a run can be reviewed in the app or by editing the layer in
QGIS, and both see the same verdicts. Review in rank order: the summary counts how
many of the top candidates a reviewer called mounds, which is the precision of the
ranking on the reviewer's own ground, where no map of known sites exists.

Run ``python -m mayascan.review RUN`` for that summary.
"""
from __future__ import annotations

import argparse
import csv
import io
import sqlite3
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

VERDICTS = ("mound", "not_mound", "unsure")
VERDICT_LABELS = {"mound": "Mound", "not_mound": "Not a mound", "unsure": "Unsure"}
REVIEW_COLUMNS = (("verdict", "TEXT"), ("verdict_note", "TEXT"), ("reviewed_utc", "TEXT"))
LAYER = "candidates"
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
    args = ap.parse_args(argv)
    gpkg = args.run_dir if args.run_dir.suffix.lower() == ".gpkg" else gpkg_path(args.run_dir)
    if not gpkg.is_file():
        ap.error(f"no candidates.gpkg in {args.run_dir}")
    if args.run_dir.is_dir():
        import_legacy_labels(args.run_dir)
    order = ranked_ids(gpkg)
    verdicts = read_verdicts(gpkg)
    print(summary_table(summarize(order, verdicts), len(order)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
