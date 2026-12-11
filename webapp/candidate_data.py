"""Loading candidates and analyst labels."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from mayascan.review import gpkg_path, import_legacy_labels, read_verdicts, set_verdict


@st.cache_data(show_spinner=False)
def _load_candidates_cached(csv_path_str: str, csv_mtime_ns: int) -> pd.DataFrame | None:
    # csv_mtime_ns is included for cache invalidation when candidates.csv changes
    _ = csv_mtime_ns
    p = Path(csv_path_str)
    try:
        df = pd.read_csv(p)
        if "lat" not in df.columns or "lon" not in df.columns:
            return None
        df = df.dropna(subset=["lat", "lon"]).copy()
        if "cluster_id" in df.columns:
            df["cluster_id"] = df["cluster_id"].fillna(-1).astype(int)
        else:
            df["cluster_id"] = -1
        return df
    except Exception:
        return None


def load_candidates(run_dir: Path) -> pd.DataFrame | None:
    p = run_dir / "candidates.csv"
    if not p.exists():
        return None
    try:
        return _load_candidates_cached(str(p), p.stat().st_mtime_ns)
    except Exception:
        return None


def labels_path_for_run(run_dir: Path) -> Path:
    return run_dir / "candidate_labels.csv"


_TO_VERDICT = {"likely": "mound", "unlikely": "not_mound", "unknown": "unsure"}
_FROM_VERDICT = {v: k for k, v in _TO_VERDICT.items()}


def _labels_from_gpkg(run_dir: Path) -> pd.DataFrame:
    import_legacy_labels(run_dir)
    rows = [{"cand_id": cid, "label": _FROM_VERDICT[v.verdict], "note": v.note, "updated_utc": v.reviewed_utc,
             "lat": None, "lon": None, "score": None} for cid, v in sorted(read_verdicts(gpkg_path(run_dir)).items())]
    return pd.DataFrame(rows, columns=["cand_id", "label", "note", "updated_utc", "lat", "lon", "score"])


def load_candidate_labels(run_dir: Path) -> pd.DataFrame:
    """Labels for a run: the review verdicts in its candidates.gpkg, or candidate_labels.csv for runs without one."""
    if gpkg_path(run_dir).is_file():
        try:
            return _labels_from_gpkg(run_dir)
        except Exception:
            pass
    path = labels_path_for_run(run_dir)
    if not path.exists():
        return pd.DataFrame(columns=["cand_id", "label", "note", "updated_utc", "lat", "lon", "score"])
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=["cand_id", "label", "note", "updated_utc", "lat", "lon", "score"])

    for col in ["cand_id", "label", "note", "updated_utc", "lat", "lon", "score"]:
        if col not in df.columns:
            df[col] = None
    df["cand_id"] = pd.to_numeric(df["cand_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["cand_id"]).copy()
    df["cand_id"] = df["cand_id"].astype(int)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    valid = {"likely", "unlikely", "unknown"}
    df = df[df["label"].isin(valid)].copy()
    return df[["cand_id", "label", "note", "updated_utc", "lat", "lon", "score"]]


def upsert_candidate_label(
    run_dir: Path,
    cand_id: int,
    label: str,
    note: str,
    lat: float | None = None,
    lon: float | None = None,
    score: float | None = None,
) -> Path:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    clean_label = str(label).strip().lower()
    if clean_label not in {"likely", "unlikely", "unknown"}:
        clean_label = "unknown"
    clean_note = str(note).strip()
    gpkg = gpkg_path(run_dir)
    if gpkg.is_file():  # one store with the Review tab and QGIS
        import_legacy_labels(run_dir)
        set_verdict(gpkg, int(cand_id), _TO_VERDICT[clean_label], clean_note)
        return gpkg

    df = load_candidate_labels(run_dir)
    row = {
        "cand_id": int(cand_id),
        "label": clean_label,
        "note": clean_note,
        "updated_utc": now_utc,
        "lat": lat,
        "lon": lon,
        "score": score,
    }

    if not df.empty and int(cand_id) in set(df["cand_id"].astype(int).tolist()):
        df.loc[df["cand_id"].astype(int) == int(cand_id), list(row.keys())] = list(row.values())
    else:
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)

    path = labels_path_for_run(run_dir)
    df.sort_values(["cand_id"], inplace=True)
    df.to_csv(path, index=False)
    return path


def merge_labels_into_candidates(cands_df: pd.DataFrame, labels_df: pd.DataFrame) -> pd.DataFrame:
    out = cands_df.copy()
    out["cand_id"] = pd.to_numeric(out["cand_id"], errors="coerce").astype("Int64")
    out = out.dropna(subset=["cand_id"]).copy()
    out["cand_id"] = out["cand_id"].astype(int)
    if labels_df is None or labels_df.empty:
        out["analyst_label"] = "unknown"
        out["analyst_note"] = ""
        out["analyst_updated_utc"] = ""
        return out

    lbl = labels_df.copy()
    lbl["cand_id"] = pd.to_numeric(lbl["cand_id"], errors="coerce").astype("Int64")
    lbl = lbl.dropna(subset=["cand_id"]).copy()
    lbl["cand_id"] = lbl["cand_id"].astype(int)
    lbl = lbl.drop_duplicates(subset=["cand_id"], keep="last")
    lbl = lbl.rename(
        columns={
            "label": "analyst_label",
            "note": "analyst_note",
            "updated_utc": "analyst_updated_utc",
        }
    )
    out = out.merge(
        lbl[["cand_id", "analyst_label", "analyst_note", "analyst_updated_utc"]],
        on="cand_id",
        how="left",
    )
    out["analyst_label"] = out["analyst_label"].fillna("unknown")
    out["analyst_note"] = out["analyst_note"].fillna("")
    out["analyst_updated_utc"] = out["analyst_updated_utc"].fillna("")
    return out


def candidate_label_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "analyst_label" not in df.columns:
        return {}

    mdf = df.copy()
    mdf["analyst_label"] = mdf["analyst_label"].astype(str).str.lower()
    labeled = mdf[mdf["analyst_label"].isin(["likely", "unlikely"])].copy()
    likely_n = int((mdf["analyst_label"] == "likely").sum())
    unlikely_n = int((mdf["analyst_label"] == "unlikely").sum())
    unknown_n = int((mdf["analyst_label"] == "unknown").sum())

    metrics: Dict[str, Any] = {
        "labeled_total": int(len(labeled)),
        "likely_count": likely_n,
        "unlikely_count": unlikely_n,
        "unknown_count": unknown_n,
    }

    denom = max(1, likely_n + unlikely_n)
    if likely_n + unlikely_n > 0:
        metrics["analyst_precision"] = float(likely_n / denom)
        metrics["analyst_false_positive_rate"] = float(unlikely_n / denom)

    if "score" in mdf.columns:
        mdf["score"] = pd.to_numeric(mdf["score"], errors="coerce")
        mdf = mdf.sort_values("score", ascending=False)
        p_at_k: Dict[str, float] = {}
        coverage_at_k: Dict[str, float] = {}
        for k in (5, 10, 20):
            topk = mdf.head(min(k, len(mdf))).copy()
            if topk.empty:
                continue
            topk_labeled = topk[topk["analyst_label"].isin(["likely", "unlikely"])]
            if topk_labeled.empty:
                continue
            p_at_k[f"p_at_{k}"] = float((topk_labeled["analyst_label"] == "likely").mean())
            coverage_at_k[f"coverage_at_{k}"] = float(len(topk_labeled) / max(1, len(topk)))
        metrics.update(p_at_k)
        metrics.update(coverage_at_k)
    return metrics

