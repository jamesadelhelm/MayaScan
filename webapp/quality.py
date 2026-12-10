"""Checks on run settings and tuning hints."""
from __future__ import annotations

import pandas as pd


def to_float_or_none(value) -> float | None:
    try:
        if value is None:
            return None
        v = float(value)
        if pd.isna(v):
            return None
        return v
    except Exception:
        return None


def _to_int_or_none(value) -> int | None:
    try:
        if value is None:
            return None
        v = int(value)
        return v
    except Exception:
        return None


def assess_run_quality(used: dict, df: pd.DataFrame | None) -> dict[str, object]:
    """
    Heuristic quality badge for triage confidence (not ground truth).
    """
    cand_count = _to_int_or_none(used.get("candidates_kept"))
    clusters = _to_int_or_none(used.get("clusters_found"))
    noise = _to_int_or_none(used.get("clusters_noise"))
    top_score = None
    median_score = None
    if df is not None and not df.empty and "score" in df.columns:
        s = pd.to_numeric(df["score"], errors="coerce").dropna()
        if not s.empty:
            top_score = float(s.max())
            median_score = float(s.median())

    # The score thresholds below are on the LRM detector's composite-score scale;
    # prominence scores are heights in meters, so those checks do not apply.
    lrm_scores = used.get("detector", "lrm") != "prominence"

    noise_frac = None
    if clusters is not None and noise is not None and cand_count and cand_count > 0:
        noise_frac = float(noise) / float(max(1, cand_count))

    check_details: list[dict[str, object]] = [
        {
            "label": "Candidate count in useful review range",
            "target": "8-250",
            "observed": "—" if cand_count is None else str(cand_count),
            "passed": (cand_count is not None and 8 <= cand_count <= 250),
        },
        {
            "label": "At least one non-noise cluster",
            "target": ">= 1 cluster",
            "observed": "—" if clusters is None else str(clusters),
            "passed": (clusters is not None and clusters >= 1),
        },
        {
            "label": "Top score threshold",
            "target": ">= 2.0",
            "observed": "—" if top_score is None else f"{top_score:.3f}",
            "passed": (top_score is not None and top_score >= 2.0),
        },
        {
            "label": "Median score threshold",
            "target": ">= 0.35",
            "observed": "—" if median_score is None else f"{median_score:.3f}",
            "passed": (median_score is not None and median_score >= 0.35),
        },
        {
            "label": "Noise fraction threshold",
            "target": "<= 0.70",
            "observed": "—" if noise_frac is None else f"{noise_frac:.3f}",
            "passed": (None if noise_frac is None else noise_frac <= 0.70),
        },
    ]

    if not lrm_scores:
        check_details = [c for c in check_details if "score threshold" not in str(c["label"])]
    checks = [(str(c["label"]), bool(c["passed"])) for c in check_details if c.get("passed") is not None]

    total = len(checks)
    passed = sum(1 for _, ok in checks if ok)
    ratio = (float(passed) / float(total)) if total else 0.0

    if ratio >= 0.75:
        label = "Output in expected ranges"
        tone = "#0f766e"
        bg = "#ecfdf5"
    elif ratio >= 0.45:
        label = "Output partly in expected ranges"
        tone = "#b45309"
        bg = "#fffbeb"
    else:
        label = "Output outside expected ranges"
        tone = "#b91c1c"
        bg = "#fef2f2"

    return {
        "label": label,
        "needs_tuning": ratio < 0.45,
        "tone": tone,
        "bg": bg,
        "passed": passed,
        "total": total,
        "checks": checks,
        "check_details": check_details,
        "candidate_count": cand_count,
        "clusters": clusters,
        "noise": noise,
        "top_score": top_score,
        "median_score": median_score,
    }


def quality_action_hints(quality: dict[str, object], used: dict) -> list[str]:
    hints: list[str] = []
    cand_count = _to_int_or_none(quality.get("candidate_count"))
    clusters = _to_int_or_none(quality.get("clusters"))
    top_score = to_float_or_none(quality.get("top_score"))
    median_score = to_float_or_none(quality.get("median_score"))
    pos_spec = str(used.get("pos_thresh_spec") or "").strip()
    dens_spec = str(used.get("min_density_spec") or "").strip()

    if used.get("detector") == "prominence":
        if cand_count is not None and cand_count < 8:
            hints.append("Few candidates. Lower `Minimum prominence` to 0.2 m to include lower mounds.")
        if cand_count is not None and cand_count > 250:
            hints.append("Many candidates. Raise `Minimum prominence` to 0.5 m, or review from the top of the ranking.")
        if clusters is not None and clusters < 1:
            hints.append("No clusters found. Try `--cluster-eps auto` (or increase fixed eps) and reduce `min-samples` to 3-4.")
        return hints[:4]
    if cand_count is not None and cand_count < 8:
        hints.append("Candidate count is low. Try `Exploratory` preset or lower `min-density` and `min-prominence` slightly.")
    if clusters is not None and clusters < 1:
        hints.append("No clusters found. Try `--cluster-eps auto` (or increase fixed eps) and reduce `min-samples` to 3-4.")
    if top_score is not None and top_score < 2.0:
        hints.append("Top score is low. Relax shape strictness (`min_compactness`, `min_solidity`, `min_extent`) a bit.")
    if median_score is not None and median_score < 0.35:
        hints.append("Median score is low. Raise relief signal by lowering `pos-thresh` percentile (e.g., `auto:p95`).")
    if pos_spec and pos_spec.startswith("auto:p") and pos_spec.lower() not in {"auto:p95", "auto:p94"}:
        hints.append("For noisy/flat tiles, test `pos-thresh auto:p95` and compare outcomes in Preset Comparison.")
    if dens_spec and dens_spec.startswith("auto:p") and dens_spec.lower() not in {"auto:p55", "auto:p50"}:
        hints.append("If density gate is strict, try `min-density auto:p55` and inspect filter waterfall deltas.")

    return hints[:4]


def tuning_hints_from_filter_waterfall(
    dropped_edge: int | None,
    dropped_consensus: int | None,
    dropped_density: int | None,
    dropped_post: int | None,
    dropped_spacing: int | None,
    kept: int | None,
) -> list[str]:
    vals = {
        "edge": int(dropped_edge or 0),
        "consensus": int(dropped_consensus or 0),
        "density": int(dropped_density or 0),
        "post": int(dropped_post or 0),
        "spacing": int(dropped_spacing or 0),
        "kept": int(kept or 0),
    }
    total = sum(vals.values())
    if total <= 0:
        return []

    hints: list[str] = []
    kept_count = vals["kept"]
    if kept_count < 8:
        hints.append("Recall is low. Try easing strictness: lower `min_density`, lower `min_prominence`, or reduce `consensus_min_support`.")
    elif kept_count > 300:
        hints.append("Candidate count is very high. Tighten strictness: raise `pos-thresh`, raise `min_density`, or increase `min_compactness`.")

    if vals["consensus"] / total >= 0.35:
        hints.append("Consensus is dropping many regions. Consider a larger `consensus-radius-m` or lower `consensus-min-support`.")
    if vals["density"] / total >= 0.35:
        hints.append("Density gate dominates drops. Lower `min-density` percentile or reduce `density-sigma` for less neighborhood smoothing.")
    if vals["post"] / total >= 0.45:
        hints.append("Shape/physics filters dominate. Recheck `min_peak`, `min_extent`, `min_compactness`, `min_solidity`, and area bounds.")
    if vals["spacing"] / total >= 0.30:
        hints.append("Spacing de-dup is collapsing nearby points. Lower `min-spacing-m` if you need finer settlement granularity.")
    if vals["edge"] / total >= 0.30:
        hints.append("Edge buffer is dropping many regions. Reduce `edge-buffer-m` or process larger tiles with overlap.")

    return hints[:4]


def run_failure_hints(log_text: str) -> list[str]:
    t = (log_text or "").lower()
    hints = [
        "Open the **Run details** tab and check the last error line in logs.",
        "Try a new run name or enable `Overwrite run folder`.",
    ]
    if "pdal" in t and ("not found" in t or "no such file" in t):
        hints.insert(0, "PDAL appears unavailable; install/verify it (`pdal --version`).")
    if "input laz/las not found" in t or "input file not found" in t:
        hints.insert(0, "Input path looks invalid; verify the selected point cloud or DTM file exists.")
    if "run dir already exists" in t:
        hints.insert(0, "Run folder already exists; enable overwrite or change run name.")
    if "dtm has no crs" in t:
        hints.insert(0, "DTM CRS is missing; confirm the source file has valid georeferencing (or pass --input-crs for a raster).")
    return hints

