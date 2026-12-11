"""Run folders, names, and comparison artifacts."""
from __future__ import annotations

import json
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from mayascan.presets import PRESET_VALUES
from mayascan.threedep import BBox
from webapp.config import MODE_3DEP, MODE_UPLOAD, REPO_ROOT
from webapp.log_parsing import parse_values_used


def preset_slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "preset"


def read_run_summary(run_dir: Path) -> dict[str, object]:
    out: dict[str, object] = {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "candidates": None,
        "clusters": None,
        "noise": None,
        "top_score": None,
        "mean_score": None,
        "median_score": None,
    }

    vals = parse_values_used(read_text_safely(run_dir / "process.log"))
    if "candidates_kept" in vals:
        out["candidates"] = vals.get("candidates_kept")
    if "clusters_found" in vals:
        out["clusters"] = vals.get("clusters_found")
    if "clusters_noise" in vals:
        out["noise"] = vals.get("clusters_noise")

    csv_path = run_dir / "candidates.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            if "score" in df.columns:
                s = pd.to_numeric(df["score"], errors="coerce").dropna()
                if not s.empty:
                    out["top_score"] = float(s.max())
                    out["mean_score"] = float(s.mean())
                    out["median_score"] = float(s.median())
            if out["candidates"] is None:
                out["candidates"] = int(len(df))
        except Exception:
            pass
    return out


def write_preset_compare_artifacts(
    runs_dir: Path,
    base_name: str,
    compare_payload: dict[str, object],
) -> tuple[Path, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{base_name}_preset_compare_{stamp}"
    json_path = runs_dir / f"{stem}.json"
    md_path = runs_dir / f"{stem}.md"

    json_path.write_text(json.dumps(compare_payload, indent=2), encoding="utf-8")

    runs = compare_payload.get("runs", [])
    baseline = compare_payload.get("baseline_preset", "")
    lines: list[str] = []
    lines.append(f"# MayaScan Preset Comparison: {base_name}")
    lines.append("")
    lines.append(f"- Timestamp: **{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}**")
    lines.append(f"- Baseline preset: **{baseline}**")
    lines.append("")
    lines.append("| preset | run_name | candidates | clusters | noise | top_score | mean_score | median_score | d_candidates | d_top_score |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    if isinstance(runs, list):
        for r in runs:
            if not isinstance(r, dict):
                continue
            lines.append(
                f"| {r.get('preset','')} | {r.get('run_name','')} | {r.get('candidates','')} | {r.get('clusters','')} | "
                f"{r.get('noise','')} | {r.get('top_score','')} | {r.get('mean_score','')} | {r.get('median_score','')} | "
                f"{r.get('d_candidates_vs_baseline','')} | {r.get('d_top_score_vs_baseline','')} |"
            )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def resolve_source_args(mode: str, uploaded, input_local: str, bbox_text: str = "") -> list[str] | None:
    """Pipeline arguments that select the input: ["-i", path] or ["--bbox", box]. None after showing an error."""
    if mode == MODE_3DEP:
        try:
            bbox = BBox.parse(bbox_text)
        except ValueError as exc:
            st.error(str(exc))
            return None
        args = ["--bbox", bbox.as_text()]
        if bbox.area_km2 > 10.0:  # the CLI's default limit; larger boxes run as tiled surveys
            args += ["--max-area-km2", f"{bbox.area_km2 + 0.1:.1f}"]
        return args

    if mode == MODE_UPLOAD:
        if uploaded is None:
            st.error("Please upload a .laz/.las point cloud or a DTM GeoTIFF.")
            return None
        data_dir = REPO_ROOT / "data" / "lidar"
        data_dir.mkdir(parents=True, exist_ok=True)
        uploaded_safe = sanitize_filename(uploaded.name)
        upload_stamp = unique_stamp()
        input_path = data_dir / f"{upload_stamp}_{uploaded_safe}"
        input_path.write_bytes(uploaded.getvalue())
        return ["-i", str(input_path)]

    input_path = Path(input_local).expanduser()
    if not input_path.is_absolute():
        input_path = (REPO_ROOT / input_path).resolve()
    if not input_path.exists():
        st.error(f"Input not found: {input_path}")
        return None
    return ["-i", str(input_path)]


def resolve_runs_dir(runs_dir_value: str) -> Path:
    p = Path(runs_dir_value).expanduser()
    return (REPO_ROOT / p).resolve() if not p.is_absolute() else p.resolve()


def sanitize_run_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    cleaned = cleaned.strip("._-")
    if not cleaned:
        cleaned = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return cleaned[:120]


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)
    cleaned = cleaned.strip("._-")
    return cleaned or "input.laz"


def unique_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def next_default_run_name() -> str:
    return f"run_{unique_stamp()}"


def next_unique_run_name(runs_dir: Path, base_name: str) -> str:
    """
    Return a filesystem-safe run name that does not already exist under runs_dir.
    """
    safe_base = sanitize_run_name(base_name)
    candidate = safe_base
    if not (runs_dir / candidate).exists():
        return candidate

    stamp = unique_stamp()
    candidate = sanitize_run_name(f"{safe_base}_{stamp}")
    if not (runs_dir / candidate).exists():
        return candidate

    for i in range(1, 1000):
        candidate = sanitize_run_name(f"{safe_base}_{stamp}_{i}")
        if not (runs_dir / candidate).exists():
            return candidate

    return sanitize_run_name(f"{safe_base}_{unique_stamp()}")


def normalize_compare_presets(values: list[str] | tuple[str, ...] | None) -> list[str]:
    """
    Keep only valid presets, deduplicate, preserve order.
    """
    if not values:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for v in values:
        if v in PRESET_VALUES and v not in seen:
            out.append(v)
            seen.add(v)
    return out


def list_existing_runs(runs_dir_path: Path) -> list[str]:
    if not runs_dir_path.exists():
        return []
    try:
        runs = [p for p in runs_dir_path.iterdir() if p.is_dir() and not p.name.startswith(".")]
        runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return [p.name for p in runs]
    except Exception:
        return []


def summarize_run_option(run_dir: Path) -> str:
    name = run_dir.name
    try:
        ts = datetime.fromtimestamp(run_dir.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except Exception:
        ts = "unknown time"

    candidates = "?"
    process_log = run_dir / "process.log"
    if process_log.exists():
        vals = parse_values_used(read_text_safely(process_log))
        if "candidates_kept" in vals:
            candidates = str(vals["candidates_kept"])

    input_name = "input unknown"
    report_md = run_dir / "report.md"
    if report_md.exists():
        m = re.search(r"- Input:\s*`([^`]+)`", read_text_safely(report_md))
        if m:
            input_name = Path(m.group(1)).name
    try:  # tiled surveys write no report.md; their run_params.json says what was surveyed
        meta = json.loads(read_text_safely(run_dir / "run_params.json") or "{}")
    except ValueError:
        meta = {}
    if isinstance(meta, dict) and meta.get("kind") == "survey":
        if candidates == "?" and meta.get("candidate_count") is not None:
            candidates = str(meta["candidate_count"])
        if meta.get("input_folder"):
            input_name = f"survey of {Path(meta['input_folder']).name}/"
        elif meta.get("bbox_wgs84"):
            input_name = f"3DEP survey, {meta.get('bbox_area_km2', '?')} km²"
        elif isinstance(meta.get("source"), dict) and meta["source"].get("source") in ("ahn", "france", "scotland", "wales", "norway"):
            name = {"ahn": "AHN", "france": "IGN LiDAR HD", "scotland": "Scottish LiDAR", "wales": "Welsh LiDAR", "norway": "Norwegian DTM"}[meta["source"]["source"]]
            input_name = f"{name} survey, {meta.get('envelope_area_km2', '?')} km²"

    return f"{name} | {ts} | cands: {candidates} | {input_name}"


def project_neighbours(run_dir: Path) -> set:
    """Files outside the run folder, but in its runs folder, that the run's QGIS project points to."""
    import xml.etree.ElementTree as ET

    from mayascan.qgis_project import project_path

    qgs = project_path(run_dir)
    found = set()
    if not qgs.is_file():
        return found
    try:
        root = ET.parse(qgs).getroot()
    except ET.ParseError:
        return found
    base = run_dir.parent.resolve()
    for ds in root.iter("datasource"):
        src = (ds.text or "").split("|")[0]
        if not src.startswith("../"):
            continue
        p = (run_dir / src).resolve()
        if p.is_file() and base in p.parents:
            found.add(p)
    return found


def zip_run_dir(run_dir: Path, zip_path: Path) -> Path:
    """Zip the run folder, plus files its QGIS project uses from beside it (answer keys in
    runs/answer_keys/), at the same relative place so the project still finds them after unzipping."""
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in run_dir.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(run_dir.parent))
        for p in sorted(project_neighbours(run_dir)):
            zf.write(p, p.relative_to(run_dir.parent))
    return zip_path


def read_text_safely(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def wait_for_file(path: Path, timeout_s: float = 6.0, poll_s: float = 0.25) -> bool:
    """
    Small UX helper: pipelines sometimes finish, but the last files land a moment later.
    This avoids “it appeared a minute later” confusion.
    """
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if path.exists() and path.stat().st_size > 0:
            return True
        time.sleep(poll_s)
    return path.exists()

