"""Reading progress and values from the pipeline log."""
from __future__ import annotations

import re


def parse_step_from_log_line(line: str) -> tuple[int, str] | None:
    m = re.search(r"Step\s+([0-9]+):\s*(.+)$", line)
    if not m:
        return None
    try:
        step_idx = int(m.group(1))
    except Exception:
        return None
    return step_idx, m.group(2).strip()


def parse_values_used(process_log: str) -> dict:
    out = {}
    m = re.search(r"Initial regions:\s*([0-9]+)", process_log)
    if m:
        out["regions_initial"] = int(m.group(1))

    m = re.search(r"Filtered regions \(after size \+ region-slope q75\):\s*([0-9]+)", process_log)
    if m:
        out["regions_after_slope"] = int(m.group(1))

    m = re.search(r"Positive relief threshold \(m\):\s*([0-9.]+)\s*\(spec=([^)]+)\)", process_log)
    if m:
        out["pos_thresh_m"] = float(m.group(1))
        out["pos_thresh_spec"] = m.group(2).strip()

    m = re.search(r"Min density threshold:\s*([0-9.]+)\s*\(spec=([^)]+)\)", process_log)
    if m:
        out["min_density"] = float(m.group(1))
        out["min_density_spec"] = m.group(2).strip()

    m = re.search(r"DBSCAN eps auto-chosen:\s*([0-9.]+)\s*m\s*\(min_samples=([0-9]+)\)", process_log)
    if m:
        out["dbscan_eps_m"] = float(m.group(1))
        out["dbscan_min_samples"] = int(m.group(2))

    m = re.search(r"Kept candidates after density \+ post-filters:\s*([0-9]+)", process_log)
    if m:
        out["candidates_kept"] = int(m.group(1))

    m = re.search(r"Dropped by edge buffer \([^)]*\):\s*([0-9]+)", process_log)
    if m:
        out["dropped_edge"] = int(m.group(1))

    m = re.search(r"Dropped by consensus support:\s*([0-9]+)", process_log)
    if m:
        out["dropped_consensus"] = int(m.group(1))

    m = re.search(r"Dropped by density \(region mean < min_density\):\s*([0-9]+)", process_log)
    if m:
        out["dropped_density"] = int(m.group(1))

    m = re.search(r"Dropped by post-filters:\s*([0-9]+)", process_log)
    if m:
        out["dropped_post"] = int(m.group(1))

    m = re.search(r"Dropped by spacing de-dup \([^)]*\):\s*([0-9]+)", process_log)
    if m:
        out["dropped_spacing"] = int(m.group(1))

    m = re.search(r"Clusters found:\s*([0-9]+)\s*\(noise=([0-9]+)\)", process_log)
    if m:
        out["clusters_found"] = int(m.group(1))
        out["clusters_noise"] = int(m.group(2))

    return out

