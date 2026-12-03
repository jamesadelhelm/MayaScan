"""Validation of sidebar inputs."""
from __future__ import annotations

import re


def validate_auto_or_numeric(
    value: str,
    *,
    field_name: str,
    min_value: float | None = None,
    max_value: float | None = None,
) -> tuple[bool, str | None]:
    s = value.strip()
    if not s:
        return False, f"{field_name}: value is required."

    m = re.fullmatch(r"auto:p([0-9]+(?:\.[0-9]+)?)", s, flags=re.IGNORECASE)
    if m:
        pct = float(m.group(1))
        if pct < 0 or pct > 100:
            return False, f"{field_name}: auto percentile must be between 0 and 100 (e.g., auto:p96)."
        return True, None

    try:
        val = float(s)
    except Exception:
        return False, f"{field_name}: expected numeric value or auto:pNN (e.g., auto:p96)."

    if min_value is not None and val < min_value:
        return False, f"{field_name}: must be >= {min_value}."
    if max_value is not None and val > max_value:
        return False, f"{field_name}: must be <= {max_value}."
    return True, None


def validate_cluster_eps(value: str) -> tuple[bool, str | None]:
    s = value.strip().lower()
    if not s:
        return False, "Cluster radius (m): value is required."
    if s == "auto":
        return True, None
    try:
        v = float(s)
    except Exception:
        return False, "Cluster radius (m): expected 'auto' or a positive number (e.g., 150)."
    if v <= 0:
        return False, "Cluster radius (m): must be > 0 when numeric."
    return True, None


def parse_consensus_percentiles_csv(value: str) -> tuple[list[float] | None, str | None]:
    s = value.strip()
    if not s:
        return None, "Consensus percentiles: value is required (example: 95,96,97)."
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        return None, "Consensus percentiles: provide comma-separated numbers (example: 95,96,97)."

    vals: list[float] = []
    for p in parts:
        try:
            v = float(p)
        except Exception:
            return None, f"Consensus percentiles: invalid number `{p}`."
        if v < 0.0 or v > 100.0:
            return None, "Consensus percentiles: each value must be between 0 and 100."
        vals.append(v)

    uniq: list[float] = []
    seen: set[float] = set()
    for v in vals:
        key = round(v, 6)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(float(v))
    if not uniq:
        return None, "Consensus percentiles: at least one value is required."
    return uniq, None

