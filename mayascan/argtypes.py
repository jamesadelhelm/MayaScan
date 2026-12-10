"""Parsing and validation of CLI values."""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import List, Optional

import numpy as np

_RUN_NAME_BAD_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_AUTO_PERCENTILE_RE = re.compile(r"^auto:p([0-9]+(?:\.[0-9]+)?)$", re.IGNORECASE)

def _parse_float_arg(raw: str, field: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"{field} must be numeric, got {raw!r}.") from exc
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{field} must be finite, got {raw!r}.")
    return value


def arg_positive_float(raw: str) -> float:
    v = _parse_float_arg(raw, "Value")
    if v <= 0:
        raise argparse.ArgumentTypeError("Value must be > 0.")
    return v


def arg_nonnegative_float(raw: str) -> float:
    v = _parse_float_arg(raw, "Value")
    if v < 0:
        raise argparse.ArgumentTypeError("Value must be >= 0.")
    return v


def arg_unit_interval(raw: str) -> float:
    v = _parse_float_arg(raw, "Value")
    if not (0.0 <= v <= 1.0):
        raise argparse.ArgumentTypeError("Value must be between 0 and 1.")
    return v


def arg_ge_one_float(raw: str) -> float:
    v = _parse_float_arg(raw, "Value")
    if v < 1.0:
        raise argparse.ArgumentTypeError("Value must be >= 1.")
    return v


def arg_positive_int(raw: str) -> int:
    try:
        v = int(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"Value must be an integer, got '{raw}'.") from exc
    if v < 1:
        raise argparse.ArgumentTypeError("Value must be >= 1.")
    return v


def arg_nonnegative_int(raw: str) -> int:
    try:
        v = int(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"Value must be an integer, got '{raw}'.") from exc
    if v < 0:
        raise argparse.ArgumentTypeError("Value must be >= 0.")
    return v


def normalized_auto_percentile_spec(raw: str) -> Optional[str]:
    s = str(raw).strip().lower()
    m = _AUTO_PERCENTILE_RE.match(s)
    if not m:
        return None
    p = float(m.group(1))
    if not (0.0 <= p <= 100.0):
        raise argparse.ArgumentTypeError("Auto percentile must be between 0 and 100 (auto:pXX).")
    return f"auto:p{p:g}"


def arg_pos_thresh_spec(raw: str) -> str:
    auto = normalized_auto_percentile_spec(raw)
    if auto is not None:
        return auto
    _ = _parse_float_arg(str(raw).strip(), "pos-thresh")
    return str(raw).strip().lower()


def arg_min_density_spec(raw: str) -> str:
    auto = normalized_auto_percentile_spec(raw)
    if auto is not None:
        return auto
    v = _parse_float_arg(str(raw).strip(), "min-density")
    if not (0.0 <= v <= 1.0):
        raise argparse.ArgumentTypeError("min-density numeric value must be between 0 and 1.")
    return str(raw).strip().lower()


def arg_cluster_eps_spec(raw: str) -> str:
    s = str(raw).strip().lower()
    if s == "auto":
        return "auto"
    v = _parse_float_arg(s, "cluster-eps")
    if v <= 0:
        raise argparse.ArgumentTypeError("cluster-eps must be > 0 or 'auto'.")
    return f"{v:g}"


def arg_percentiles_csv(raw: str) -> str:
    s = str(raw).strip()
    if not s:
        raise argparse.ArgumentTypeError("Percentile list must be non-empty (example: 95,96,97).")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Percentile list must contain comma-separated numbers.")
    vals: List[float] = []
    for p in parts:
        v = _parse_float_arg(p, "consensus-percentiles")
        if not (0.0 <= v <= 100.0):
            raise argparse.ArgumentTypeError("Consensus percentiles must be between 0 and 100.")
        vals.append(v)
    uniq = sorted({round(v, 6) for v in vals})
    return ",".join(f"{v:g}" for v in uniq)


def arg_crs(raw: str):
    """A coordinate system: EPSG:xxxx, a bare EPSG code, WKT or a PROJ string."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    text = raw.strip()
    try:
        return CRS.from_user_input(int(text) if text.isdigit() else text)
    except CRSError as exc:
        raise argparse.ArgumentTypeError(f"not a coordinate system: {raw!r}") from exc


def sanitize_run_name(raw: str) -> str:
    name = str(raw).strip()
    name = _RUN_NAME_BAD_CHARS_RE.sub("_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("._-")
    if not name:
        raise ValueError("Run name is empty after sanitization.")
    if name in {".", ".."}:
        raise ValueError("Run name cannot be '.' or '..'.")
    return name[:120]


def ensure_path_within(parent: Path, child: Path) -> None:
    try:
        child.relative_to(parent)
    except ValueError as exc:
        raise RuntimeError(
            f"Resolved output path is outside runs-dir.\n"
            f"runs-dir={parent}\n"
            f"out-dir={child}"
        ) from exc


def parse_auto_percentile(spec: str, values: np.ndarray, positive_only: bool = True) -> float:
    spec_norm = str(spec).strip().lower()
    if not spec_norm.startswith("auto:p"):
        return float(spec_norm)

    m = _AUTO_PERCENTILE_RE.match(spec_norm)
    if not m:
        raise ValueError(f"Invalid auto percentile spec: '{spec}'. Expected auto:pXX.")
    p = float(m.group(1))
    if not (0.0 <= p <= 100.0):
        raise ValueError(f"Auto percentile must be between 0 and 100, got {p}.")

    vals = values[np.isfinite(values)]
    if positive_only:
        vals = vals[vals > 0]
    if vals.size == 0:
        return 0.0
    return float(np.percentile(vals, p))

