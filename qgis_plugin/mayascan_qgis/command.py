"""Building and following a `mayascan` run, without QGIS (so it can be tested anywhere).

The plugin runs MayaScan as a separate program instead of importing it: QGIS ships its
own Python, and installing MayaScan's dependencies into it is fragile. MayaScan is
installed once on its own (pip, conda or Docker), and the plugin finds the `mayascan`
command, runs it, and follows its log.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence

ENV_VAR = "MAYASCAN_EXE"
_STEP = re.compile(r"\bStep (\d)[a-z]?:")
_TILE = re.compile(r"\bTile \S+ done \((\d+) of (\d+)\)")
_BAD = re.compile(r"[^A-Za-z0-9_.-]+")
LAST_STEP = 7  # the pipeline logs "Step 0" … "Step 7"


def _candidates_for_executable() -> List[Path]:
    """Places a `mayascan` command is commonly installed when it is not on QGIS's PATH."""
    exe = "mayascan.exe" if sys.platform == "win32" else "mayascan"
    sub = "Scripts" if sys.platform == "win32" else "bin"
    home = Path.home()
    roots = [home / d for d in ("miniforge3", "mambaforge", "miniconda3", "anaconda3", "micromamba")]
    found = []
    for root in roots:
        found.append(root / "envs" / "mayascan" / sub / exe)
        found.append(root / sub / exe)
    found.append(home / ".local" / "bin" / exe)
    if sys.platform == "darwin":
        found += [Path("/opt/homebrew/bin") / exe, Path("/usr/local/bin") / exe]
    return found


def find_executable(configured: Optional[str] = None) -> Optional[str]:
    """The `mayascan` command: as configured, else $MAYASCAN_EXE, else on PATH, else a common install place."""
    for value in (configured, os.environ.get(ENV_VAR)):
        if value and Path(value).is_file():
            return str(value)
    on_path = shutil.which("mayascan")
    if on_path:
        return on_path
    for path in _candidates_for_executable():
        if path.is_file():
            return str(path)
    return None


def run_name(text: str, stem: str = "run") -> str:
    """A run folder name MayaScan accepts: given text, or the input's name and the time."""
    name = _BAD.sub("_", (text or "").strip()).strip("._-")
    if not name:
        name = f"{_BAD.sub('_', stem).strip('._-') or 'run'}_{datetime.now():%Y%m%d_%H%M%S}"
    return name[:120]


@dataclass
class Settings:
    min_height_m: float = 0.3
    dome_fit: float = 6.0
    min_retention: float = 0.0
    rank_by_shape: bool = False
    rank_by_height: bool = False  # do not rank humps on longer ridges (roads, levees) lower
    html_report: bool = False


def build_command(
    exe: str,
    name: str,
    runs_dir: str,
    settings: Settings,
    input_path: Optional[str] = None,
    bbox: Optional[Sequence[float]] = None,
    input_crs: Optional[str] = None,
    max_area_km2: Optional[float] = None,
    try_smrf: bool = False,
) -> List[str]:
    """Arguments for one run, from a file or folder (input_path) or a WGS84 box (bbox)."""
    if (input_path is None) == (bbox is None):
        raise ValueError("Give either an input file or an area, not both")
    cmd = [exe]
    if input_path is not None:
        cmd += ["-i", str(input_path)]
        if input_crs:
            cmd += ["--input-crs", input_crs]
        if try_smrf:  # classify ground with SMRF: for point clouds without a ground class
            cmd.append("--try-smrf")
    else:
        assert bbox is not None
        cmd += ["--bbox", ",".join(f"{v:.6f}" for v in bbox)]
        if max_area_km2:
            cmd += ["--max-area-km2", f"{max_area_km2:g}"]
    cmd += ["--name", name, "--runs-dir", str(runs_dir), "--overwrite",
            "--mound-min-prominence", f"{settings.min_height_m:g}",
            "--mound-dome-fit", f"{settings.dome_fit:g}",
            "--mound-min-retention", f"{settings.min_retention:g}"]
    if settings.rank_by_shape:
        cmd.append("--rank-by-shape")
    if settings.rank_by_height:
        cmd.append("--rank-by-height")
    if not settings.html_report:
        cmd.append("--no-html")
    return cmd


def progress(line: str, last: float = 0.0) -> float:
    """Percent done after a log line: survey tiles when the run is tiled, pipeline steps otherwise."""
    tile = _TILE.search(line)
    if tile:
        done, total = int(tile.group(1)), int(tile.group(2))
        return max(last, 95.0 * done / max(total, 1))
    step = _STEP.search(line)
    if step:
        return max(last, 95.0 * int(step.group(1)) / (LAST_STEP + 1))
    return last


@dataclass
class RunOutputs:
    run_dir: Path

    @property
    def candidates(self) -> str:
        return f"{self.run_dir / 'candidates.gpkg'}|layername=candidates"

    @property
    def footprints(self) -> str:
        return f"{self.run_dir / 'candidates.gpkg'}|layername=candidate_footprints"

    @property
    def layer_definition(self) -> Path:
        return self.run_dir / f"{self.run_dir.name}.qlr"

    def candidate_count(self) -> int:
        csv = self.run_dir / "candidates.csv"
        if not csv.is_file():
            return 0
        with open(csv, encoding="utf-8") as fh:
            return max(0, sum(1 for _ in fh) - 1)
