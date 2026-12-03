"""Logging, cache directories, and subprocess helper."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

LOG = logging.getLogger("maya_scan")

def setup_logging(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "process.log"

    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    LOG.addHandler(ch)
    LOG.addHandler(fh)
    LOG.info("Logging to %s", log_path)


def configure_runtime_cache_dirs(out_dir: Path) -> None:
    """
    Keep plotting/font caches inside the runs directory.

    Some execution environments have a read-only or non-writable home cache.
    Matplotlib/fontconfig can otherwise spend a long time trying to build
    caches there, or fail during plot/report generation.
    """
    cache_root = out_dir.parent / ".mayascan_cache"
    mpl_cache = cache_root / "matplotlib"
    xdg_cache = cache_root / "xdg"
    for path in (mpl_cache, xdg_cache):
        path.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))

    LOG.info(
        "Runtime cache dirs: MPLCONFIGDIR=%s | XDG_CACHE_HOME=%s",
        os.environ["MPLCONFIGDIR"],
        os.environ["XDG_CACHE_HOME"],
    )


def run_cmd(cmd: List[str], cwd: Optional[Path] = None) -> None:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    out = (proc.stdout or "").strip()
    if out:
        LOG.info(out)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {' '.join(cmd)}")

