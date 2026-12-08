#!/usr/bin/env python3
"""
Run every shipped preset against the synthetic tile and print a results table.

Usage: python benchmarks/run_synthetic.py
Requires PDAL. Runs offline.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from mayascan.presets import PRESET_VALUES  # noqa: E402

LAS = REPO / "data" / "lidar" / "synthetic_mounds.las"
TRUTH = REPO / "data" / "synthetic_mounds_truth.csv"
MATCH_RADIUS_M = 8


def preset_flags(values: dict[str, object]) -> list[str]:
    """Translate a preset dict into maya_scan.py CLI flags."""
    flags: list[str] = []
    for key, value in values.items():
        name = key.removeprefix("cfg_")
        if name == "consensus_enabled":
            if not value:
                flags.append("--no-consensus")
            continue
        flags += ["--" + name.replace("_", "-"), str(value)]
    return flags


def run_preset(values: dict[str, object], runs_dir: Path, name: str) -> dict:
    cmd = [
        sys.executable, str(REPO / "maya_scan.py"),
        "-i", str(LAS), "--name", name, "--runs-dir", str(runs_dir),
        "--overwrite", "--try-smrf", "--no-html",
        "--validate-against", str(TRUTH),
        "--validate-match-radius-m", str(MATCH_RADIUS_M),
        *preset_flags(values),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"maya_scan.py failed for {name}:\n{proc.stderr[-2000:]}")
    return json.loads((runs_dir / name / "validation_results.json").read_text())


def main() -> None:
    subprocess.run(
        [sys.executable, str(REPO / "benchmarks" / "make_synthetic_lidar.py")],
        cwd=REPO, check=True, stdout=subprocess.DEVNULL,
    )
    print("| Preset | Recall | Candidates | False positives | Chance baseline |")
    print("|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as tmp:
        for i, (preset, values) in enumerate(PRESET_VALUES.items()):
            r = run_preset(values, Path(tmp), f"preset_{i}")
            matched = {s["matched_cand_id"] for s in r["per_site"] if s["hit"]}
            fp = r["total_candidates"] - len(matched)
            print(
                f"| {preset} | {r['hits']}/{r['known_sites']} ({r['recall']:.0%}) "
                f"| {r['total_candidates']} | {fp} | {r['chance_hit_rate']:.1%} |"
            )


if __name__ == "__main__":
    main()
