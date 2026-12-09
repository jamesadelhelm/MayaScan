"""Building and describing the pipeline command."""
from __future__ import annotations

import sys
from pathlib import Path

from webapp.config import REPO_ROOT, SCRIPT_PATH


def build_cmd(
    source_args: list[str],
    run_name: str,
    runs_dir: Path,
    overwrite: bool,
    try_smrf: bool,
    pos_thresh: str,
    min_density: str,
    density_sigma: float,
    max_slope_deg: float,
    consensus_enabled: bool,
    consensus_percentiles: str,
    consensus_min_support: int,
    consensus_radius_m: float,
    min_peak: float,
    min_area_m2: float,
    max_area_m2: float,
    min_extent: float,
    max_aspect: float,
    edge_buffer_m: float,
    min_spacing_m: float,
    min_prominence: float,
    min_compactness: float,
    min_solidity: float,
    cluster_eps: str,
    min_samples: int,
    report_top_n: int,
    label_top_n: int,
    no_html: bool,
    resolution_m: float | None = None,
    smrf_scalar: float | None = None,
    smrf_slope: float | None = None,
    smrf_threshold: float | None = None,
    smrf_window: float | None = None,
    max_peak_offset: float = 0.0,
    tpi_radius_m: float = 50.0,
    max_tpi: float = 0.0,
    detect_depressions: bool = False,
    validate_against: str = "",
    validate_match_radius_m: float = 25.0,
    detector: str = "prominence",
    mound_min_prominence: float = 0.3,
    mound_dome_fit: float = 6.0,
):
    cmd = [sys.executable, str(SCRIPT_PATH)]
    cmd += list(source_args)  # ["-i", path] or ["--bbox", box]
    cmd += ["--name", run_name]
    cmd += ["--runs-dir", str(runs_dir)]

    if overwrite:
        cmd += ["--overwrite"]
    if try_smrf:
        cmd += ["--try-smrf"]
    if no_html:
        cmd += ["--no-html"]

    if resolution_m is not None and resolution_m > 0:
        cmd += ["--resolution-m", str(resolution_m)]

    if try_smrf:
        if smrf_scalar is not None:
            cmd += ["--smrf-scalar", str(smrf_scalar)]
        if smrf_slope is not None:
            cmd += ["--smrf-slope", str(smrf_slope)]
        if smrf_threshold is not None:
            cmd += ["--smrf-threshold", str(smrf_threshold)]
        if smrf_window is not None:
            cmd += ["--smrf-window", str(smrf_window)]

    cmd += ["--detector", detector]
    if detector == "prominence":
        cmd += ["--mound-min-prominence", str(mound_min_prominence)]
        cmd += ["--mound-dome-fit", str(mound_dome_fit)]
        cmd += ["--edge-buffer-m", str(edge_buffer_m)]
    else:
        if pos_thresh.strip():
            cmd += ["--pos-thresh", pos_thresh.strip()]
        if min_density.strip():
            cmd += ["--min-density", min_density.strip()]
        if density_sigma is not None:
            cmd += ["--density-sigma", str(density_sigma)]
        if max_slope_deg is not None:
            cmd += ["--max-slope-deg", str(max_slope_deg)]
        if not consensus_enabled:
            cmd += ["--no-consensus"]
        else:
            if consensus_percentiles.strip():
                cmd += ["--consensus-percentiles", consensus_percentiles.strip()]
            if consensus_min_support is not None:
                cmd += ["--consensus-min-support", str(consensus_min_support)]
            if consensus_radius_m is not None:
                cmd += ["--consensus-radius-m", str(consensus_radius_m)]

        cmd += ["--min-peak", str(min_peak)]
        cmd += ["--min-area-m2", str(min_area_m2)]
        cmd += ["--max-area-m2", str(max_area_m2)]
        cmd += ["--min-extent", str(min_extent)]
        cmd += ["--max-aspect", str(max_aspect)]
        cmd += ["--edge-buffer-m", str(edge_buffer_m)]
        cmd += ["--min-spacing-m", str(min_spacing_m)]
        cmd += ["--min-prominence", str(min_prominence)]
        cmd += ["--min-compactness", str(min_compactness)]
        cmd += ["--min-solidity", str(min_solidity)]

        cmd += ["--max-peak-offset", str(max_peak_offset)]
        cmd += ["--tpi-radius-m", str(tpi_radius_m)]
        if max_tpi > 0.0:
            cmd += ["--max-tpi", str(max_tpi)]

    if detect_depressions:
        cmd += ["--detect-depressions"]

    if cluster_eps.strip():
        cmd += ["--cluster-eps", cluster_eps.strip()]
    cmd += ["--min-samples", str(min_samples)]

    cmd += ["--report-top-n", str(report_top_n)]
    cmd += ["--label-top-n", str(label_top_n)]

    if validate_against.strip():
        validate_path = Path(validate_against.strip()).expanduser()
        if not validate_path.is_absolute():
            validate_path = (REPO_ROOT / validate_path).resolve()
        if validate_path.exists():
            cmd += ["--validate-against", str(validate_path)]
            cmd += ["--validate-match-radius-m", str(validate_match_radius_m)]

    return cmd


def parse_cmd_settings(cmd: list[str]) -> dict:
    out: dict[str, object] = {}
    if not cmd:
        return out
    boolean_flags = {"--overwrite", "--try-smrf", "--no-html", "--no-consensus", "--detect-depressions"}

    i = 0
    while i < len(cmd):
        tok = cmd[i]
        if tok.startswith("--"):
            key = tok.lstrip("-")
            if tok in boolean_flags:
                out[key] = True
            elif i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
                out[key] = cmd[i + 1]
                i += 1
        i += 1
    return out

