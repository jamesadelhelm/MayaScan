"""Score formula and per-candidate breakdowns."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from webapp.quality import to_float_or_none


def score_formula_strings(run_params_data: dict | None) -> tuple[dict[str, float], str, str, str]:
    params = {}
    if isinstance(run_params_data, dict):
        p = run_params_data.get("params")
        if isinstance(p, dict):
            params = p

    exps = {
        "density": float(params.get("score_density_exp", 1.0)),
        "peak_relief_m": float(params.get("score_peak_exp", 1.0)),
        "extent": float(params.get("score_extent_exp", 0.35)),
        "consensus_support": float(params.get("score_consensus_exp", 0.40)),
        "prominence_m": float(params.get("score_prominence_exp", 0.75)),
        "compactness": float(params.get("score_compactness_exp", 0.20)),
        "solidity": float(params.get("score_solidity_exp", 0.20)),
        "area_m2": float(params.get("score_area_exp", 0.50)),
    }
    a = exps["density"]
    b = exps["peak_relief_m"]
    c = exps["extent"]
    d = exps["consensus_support"]
    e = exps["prominence_m"]
    f = exps["compactness"]
    g = exps["solidity"]
    h = exps["area_m2"]

    formula_generic = (
        "score = density^a * peak^b * extent^c * consensus_support^d * "
        "prominence^e * compactness^f * solidity^g * area^h"
    )
    formula_numeric = (
        "score = density^"
        f"{a:.2f} * peak^{b:.2f} * extent^{c:.2f} * consensus_support^{d:.2f} * "
        f"prominence^{e:.2f} * compactness^{f:.2f} * solidity^{g:.2f} * area^{h:.2f}"
    )
    exponent_legend = (
        f"a={a:.2f}, b={b:.2f}, c={c:.2f}, d={d:.2f}, "
        f"e={e:.2f}, f={f:.2f}, g={g:.2f}, h={h:.2f}"
    )
    return exps, formula_generic, formula_numeric, exponent_legend


def run_detector(run_params_data: dict | None) -> str:
    """Detector a run used; runs written before the prominence detector used LRM."""
    if isinstance(run_params_data, dict) and isinstance(run_params_data.get("params"), dict):
        return str(run_params_data["params"].get("detector", "lrm"))
    return "lrm"


def score_formula_readable(run_params_data: dict | None) -> tuple[str, pd.DataFrame]:
    if run_detector(run_params_data) == "prominence":
        params = run_params_data.get("params", {}) if isinstance(run_params_data, dict) else {}
        shaped = bool(params.get("mound_shape_ranking", False))  # older runs ranked by height
        ridged = bool(params.get("mound_ridge_demotion", False))
        steep = bool(params.get("mound_steep_demotion", False))  # older runs did not lower steep-faced tops
        liked = bool(params.get("mound_likeness_ranking", False))  # older runs did not use the likeness model
        linear = float(params.get("mound_linear_fit", 0.0) or 0.0) > 0  # older runs had no linear candidates
        height = (
            "height = max(prominence, dome height" + (", linear height" if linear else "") + ") (m)\n"
            "  prominence: how far the ground drops from the summit before it joins higher ground\n"
            "  dome height: height of a dome fitted above the slope around it, when it fits cleanly"
            + ("\n  linear height: height of a straight ridge fitted the same way, whose crest ends within 70 m"
               if linear else "")
        )
        readable = ("Score = height" + (" × ridge demotion" if ridged else "") + (" × steep demotion" if steep else "") + (" × likeness" if liked else "") + (" × 0.3 if linear" if linear else "")
                    + (" × regularity" if shaped else "")
                    + "\n" + height)
        rows = [{
            "Component": "Height",
            "Exponent": 1.0,
            "Meaning": "Mounds on level ground score close to their height; bluff spurs and ridge noses score near zero.",
        }]
        if ridged:
            rows.append({
                "Component": "Ridge demotion",
                "Exponent": 1.0,
                "Meaning": "exp(−max(0, through_ridge − 0.3) / 0.5): humps on roads, levees and banks rank lower.",
            })
        if steep:
            rows.append({
                "Component": "Steep demotion",
                "Exponent": 1.0,
                "Meaning": "max(0.3, exp(−max(0, flank_slope − 0.4) / 0.25)): tops with a face much steeper than the ground "
                           "around them (bedrock knolls, boulders, cut edges) rank lower.",
            })
        if liked:
            rows.append({
                "Component": "Likeness",
                "Exponent": 1.0,
                "Meaning": "0–1, a learned model of the candidate's shape (dome or ridge fit, retention, flank slope, regularity, "
                           "footprint size) and the terrain within 30 m, fitted on the benchmarks' tuning sites; "
                           "not a calibrated probability.",
            })
        if linear:
            rows.append({
                "Component": "Linear candidates",
                "Exponent": 1.0,
                "Meaning": "× 0.3 for candidates found only by the ridge fit (detected_by = linear): listed, "
                           "but after summits and domes of similar height.",
            })
        if shaped:
            rows.append({
                "Component": "Regularity",
                "Exponent": 1.0,
                "Meaning": "Solidity² × centring of the footprint (0–1); convex footprints with the top on their midline rank higher.",
            })
        return readable, pd.DataFrame(rows)
    exps, _, _, _ = score_formula_strings(run_params_data)
    readable = (
        "Score =\n"
        f"  Density^{exps['density']:.2f}\n"
        f"  x PeakRelief^{exps['peak_relief_m']:.2f}\n"
        f"  x Extent^{exps['extent']:.2f}\n"
        f"  x Support^{exps['consensus_support']:.2f}\n"
        f"  x Prominence^{exps['prominence_m']:.2f}\n"
        f"  x Compactness^{exps['compactness']:.2f}\n"
        f"  x Solidity^{exps['solidity']:.2f}\n"
        f"  x Area^{exps['area_m2']:.2f}"
    )
    rows = [
        {
            "Component": "Density",
            "Exponent": round(exps["density"], 2),
            "Meaning": "How concentrated nearby candidate features are.",
        },
        {
            "Component": "Peak Relief",
            "Exponent": round(exps["peak_relief_m"], 2),
            "Meaning": "Strength of the local topographic high point.",
        },
        {
            "Component": "Extent",
            "Exponent": round(exps["extent"], 2),
            "Meaning": "How much of the candidate bounding box is filled.",
        },
        {
            "Component": "Consensus Support",
            "Exponent": round(exps["consensus_support"], 2),
            "Meaning": "How consistently the candidate appears across thresholds.",
        },
        {
            "Component": "Prominence",
            "Exponent": round(exps["prominence_m"], 2),
            "Meaning": "How much the candidate stands out from nearby terrain.",
        },
        {
            "Component": "Compactness",
            "Exponent": round(exps["compactness"], 2),
            "Meaning": "How non-line-like the shape is.",
        },
        {
            "Component": "Solidity",
            "Exponent": round(exps["solidity"], 2),
            "Meaning": "How solid/convex (vs fragmented) the shape is.",
        },
        {
            "Component": "Area",
            "Exponent": round(exps["area_m2"], 2),
            "Meaning": "Footprint size influence in the final ranking.",
        },
    ]
    return readable, pd.DataFrame(rows)


def score_breakdown_df(row: pd.Series, run_params_data: dict | None) -> pd.DataFrame | None:
    if run_detector(run_params_data) == "prominence":
        return None  # the score is the prominence itself; there is nothing to break down
    exps, _, _, _ = score_formula_strings(run_params_data)
    floors = {
        "density": 1e-9,
        "peak_relief_m": 1e-9,
        "extent": 1e-6,
        "consensus_support": 1.0,
        "prominence_m": 1e-6,
        "compactness": 1e-6,
        "solidity": 1e-6,
        "area_m2": 1e-9,
    }
    label_map = {
        "density": "density",
        "peak_relief_m": "peak relief (m)",
        "extent": "extent",
        "consensus_support": "consensus support",
        "prominence_m": "prominence (m)",
        "compactness": "compactness",
        "solidity": "solidity",
        "area_m2": "area (m²)",
    }

    rows = []
    est_score = 1.0
    for key in ["density", "peak_relief_m", "extent", "consensus_support", "prominence_m", "compactness", "solidity", "area_m2"]:
        if key not in row:
            return None
        raw = to_float_or_none(row.get(key))
        if raw is None:
            return None
        raw_f = max(float(floors[key]), float(raw))
        exp = float(exps[key])
        term = float(raw_f ** exp)
        est_score *= term
        rows.append(
            {
                "component": label_map[key],
                "raw_value": raw,
                "exponent": exp,
                "term": term,
            }
        )

    out = pd.DataFrame(rows)
    out["term_norm"] = out["term"] / max(1e-12, float(out["term"].max()))
    out.attrs["estimated_score"] = float(est_score)
    return out


def build_provenance_text(
    *,
    run_dir: Path,
    command: list[str] | None,
    used: dict,
    run_params_data: dict | None,
    preset_name: str | None,
    preset_match: bool | None,
) -> str:
    lines: list[str] = []
    lines.append(f"run_dir={run_dir}")
    if run_params_data and isinstance(run_params_data, dict):
        ts = run_params_data.get("timestamp_utc")
        if ts:
            lines.append(f"timestamp_utc={ts}")
        input_path = run_params_data.get("input_path")
        if input_path:
            lines.append(f"input={input_path}")
    lines.append(f"ui_preset_selected={preset_name or 'unknown'}")
    lines.append(f"ui_preset_match={preset_match}")

    if used:
        lines.append(f"resolved_pos_thresh_m={used.get('pos_thresh_m')}")
        lines.append(f"resolved_pos_thresh_spec={used.get('pos_thresh_spec')}")
        lines.append(f"resolved_min_density={used.get('min_density')}")
        lines.append(f"resolved_min_density_spec={used.get('min_density_spec')}")
        lines.append(f"resolved_dbscan_eps_m={used.get('dbscan_eps_m')}")
        lines.append(f"resolved_dbscan_min_samples={used.get('dbscan_min_samples')}")
        lines.append(f"resolved_candidates_kept={used.get('candidates_kept')}")
        lines.append(f"resolved_clusters_found={used.get('clusters_found')}")
        lines.append(f"resolved_clusters_noise={used.get('clusters_noise')}")
        lines.append(f"resolved_dropped_edge={used.get('dropped_edge')}")
        lines.append(f"resolved_dropped_density={used.get('dropped_density')}")
        lines.append(f"resolved_dropped_post={used.get('dropped_post')}")
        lines.append(f"resolved_dropped_spacing={used.get('dropped_spacing')}")

    if run_params_data and isinstance(run_params_data, dict):
        params = run_params_data.get("params")
        if isinstance(params, dict):
            for k in sorted(params.keys()):
                lines.append(f"param.{k}={params[k]}")

    if command:
        lines.append("command=" + " ".join(command))

    return "\n".join(lines).strip() + "\n"

