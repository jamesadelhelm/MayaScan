import pandas as pd

from mayascan.presets import PRESET_VALUES
from webapp.input_checks import parse_consensus_percentiles_csv, validate_auto_or_numeric
from webapp.log_parsing import parse_values_used
from webapp.quality import assess_run_quality, quality_action_hints


def test_empty_run_needs_tuning_and_gets_hints():
    quality = assess_run_quality({"candidates_kept": 0, "clusters_found": 0}, pd.DataFrame())
    assert quality["needs_tuning"]
    assert quality_action_hints(quality, {})


def test_quality_label_does_not_claim_signal():
    df = pd.DataFrame({"score": [5.0, 3.0, 2.0] * 10, "cluster_id": [1] * 30})
    quality = assess_run_quality({"candidates_kept": 30, "clusters_found": 1, "clusters_noise": 0}, df)
    assert "signal" not in quality["label"].lower()


def test_parse_values_from_log():
    log = "Kept candidates after density + post-filters: 12\nDBSCAN eps auto-chosen: 236.7 m (min_samples=4)\n"
    used = parse_values_used(log)
    assert used["dbscan_min_samples"] == 4


def test_input_validation():
    assert validate_auto_or_numeric("auto:p96", field_name="x", min_value=0.0)[0]
    assert not validate_auto_or_numeric("auto:p999", field_name="x", min_value=0.0)[0]
    assert parse_consensus_percentiles_csv("95,96")[0] == [95.0, 96.0]
    assert parse_consensus_percentiles_csv("abc")[1]


def test_preset_thresholds_are_valid_inputs():
    for values in PRESET_VALUES.values():
        assert validate_auto_or_numeric(str(values["cfg_pos_thresh"]), field_name="x", min_value=0.0)[0]
        assert parse_consensus_percentiles_csv(str(values["cfg_consensus_percentiles"]))[1] is None


def test_run_picker_lists_survey_runs_and_hides_cache_folders(tmp_path):
    import json

    from webapp.runs import list_existing_runs, resolve_source_args, summarize_run_option

    (tmp_path / ".mayascan_cache").mkdir()
    folder_run, box_run, nl_run = tmp_path / "delivery", tmp_path / "big_box", tmp_path / "veluwe"
    for run, extra in ((folder_run, {"input_folder": "/data/belize_tiles"}),
                       (box_run, {"bbox_wgs84": [-91.2, 43.08, -91.16, 43.12], "bbox_area_km2": 14.5}),
                       (nl_run, {"source": {"source": "ahn", "licence": "CC0"}, "envelope_area_km2": 12.0})):
        run.mkdir()
        (run / "run_params.json").write_text(json.dumps({"kind": "survey", "candidate_count": 136, **extra}))
    assert set(list_existing_runs(tmp_path)) == {"delivery", "big_box", "veluwe"}
    assert summarize_run_option(folder_run).endswith("cands: 136 | survey of belize_tiles/")
    assert summarize_run_option(box_run).endswith("cands: 136 | 3DEP survey, 14.5 km²")
    assert summarize_run_option(nl_run).endswith("cands: 136 | AHN survey, 12.0 km²")

    from webapp.config import MODE_3DEP, MODE_LOCAL

    small = resolve_source_args(MODE_3DEP, None, "", "-91.188,43.090,-91.179,43.096")
    assert len(small) == 2 and small[0] == "--bbox"  # under 10 km²: the CLI's default limit applies
    big = resolve_source_args(MODE_3DEP, None, "", "-91.20,43.08,-91.16,43.12")
    assert big[2] == "--max-area-km2" and float(big[3]) > 14.0
    assert resolve_source_args(MODE_LOCAL, None, str(tmp_path / "delivery")) == ["-i", str(folder_run)]
