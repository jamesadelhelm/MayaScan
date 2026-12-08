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
