"""The QGIS plugin's command building and log following (the parts that do not need QGIS).

The plugin itself was run headless in QGIS 3.40 and 4.4 through processing.run.
"""
import configparser
import importlib.util
import sys
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parent.parent / "qgis_plugin" / "mayascan_qgis"
spec = importlib.util.spec_from_file_location("mayascan_qgis_command", PLUGIN / "command.py")
command = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = command
spec.loader.exec_module(command)


def test_command_for_a_dtm_and_for_an_area():
    s = command.Settings(min_height_m=0.4, dome_fit=6, min_retention=0.3)
    cmd = command.build_command("/x/mayascan", "site_a", "/runs", s, input_path="/d/dtm.tif", input_crs="EPSG:32616")
    assert cmd[:5] == ["/x/mayascan", "-i", "/d/dtm.tif", "--input-crs", "EPSG:32616"]
    assert cmd[cmd.index("--mound-min-prominence") + 1] == "0.4"
    assert cmd[cmd.index("--mound-min-retention") + 1] == "0.3"
    assert "--no-html" in cmd and "--rank-by-shape" not in cmd and "--rank-by-height" not in cmd and "--overwrite" in cmd
    assert "--try-smrf" not in cmd
    laz = command.build_command("mayascan", "a", "/runs", s, input_path="/d/points.laz", try_smrf=True)
    assert laz[:4] == ["mayascan", "-i", "/d/points.laz", "--try-smrf"]
    area = command.build_command("mayascan", "a", "/runs", command.Settings(rank_by_shape=True, rank_by_height=True, html_report=True),
                                 bbox=(-91.2, 43.0, -91.1, 43.1), max_area_km2=25)
    assert area[1:3] == ["--bbox", "-91.200000,43.000000,-91.100000,43.100000"]
    assert area[area.index("--max-area-km2") + 1] == "25" and "--rank-by-shape" in area and "--no-html" not in area
    assert "--rank-by-height" in area
    with pytest.raises(ValueError):
        command.build_command("mayascan", "a", "/runs", s)


def test_run_names_are_safe_folder_names():
    assert command.run_name("My site / north") == "My_site_north"
    assert command.run_name("", "Centro DEM.v1").startswith("Centro_DEM.v1_")
    assert command.run_name("../..", "x").startswith("x_")


def test_progress_follows_pipeline_steps_and_survey_tiles():
    p = command.progress("2026-12-10 | INFO | Step 2: Detecting candidate structures", 0.0)
    assert 20 < p < 30
    assert command.progress("unrelated line", p) == p
    assert command.progress("INFO | Tile r0c1 done (3 of 6): ok", p) == pytest.approx(47.5)
    assert command.progress("Step 1: Building multi-scale LRM", 80.0) == 80.0  # never goes back


def test_finds_the_command_from_the_setting_or_the_environment(tmp_path, monkeypatch):
    exe = tmp_path / "mayascan"
    exe.write_text("#!/bin/sh\n")
    assert command.find_executable(str(exe)) == str(exe)
    monkeypatch.setenv(command.ENV_VAR, str(exe))
    assert command.find_executable(None) == str(exe)
    monkeypatch.delenv(command.ENV_VAR)
    monkeypatch.setattr(command.shutil, "which", lambda name: None)
    monkeypatch.setattr(command, "_candidates_for_executable", lambda: [tmp_path / "missing"])
    assert command.find_executable(str(tmp_path / "nope")) is None


def test_outputs_and_metadata(tmp_path):
    run = tmp_path / "site_a"
    run.mkdir()
    (run / "candidates.csv").write_text("cand_id,score\n1,2\n2,1\n")
    out = command.RunOutputs(run)
    assert out.candidate_count() == 2 and out.layer_definition.name == "site_a.qlr"
    assert out.candidates.endswith("candidates.gpkg|layername=candidates")
    meta = configparser.ConfigParser()
    meta.read(PLUGIN / "metadata.txt")
    general = meta["general"]
    assert general["supportsQt6"] == "True" and general["hasProcessingProvider"] == "yes"
    assert (PLUGIN / general["icon"]).is_file()
