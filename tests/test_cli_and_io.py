import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from pyproj import CRS

from mayascan.argtypes import arg_positive_float, ensure_path_within, parse_auto_percentile, sanitize_run_name
from mayascan.cli import _OVERRIDES, build_parser, params_from_args
from mayascan.exports import write_csv, write_geojson, write_kml
from mayascan.geo import _utm_epsg_from_lonlat, project_points_to_meters
from mayascan.params import Params
from mayascan.presets import PRESET_VALUES
from tests.test_validation import make_candidate


def test_parse_auto_percentile():
    values = np.array([-5.0, 1, 2, 3, 4, 5, np.nan])
    assert parse_auto_percentile("auto:p50", values) == 3.0
    assert parse_auto_percentile("0.35", values) == 0.35
    with pytest.raises(ValueError):
        parse_auto_percentile("auto:p101", values)


@pytest.mark.parametrize("bad", ["-1", "0", "abc", "nan", "inf"])
def test_positive_float_arg_rejects(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        arg_positive_float(bad)


def test_run_name_cannot_escape_runs_dir(tmp_path):
    name = sanitize_run_name("../../etc/passwd")
    assert "/" not in name
    with pytest.raises((ValueError, RuntimeError)):
        ensure_path_within(tmp_path / "runs", tmp_path / "elsewhere")


@pytest.mark.parametrize(
    ("lon", "lat", "epsg"), [(-89.0, 17.0, 32616), (-91.2, 43.1, 32615), (151.2, -33.9, 32756)]
)
def test_utm_zone_selection(lon, lat, epsg):
    assert _utm_epsg_from_lonlat(lon, lat) == epsg


def test_geographic_points_are_projected_to_metres():
    xs, ys, crs = project_points_to_meters(
        CRS.from_epsg(4326), np.array([-89.0, -89.0]), np.array([17.0, 17.001])
    )
    assert crs.to_epsg() == 32616
    assert np.hypot(np.diff(xs), np.diff(ys))[0] == pytest.approx(110.6, abs=0.5)


def test_exports_are_well_formed(tmp_path):
    cands = [make_candidate(1, score=2.0), make_candidate(2, score=1.0, lat=17.001)]

    write_geojson(cands, tmp_path / "c.geojson")
    gj = json.loads((tmp_path / "c.geojson").read_text())
    assert gj["type"] == "FeatureCollection"
    assert gj["features"][0]["geometry"]["coordinates"] == [-89.0, 17.0]

    write_kml(cands, tmp_path / "c.kml", label_top_n=2)
    assert ET.parse(tmp_path / "c.kml").getroot().tag.endswith("kml")

    write_csv(cands, tmp_path / "c.csv")
    assert len((tmp_path / "c.csv").read_text().splitlines()) == 3


def test_presets_share_the_same_keys():
    keys = {frozenset(v) for v in PRESET_VALUES.values()}
    assert len(keys) == 1


def test_streamlit_app_starts_without_exceptions():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = Path(__file__).resolve().parent.parent / "app.py"
    result = testing.AppTest.from_file(str(app), default_timeout=120).run()
    assert not result.exception


def test_cli_overrides_map_to_real_options_and_params():
    args = build_parser().parse_args(["-i", "x.laz", "--name", "n"])
    params = params_from_args(args)
    assert params == Params()
    for dest, field in _OVERRIDES.items():
        assert hasattr(args, dest), dest
        assert hasattr(params, field), field


def test_cli_values_reach_params():
    args = build_parser().parse_args(
        ["-i", "x.laz", "--name", "n", "--min-peak", "0", "--cluster-eps", "80", "--no-consensus",
         "--consensus-percentiles", "90,91", "--detect-depressions", "--no-html"]
    )
    params = params_from_args(args)
    assert params.min_peak_relief_m == 0.0
    assert (params.cluster_eps_mode, params.cluster_eps_m) == ("fixed", 80.0)
    assert params.consensus_percentiles == (90.0, 91.0)
    assert not params.consensus_enabled and params.detect_depressions and not params.html_report
    assert not params.mound_shape_ranking
    rank = build_parser().parse_args(["-i", "x.laz", "--name", "n", "--rank-by-shape"])
    assert params_from_args(rank).mound_shape_ranking
    assert params.mound_ridge_demotion  # humps on longer ridges rank lower by default
    height = build_parser().parse_args(["-i", "x.laz", "--name", "n", "--rank-by-height"])
    assert not params_from_args(height).mound_ridge_demotion
    assert not params_from_args(height).mound_steep_demotion
    assert not params_from_args(height).mound_likeness_ranking
    assert params.dtm_sparse_fill
    dense = build_parser().parse_args(["-i", "x.laz", "--name", "n", "--no-sparse-fill"])
    assert not params_from_args(dense).dtm_sparse_fill


@pytest.mark.needs_pdal_check
def test_cli_explains_how_to_install_pdal(monkeypatch, capsys):
    from mayascan import __version__, cli

    monkeypatch.setattr(cli, "pdal_available", lambda: False)
    with pytest.raises(SystemExit):
        cli.main(["-i", "data/lidar/sample.laz", "--name", "x"])
    assert "conda install -c conda-forge pdal" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert __version__ in capsys.readouterr().out


def test_a_resolution_other_than_1_m_comes_with_a_note():
    from mayascan.cli import resolution_note

    assert resolution_note(1.0) is None
    assert "tuned on 1 m" in resolution_note(0.5) and "0.5" in resolution_note(0.5)
