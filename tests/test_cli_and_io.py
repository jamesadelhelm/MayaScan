import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from pyproj import CRS

import maya_scan as ms
from presets import PRESET_VALUES
from tests.test_validation import make_candidate


def test_parse_auto_percentile():
    values = np.array([-5.0, 1, 2, 3, 4, 5, np.nan])
    assert ms.parse_auto_percentile("auto:p50", values) == 3.0
    assert ms.parse_auto_percentile("0.35", values) == 0.35
    with pytest.raises(ValueError):
        ms.parse_auto_percentile("auto:p101", values)


@pytest.mark.parametrize("bad", ["-1", "0", "abc", "nan", "inf"])
def test_positive_float_arg_rejects(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        ms._arg_positive_float(bad)


def test_run_name_cannot_escape_runs_dir(tmp_path):
    name = ms.sanitize_run_name("../../etc/passwd")
    assert "/" not in name
    with pytest.raises((ValueError, RuntimeError)):
        ms.ensure_path_within(tmp_path / "runs", tmp_path / "elsewhere")


@pytest.mark.parametrize(
    ("lon", "lat", "epsg"), [(-89.0, 17.0, 32616), (-91.2, 43.1, 32615), (151.2, -33.9, 32756)]
)
def test_utm_zone_selection(lon, lat, epsg):
    assert ms._utm_epsg_from_lonlat(lon, lat) == epsg


def test_geographic_points_are_projected_to_metres():
    xs, ys, crs = ms.project_points_to_meters(
        CRS.from_epsg(4326), np.array([-89.0, -89.0]), np.array([17.0, 17.001])
    )
    assert crs.to_epsg() == 32616
    assert np.hypot(np.diff(xs), np.diff(ys))[0] == pytest.approx(110.6, abs=0.5)


def test_exports_are_well_formed(tmp_path):
    cands = [make_candidate(1, score=2.0), make_candidate(2, score=1.0, lat=17.001)]

    ms.write_geojson(cands, tmp_path / "c.geojson")
    gj = json.loads((tmp_path / "c.geojson").read_text())
    assert gj["type"] == "FeatureCollection"
    assert gj["features"][0]["geometry"]["coordinates"] == [-89.0, 17.0]

    ms.write_kml(cands, tmp_path / "c.kml", label_top_n=2)
    assert ET.parse(tmp_path / "c.kml").getroot().tag.endswith("kml")

    ms.write_csv(cands, tmp_path / "c.csv")
    assert len((tmp_path / "c.csv").read_text().splitlines()) == 3


def test_presets_share_the_same_keys():
    keys = {frozenset(v) for v in PRESET_VALUES.values()}
    assert len(keys) == 1


def test_streamlit_app_starts_without_exceptions():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = Path(__file__).resolve().parent.parent / "app.py"
    result = testing.AppTest.from_file(str(app), default_timeout=120).run()
    assert not result.exception
