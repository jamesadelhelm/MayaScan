import json
import os
import struct
import time

import pytest

from mayascan import threedep
from mayascan.cli import build_parser, main
from mayascan.threedep import (
    AreaRequest,
    BBox,
    EmptyDownload,
    choose_dataset,
    dataset_year,
    download_name,
    ept_pipeline,
    find_datasets,
    las_point_count,
)

EFFIGY = BBox(-91.192, 43.088, -91.177, 43.097)


def square(min_lon, min_lat, max_lon, max_lat):
    ring = [[min_lon, min_lat], [max_lon, min_lat], [max_lon, max_lat], [min_lon, max_lat], [min_lon, min_lat]]
    return {"type": "MultiPolygon", "coordinates": [[ring]]}


def feature(name, geometry, count=10**9):
    return {
        "type": "Feature",
        "geometry": geometry,
        "properties": {"name": name, "count": count, "url": f"https://example.test/{name}/ept.json"},
    }


INDEX = {
    "features": [
        feature("IA_Old_2010", square(-92, 43, -91, 44)),
        feature("IA_New_2019", square(-92, 43, -91, 44)),
        feature("WI_Partial_D21", square(-91.185, 43.0, -90, 44)),
        feature("Far_Away_2020", square(-80, 30, -79, 31)),
    ]
}


def test_bbox_parse_and_validate():
    assert BBox.parse(" -91.19, 43.08 ,-91.17,43.09") == BBox(-91.19, 43.08, -91.17, 43.09)
    for bad in ["1,2,3", "a,b,c,d", "-91,43,-92,44", "0,95,1,96"]:
        with pytest.raises(ValueError):
            BBox.parse(bad)


def test_bbox_area_is_geodesic():
    # 0.015° x 0.009° at 43°N is about 1.22 km².
    assert EFFIGY.area_km2 == pytest.approx(1.22, abs=0.01)


@pytest.mark.parametrize(
    ("name", "year"),
    [("IA_Eastern_3_2019", 2019), ("USGS_LPC_IL_MadisonCo_2014_LAS_2016", 2016), ("IL_10CoNRCS_3_D23", 2023),
     ("IA_FullState", None)],
)
def test_dataset_year(name, year):
    assert dataset_year(name) == year


def test_find_datasets_ranks_full_coverage_then_newest():
    found = find_datasets(EFFIGY, INDEX)
    assert [d.name for d in found] == ["IA_New_2019", "IA_Old_2010", "WI_Partial_D21"]
    assert found[0].coverage == pytest.approx(1.0)
    assert 0.0 < found[2].coverage < 1.0


def test_choose_dataset_by_name_and_errors():
    assert choose_dataset(EFFIGY, INDEX, "IA_Old_2010").name == "IA_Old_2010"
    with pytest.raises(RuntimeError, match="does not overlap"):
        choose_dataset(EFFIGY, INDEX, "Far_Away_2020")
    with pytest.raises(RuntimeError, match="No USGS 3DEP"):
        choose_dataset(BBox(2.3, 48.8, 2.31, 48.81), INDEX)


def test_ept_pipeline_streams_ground_points_into_utm(tmp_path):
    ds = find_datasets(EFFIGY, INDEX)[0]
    stages = ept_pipeline(EFFIGY, ds, tmp_path / "out.laz", 32615)["pipeline"]
    assert stages[0]["type"] == "readers.ept" and stages[0]["filename"] == ds.url
    assert stages[0]["bounds"].startswith("([-1015")  # web mercator metres, not degrees
    assert stages[1]["limits"] == "Classification[2:2]"
    assert stages[-1]["a_srs"] == "EPSG:32615"
    all_classes = ept_pipeline(EFFIGY, ds, tmp_path / "out.laz", 32615, ground_only=False)["pipeline"]
    noise = [st["limits"] for st in all_classes if st["type"] == "filters.range"]
    # One negated range per stage: in one filters.range, "![7:7],![18:18]" is ORed and keeps every point.
    assert noise == ["Classification![7:7]", "Classification![18:18]"]


def test_download_name_is_stable_and_filesystem_safe():
    ds = find_datasets(EFFIGY, INDEX)[0]
    name = download_name(EFFIGY, ds, True)
    assert name == download_name(EFFIGY, ds, True)
    assert name != download_name(EFFIGY, ds, False)
    assert "-" not in name.replace("IA_New_2019", "") and "/" not in name


def test_load_index_uses_fresh_cache_without_network(tmp_path, monkeypatch):
    (tmp_path / "3dep_resources.geojson").write_text(json.dumps(INDEX), encoding="utf-8")

    def no_network(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(threedep.urllib.request, "urlopen", no_network)
    assert threedep.load_index(tmp_path) == INDEX


def test_load_index_falls_back_to_stale_cache_when_offline(tmp_path, monkeypatch):
    path = tmp_path / "3dep_resources.geojson"
    path.write_text(json.dumps(INDEX), encoding="utf-8")
    old = time.time() - 400 * 24 * 3600
    os.utime(path, (old, old))

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(threedep.urllib.request, "urlopen", offline)
    assert threedep.load_index(tmp_path) == INDEX
    path.unlink()
    with pytest.raises(RuntimeError, match="Could not download"):
        threedep.load_index(tmp_path)


def test_cli_lists_datasets(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("mayascan.cli.load_index", lambda cache_dir: INDEX)
    main(["--bbox", "-91.192,43.088,-91.177,43.097", "--list-datasets", "--cache-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "IA_New_2019" in out and "Default choice: IA_New_2019" in out and "Far_Away" not in out


@pytest.mark.parametrize(
    "argv",
    [
        ["--name", "x"],  # no source
        ["-i", "a.laz", "--bbox", "-91.19,43.08,-91.17,43.09", "--name", "x"],  # both sources
        ["--bbox", "-92,43,-91,44", "--name", "x"],  # too large
        ["--bbox", "-91.19,43.08,-91.17,43.09"],  # no name
        ["-i", "a.laz", "--name", "x", "--dataset", "IA_New_2019"],  # dataset without bbox
    ],
)
def test_cli_rejects_bad_source_options(argv):
    with pytest.raises(SystemExit):
        main(argv)


def test_cli_bbox_builds_area_request(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr("mayascan.cli.run_pipeline", lambda **kw: seen.update(kw))
    main(["--bbox", "-91.19,43.08,-91.17,43.09", "--name", "x", "--all-classes", "--cache-dir", str(tmp_path)])
    area = seen["area"]
    assert seen["input_path"] is None and seen["try_smrf"] is True
    assert area.bbox == BBox(-91.19, 43.08, -91.17, 43.09) and area.ground_only is False
    assert area.cache_dir == tmp_path


def test_negative_bbox_value_is_not_read_as_an_option():
    from mayascan.cli import _attach_bbox_values

    argv = ["--bbox", "-91.19,43.08,-91.17,43.09", "--name", "x", "-i", "-not-a-bbox"]
    assert _attach_bbox_values(argv) == ["--bbox=-91.19,43.08,-91.17,43.09", "--name", "x", "-i", "-not-a-bbox"]


def test_view_options_reach_params():
    from mayascan.cli import params_from_args

    params = params_from_args(build_parser().parse_args(["-i", "x.laz", "--no-views", "--view-radius-m", "20"]))
    assert params.terrain_views is False and params.view_radius_m == 20.0


def las_header(minor, legacy, count64=0):
    h = bytearray(375)
    h[:4] = b"LASF"
    h[24], h[25] = 1, minor
    struct.pack_into("<I", h, 107, legacy)
    struct.pack_into("<Q", h, 247, count64)
    return bytes(h)


def test_las_point_count_reads_the_header(tmp_path):
    f = tmp_path / "a.laz"
    f.write_bytes(las_header(2, 1234))
    assert las_point_count(f) == 1234
    f.write_bytes(las_header(4, 0, 5_000_000_000))
    assert las_point_count(f) == 5_000_000_000
    f.write_bytes(las_header(4, 0, 0))  # what an empty PDAL download looks like
    assert las_point_count(f) == 0
    f.write_bytes(b"not a las file")
    assert las_point_count(f) == 0
    assert las_point_count(tmp_path / "missing.laz") == 0


def test_empty_cached_download_is_fetched_again(tmp_path, monkeypatch):
    ds = find_datasets(EFFIGY, INDEX)[0]
    out = tmp_path / "x.laz"
    out.write_bytes(las_header(4, 0, 0))

    def fake_pdal(cmd):
        partial = tmp_path / "x.partial.laz"
        partial.write_bytes(las_header(4, 0, 0))

    monkeypatch.setattr(threedep, "run_cmd", fake_pdal)
    with pytest.raises(EmptyDownload):
        threedep.fetch_point_cloud(EFFIGY, ds, out)
    assert not out.exists() and not (tmp_path / "x.partial.laz").exists()


def test_area_request_falls_back_when_a_dataset_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(threedep, "load_index", lambda cache_dir: INDEX)
    tried = []

    def fake_fetch(bbox, dataset, path, ground_only=True, epsg=None):
        tried.append(dataset.name)
        if dataset.name == "IA_New_2019":
            raise EmptyDownload("empty")
        return path

    monkeypatch.setattr(threedep, "fetch_point_cloud", fake_fetch)
    path, meta = AreaRequest(EFFIGY, cache_dir=tmp_path).fetch()
    assert tried == ["IA_New_2019", "IA_Old_2010"]
    assert meta["dataset"] == "IA_Old_2010" and "IA_Old_2010" in path.name

    tried.clear()
    with pytest.raises(RuntimeError, match="No points found"):
        AreaRequest(EFFIGY, dataset="IA_New_2019", cache_dir=tmp_path).fetch()
    assert tried == ["IA_New_2019"]  # a named dataset is never swapped


def test_download_name_records_a_non_default_crs():
    ds = find_datasets(EFFIGY, INDEX)[0]
    assert download_name(EFFIGY, ds, True, 32615) == download_name(EFFIGY, ds, True)  # zone 15 is the default here
    assert download_name(EFFIGY, ds, True, 32616).endswith("__ground__epsg32616.laz")


def test_area_request_prefers_the_survey_dataset_where_it_covers(tmp_path, monkeypatch):
    monkeypatch.setattr(threedep, "load_index", lambda cache_dir: INDEX)
    used = []
    monkeypatch.setattr(
        threedep, "fetch_point_cloud", lambda bbox, dataset, path, ground_only=True, epsg=None: used.append((dataset.name, epsg))
    )
    inside_both = BBox(-91.18, 43.08, -91.17, 43.09)  # WI_Partial_D21 is newer and would win
    AreaRequest(inside_both, cache_dir=tmp_path, epsg=32615, prefer="IA_New_2019").fetch()
    AreaRequest(inside_both, cache_dir=tmp_path).fetch()
    mostly_iowa = BBox(-91.195, 43.08, -91.183, 43.09)  # WI_Partial_D21 covers 17% of it: preference ignored
    AreaRequest(mostly_iowa, cache_dir=tmp_path, prefer="WI_Partial_D21").fetch()
    assert used == [("IA_New_2019", 32615), ("WI_Partial_D21", None), ("IA_New_2019", None)]


def test_cli_surveys_large_boxes_in_tiles(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr("mayascan.cli.run_survey", lambda **kw: seen.update(kw))
    monkeypatch.setattr("mayascan.cli.run_pipeline", lambda **kw: seen.update(single=True))
    main(["--bbox", "-91.30,43.00,-91.20,43.06", "--name", "big", "--max-area-km2", "60", "--cache-dir", str(tmp_path)])
    assert "single" not in seen and seen["tile_m"] == 2000.0 and seen["ground_only"] is True
    seen.clear()
    main(["--bbox", "-91.19,43.08,-91.17,43.09", "--name", "small", "--tile-km", "0.5", "--cache-dir", str(tmp_path)])
    assert seen["tile_m"] == 500.0
    seen.clear()
    main(["--bbox", "-91.19,43.08,-91.17,43.09", "--name", "small", "--cache-dir", str(tmp_path)])
    assert seen == {"single": True}
    with pytest.raises(SystemExit):
        main(["--bbox", "-91.19,43.08,-91.17,43.09", "--name", "s", "--tile-km", "1", "--validate-against", "x.csv"])


def test_3dep_provenance_names_its_licence():
    from mayascan.threedep import THREEDEP_LICENCE, BBox, Dataset, source_metadata

    meta = source_metadata(BBox(-91.19, 43.09, -91.18, 43.10), Dataset("IA_X_2019", "u", 1, 2019, 1.0, 8.0), True)
    assert meta["licence"] == THREEDEP_LICENCE and "public domain" in THREEDEP_LICENCE
