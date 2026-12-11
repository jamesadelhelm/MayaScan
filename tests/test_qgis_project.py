"""The QGIS project: checked structurally here; it was also loaded and rendered in QGIS 4.4 and 3.40."""
from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS
from rasterio.transform import from_origin

from mayascan.answer_key import AnswerKey
from mayascan.gpkg import Layer, write_gpkg
from mayascan.qgis_project import main, project_path, try_write_qgis_project, write_qgis_project
from webapp.runs import zip_run_dir

UTM = CRS.from_epsg(32616)


def _tif(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0], count=1,
                       dtype="float32", crs=UTM.to_wkt(), transform=from_origin(245000, 2143200, 1, 1),
                       nodata=np.nan) as dst:
        dst.write(data.astype("float32"), 1)


def _run(tmp_path: Path) -> Path:
    run = tmp_path / "runs" / "site_a"
    rng = np.random.default_rng(0)
    _tif(run / "dtm.tif", 120 + rng.normal(0, 0.2, (200, 200)))
    _tif(run / "lrm.tif", rng.normal(0.1, 0.2, (200, 200)))
    _tif(run / "views" / "hillshade_multi.tif", rng.uniform(0.4, 0.6, (200, 200)))
    _tif(run / "views" / "sky_view_factor.tif", rng.uniform(0.9, 1.0, (200, 200)))
    pt = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [-89.42, 19.37]},
          "properties": {"cand_id": 1, "score": 1.2, "feature_type": "mound"}}
    poly = {"type": "Feature", "properties": {"cand_id": 1},
            "geometry": {"type": "Polygon", "coordinates": [[[-89.42, 19.37], [-89.419, 19.37], [-89.419, 19.371],
                                                             [-89.42, 19.37]]]}}
    write_gpkg(run / "candidates.gpkg", [Layer("candidates", "Point", [pt]), Layer("candidate_footprints", "Polygon", [poly])])
    return run


def _layers(root: ET.Element) -> dict:
    return {ml.findtext("layername"): ml for ml in root.iter("maplayer")}


def test_project_layers_paths_and_crs(tmp_path):
    run = _run(tmp_path)
    out = write_qgis_project(run)
    assert out == project_path(run) == run / "site_a.qgs"
    root = ET.parse(out).getroot()

    # QGIS ignores <projectCrs> without this flag, and expects no <srs> wrapper there
    assert root.findtext("properties/SpatialRefSys/ProjectionsEnabled") == "1"
    assert root.findtext("properties/Paths/Absolute") == "false"
    assert CRS.from_wkt(root.findtext("projectCrs/spatialrefsys/wkt")).equals(UTM)
    dve = root.find("ProjectViewSettings/DefaultViewExtent")
    assert [float(dve.get(k)) for k in ("xmin", "ymin", "xmax", "ymax")] == [245000, 2143000, 245200, 2143200]

    layers = _layers(root)
    assert set(layers) == {"Elevation (DTM)", "Sky-view factor", "Hillshade (16 directions)", "Local relief",
                           "Candidate footprints", "Candidates"}
    for ml in layers.values():  # every source is relative and exists
        src = ml.findtext("datasource").split("|")[0]
        assert src.startswith("./") and (run / src).is_file(), src
    tree_ids = {n.get("id") for n in root.iter("layer-tree-layer")}
    assert tree_ids == {ml.findtext("id") for ml in layers.values()}
    visible = {n.get("name") for n in root.iter("layer-tree-layer") if n.get("checked") == "Qt::Checked"}
    assert visible == {"Hillshade (16 directions)", "Local relief", "Candidates"}

    relief = layers["Local relief"].find("pipe/rasterrenderer")
    lo, hi = float(relief.get("classificationMin")), float(relief.get("classificationMax"))
    assert lo == -hi and hi >= 0.3  # symmetric, so zero relief is white
    cands = layers["Candidates"]
    assert cands.get("labelsEnabled") == "1" and cands.find("renderer-v2").get("type") == "RuleRenderer"
    assert "Answer key" not in out.read_text()

    # the same layers as a layer definition, to add the run to an open project
    qlr = ET.parse(run / "site_a.qlr").getroot()
    assert qlr.tag == "qlr"
    (run_group,) = qlr.findall("layer-tree-group/layer-tree-group")
    assert run_group.get("name") == "MayaScan: site_a"
    assert {g.get("name") for g in run_group.findall("layer-tree-group")} == {"Terrain", "Candidates and answer key"}
    assert {ml.findtext("id") for ml in qlr.iter("maplayer")} == tree_ids


def test_point_density_layer_shows_thin_ground_only(tmp_path):
    run = _run(tmp_path)
    _tif(run / "point_density.tif", np.full((200, 200), 3.0))
    layers = _layers(ET.parse(write_qgis_project(run)).getroot())
    ml = layers["Ground points per m² (thin data in red)"]
    assert ml.findtext("datasource") == "./point_density.tif"
    rr = ml.find("pipe/rasterrenderer")
    assert (float(rr.get("classificationMin")), float(rr.get("classificationMax"))) == (0.0, 2.0)  # fixed, not stretched
    items = rr.findall("rastershader/colorrampshader/item")
    assert items[0].get("alpha") == "255" and items[-1].get("alpha") == "0"  # red when thin, clear from 2 per m²
    visible = {n.get("name") for n in ET.parse(run / "site_a.qgs").getroot().iter("layer-tree-layer")
               if n.get("checked") == "Qt::Checked"}
    assert "Ground points per m² (thin data in red)" not in visible


def test_answer_key_layers_and_zip(tmp_path):
    run = _run(tmp_path)
    key = AnswerKey(UTM, 100.0)
    key.add(245050, 2143150, "mound", "certain")
    key.mark_reviewed(245000, 2143100)
    key_path = run.parent / "answer_keys" / "site_a.geojson"
    key.save(key_path)

    root = ET.parse(write_qgis_project(run)).getroot()  # the default key is found
    layers = _layers(root)
    assert layers["Answer key: structures"].findtext("datasource") == "../answer_keys/site_a.geojson|geometrytype=Point"
    assert layers["Answer key: reviewed cells"].findtext("datasource").endswith("|geometrytype=Polygon")

    zipped = zip_run_dir(run, tmp_path / "site_a.zip")
    names = set(zipfile.ZipFile(zipped).namelist())
    assert {"site_a/site_a.qgs", "answer_keys/site_a.geojson", "site_a/views/hillshade_multi.tif"} <= names

    other = run.parent / "answer_keys" / "whole_valley.geojson"  # a key named for the area, not the run
    key.save(other)
    write_qgis_project(run, other)
    names = set(zipfile.ZipFile(zip_run_dir(run, tmp_path / "site_a.zip")).namelist())
    assert "answer_keys/whole_valley.geojson" in names and "answer_keys/site_a.geojson" not in names


def test_cli_and_failure_is_not_fatal(tmp_path, capsys, caplog):
    run = _run(tmp_path)
    assert main([str(run)]) == 0 and capsys.readouterr().out.strip().endswith("site_a.qgs")
    empty = tmp_path / "runs" / "empty"
    empty.mkdir()
    assert main([str(empty)]) == 2
    with caplog.at_level(logging.WARNING):
        assert try_write_qgis_project(empty, logging.getLogger("t")) is None
    assert "Could not write the QGIS project" in caplog.text


def test_candidates_can_be_reviewed_in_qgis(tmp_path):
    import sqlite3

    from mayascan.review import read_verdicts, set_verdict

    run = _run(tmp_path)  # a GeoPackage without review columns, as runs before 0.5 wrote it
    cands = _layers(ET.parse(write_qgis_project(run)).getroot())["Candidates"]
    cols = {r[1] for r in sqlite3.connect(run / "candidates.gpkg").execute('PRAGMA table_info("candidates")')}
    assert {"verdict", "verdict_note", "reviewed_utc"} <= cols  # added, so the styling's expressions work
    field = cands.find("fieldConfiguration/field[@name='verdict']")
    assert field.find("editWidget").get("type") == "ValueMap"
    values = [o.get("value") for o in field.iter("Option") if o.get("type") == "QString"]
    assert values[1:] == ["mound", "not_mound", "unsure"]
    rules = {r.get("label"): r.get("filter") for r in cands.iter("rule")}
    assert "Reviewed: mound" in rules and "Reviewed: not a mound" in rules
    assert all("NOT IN ('mound', 'not_mound', 'unsure')" in rules[k] for k in ("Depression", "Mound"))
    set_verdict(run / "candidates.gpkg", 1, "mound")
    write_qgis_project(run)  # rebuilding keeps verdicts
    assert read_verdicts(run / "candidates.gpkg")[1].verdict == "mound"
