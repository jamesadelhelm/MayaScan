"""Answer keys: editing, files, review order and scoring."""
import csv
import json

import numpy as np
import pytest
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import from_origin

from mayascan.answer_key import AnswerKey, cells_with_data, main, score, score_run

UTM = CRS.from_epsg(32616)
X0, Y1 = 244000.0, 2144000.0  # north-west corner of a 300 m test raster, on 100 m cell lines


def raster(valid_fraction_rows=300):
    valid = np.zeros((300, 300), dtype=bool)
    valid[:valid_fraction_rows] = True
    return valid, from_origin(X0, Y1, 1.0, 1.0)


def test_edit_save_and_load_round_trip(tmp_path):
    key = AnswerKey(UTM)
    a = key.add(X0 + 10.5, Y1 - 20.25, "platform", "probable", seen_candidates=True)
    key.add(X0 + 150, Y1 - 150)
    key.mark_reviewed(X0, Y1 - 100)
    assert key.remove_near(X0 + 151, Y1 - 151, radius_m=3) is not None
    assert key.remove_near(X0 + 500, Y1 - 500, radius_m=3) is None
    path = tmp_path / "keys" / "area.geojson"
    key.save(path)
    doc = json.loads(path.read_text())
    assert {f["properties"]["kind"] for f in doc["features"]} == {"structure", "reviewed_cell"}
    lon, lat = doc["features"][0]["geometry"]["coordinates"]
    assert Transformer.from_crs(4326, UTM, always_xy=True).transform(lon, lat) == pytest.approx((a.x, a.y), abs=0.01)
    back = AnswerKey.load(path)
    assert back.crs.to_epsg() == 32616 and back.cell_m == 100
    (s,) = back.structures
    assert (s.x, s.y, s.type, s.certainty, s.seen_candidates, s.id) == (a.x, a.y, "platform", "probable", True, a.id)
    assert back.is_reviewed(X0, Y1 - 100) and not back.is_reviewed(X0 + 100, Y1 - 100)
    with pytest.raises(ValueError):
        key.add(0, 0, "pyramid")


def test_structures_edited_in_a_gis_are_read_from_their_geometry(tmp_path):
    key = AnswerKey(UTM)
    key.add(X0 + 50, Y1 - 50)
    doc = key.to_geojson()
    del doc["features"][0]["properties"]["x"], doc["features"][0]["properties"]["y"]
    (tmp_path / "k.geojson").write_text(json.dumps(doc))
    (s,) = AnswerKey.load(tmp_path / "k.geojson").structures
    assert (s.x, s.y) == pytest.approx((X0 + 50, Y1 - 50), abs=0.01)


def test_review_order_is_fixed_and_skips_cells_without_data():
    valid, tr = raster(valid_fraction_rows=120)  # top 120 rows: the top row of cells, and 20% of the next
    cells = cells_with_data(valid, tr, 100.0)
    assert sorted(cells) == [(X0 + c, Y1 - 100) for c in (0, 100, 200)]
    assert cells == cells_with_data(valid, tr, 100.0)  # same order every session
    assert len(cells_with_data(valid, tr, 100.0, min_valid=0.1)) == 6


def test_score_counts_only_reviewed_cells_and_reports_chance():
    valid, tr = raster()
    key = AnswerKey(UTM)
    for cx, cy in ((X0, Y1 - 100), (X0 + 100, Y1 - 100)):
        key.mark_reviewed(cx, cy)
    key.add(X0 + 20, Y1 - 20)                         # found
    key.add(X0 + 60, Y1 - 60, seen_candidates=True)   # found, but marked after seeing candidates
    key.add(X0 + 150, Y1 - 50, "linear")              # missed
    key.add(X0 + 250, Y1 - 250)                       # outside the reviewed cells: ignored
    cands = [(X0 + 22, Y1 - 21), (X0 + 58, Y1 - 63), (X0 + 180, Y1 - 80), (X0 + 251, Y1 - 251)]
    s = score(key, cands, valid, tr, match_m=8.0)
    assert (s.structures, s.found, s.candidates, s.true_candidates) == (3, 2, 3, 2)
    assert (s.blind_structures, s.blind_found) == (2, 1)
    assert s.by_type == {"mound": (2, 2), "linear": (1, 0)}
    assert s.reviewed_km2 == pytest.approx(0.02)
    # three candidates cover at most 3 × π × 8² of the 20 000 m² reviewed
    assert 0 < s.recall_chance <= 3 * np.pi * 64 / 20000 * 1.05
    assert "| Recall: structures with a candidate nearby | 2/3 | 67% |" in s.as_markdown(8.0)


def test_score_run_from_a_run_folder_and_the_command(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    with rasterio.open(run / "dtm.tif", "w", driver="GTiff", width=300, height=300, count=1, dtype="float32",
                       crs="EPSG:32616", transform=from_origin(X0, Y1, 1.0, 1.0), nodata=-9999.0) as d:
        d.write(np.full((300, 300), 100.0, dtype="float32"), 1)
    to_ll = Transformer.from_crs(UTM, 4326, always_xy=True)
    with (run / "candidates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cand_id", "lon", "lat", "feature_type"])
        for i, (x, y, kind) in enumerate(((X0 + 20, Y1 - 20, "mound"), (X0 + 70, Y1 - 70, "depression")), start=1):
            w.writerow([i, *to_ll.transform(x, y), kind])
    key = AnswerKey(UTM)
    key.mark_reviewed(X0, Y1 - 100)
    key.add(X0 + 21, Y1 - 19)
    key.add(X0 + 70, Y1 - 70)  # only a depression candidate here: not a mound candidate
    key.save(tmp_path / "key.geojson")
    s = score_run(run, key)
    assert (s.structures, s.found, s.candidates, s.true_candidates) == (2, 1, 1, 1)
    main([str(run), str(tmp_path / "key.geojson")])
    assert "1/2" in capsys.readouterr().out
    other = AnswerKey(CRS.from_epsg(32615))
    with pytest.raises(ValueError, match="must match"):
        score_run(run, other)


def test_clicks_add_remove_and_stay_inside_the_cell(tmp_path):
    from webapp.views.answer_key_tab import default_key_path, handle_click

    key = AnswerKey(UTM)
    cell = (X0, Y1 - 100)
    assert handle_click([], key, cell, "mound", "certain", False, 1.0) == ""
    assert handle_click([{"x": X0 + 50, "y": Y1 - 50}], key, cell, "platform", "probable", True, 1.0) == "added"
    (s,) = key.structures
    assert (s.type, s.certainty, s.seen_candidates) == ("platform", "probable", True)
    assert handle_click([{"x": X0 + 150, "y": Y1 - 50}], key, cell, "mound", "certain", False, 1.0) == "outside"
    assert handle_click([{"x": X0 + 51, "y": Y1 - 51}], key, cell, "mound", "certain", False, 1.0) == "removed"
    key.add(X0 + 10, Y1 - 10)
    sid = key.structures[0].id
    assert handle_click([{"x": 0, "y": 0, "customdata": [sid]}], key, cell, "mound", "certain", False, 1.0) == "removed"
    assert not key.structures
    assert default_key_path(tmp_path / "runs" / "site") == tmp_path / "runs" / "answer_keys" / "site.geojson"
