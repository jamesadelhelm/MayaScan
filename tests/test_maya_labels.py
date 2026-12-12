"""benchmarks/maya_labels.py: labels in every format read alike, and structures on a DTM are scored."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import maya_labels as ml  # noqa: E402

from mayascan import answer_key  # noqa: E402
from mayascan.gpkg import Layer, write_gpkg  # noqa: E402

X0, Y0, N = 500000.0, 2000600.0, 600  # a 600 m UTM square (zone 16N)
EPSG = 32616


def _structures():
    rng = np.random.default_rng(3)
    out = []
    for i in range(16):
        r, c = 60 + 70 * (i // 4) + rng.integers(-5, 5), 60 + 140 * (i % 4) + rng.integers(-5, 5)
        out.append((float(r), float(c), 0.6 + 0.1 * (i % 5), "platform" if i % 4 == 0 else "house"))
    return out


def _dtm(tmp: Path) -> Path:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:N, :N].astype(float)
    z = 100 + 0.01 * xx + rng.normal(0, 0.02, (N, N))
    for r, c, h, kind in _structures():
        half = 10 if kind == "platform" else 5
        inside = np.minimum(half - np.abs(yy - r), half - np.abs(xx - c))
        t = np.clip(inside / 2.0, 0, 1)
        z += h * t * t * (3 - 2 * t)
    path = tmp / "dtm.tif"
    with rasterio.open(path, "w", driver="GTiff", height=N, width=N, count=1, dtype="float32", crs=f"EPSG:{EPSG}",
                       transform=from_origin(X0, Y0, 1.0, 1.0), nodata=-9999) as d:
        d.write(z.astype("float32"), 1)
    return path


def _xy(r, c):
    return X0 + c + 0.5, Y0 - r - 0.5


def _write_shp(path: Path, pts, types):
    recs = b""
    for i, (x, y) in enumerate(pts, start=1):
        content = struct.pack("<i2d", 1, x, y)
        recs += struct.pack(">2i", i, len(content) // 2) + content
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    header = struct.pack(">7i", 9994, 0, 0, 0, 0, 0, (100 + len(recs)) // 2) + struct.pack("<2i", 1000, 1)
    header += struct.pack("<8d", min(xs), min(ys), max(xs), max(ys), 0, 0, 0, 0)
    path.write_bytes(header + recs)
    fields = struct.pack("<11sc4xB15x", b"type", b"C", 10)
    rec_len = 1 + 10
    dbf = struct.pack("<B3xIHH20x", 3, len(types), 32 + 32 + 1, rec_len) + fields + b"\r"
    dbf += b"".join(b" " + t.encode().ljust(10) for t in types)
    path.with_suffix(".dbf").write_bytes(dbf + b"\x1a")
    path.with_suffix(".prj").write_text(rasterio.crs.CRS.from_epsg(EPSG).to_wkt())


def test_labels_in_every_format_read_alike_and_score_the_structures(tmp_path):
    dtm = _dtm(tmp_path)
    s = _structures()
    pts = [_xy(r, c) for r, c, _, _ in s]
    types = [k for *_, k in s]
    to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)

    _write_shp(tmp_path / "s.shp", pts, types)
    polys = []
    for (x, y), (*_, k) in zip(pts, s):
        half = 10 if k == "platform" else 5
        ring = [to_ll.transform(x + dx, y + dy) for dx, dy in ((-half, -half), (half, -half), (half, half),
                                                              (-half, half), (-half, -half))]
        polys.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                      "properties": {"class": k}})
    (tmp_path / "s.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": polys}))
    write_gpkg(tmp_path / "s.gpkg", [Layer("structures", "Point", [
        {"geometry": {"type": "Point", "coordinates": list(to_ll.transform(x, y))}, "properties": {"type": k}}
        for (x, y), k in zip(pts, types)])])
    key = answer_key.AnswerKey(rasterio.crs.CRS.from_epsg(EPSG))
    for (x, y), k in zip(pts, types):
        key.add(x, y, "platform" if k == "platform" else "mound")
    for x0 in range(int(X0), int(X0) + N, 100):
        for y0 in range(int(Y0) - N, int(Y0), 100):
            key.mark_reviewed(x0, y0)
    key.save(tmp_path / "key.geojson")

    sets = {name: ml.read_labels(tmp_path / name) for name in ("s.shp", "s.geojson", "s.gpkg", "key.geojson")}
    assert {n: len(v.labels) for n, v in sets.items()} == {n: 16 for n in sets}
    assert sorted(lab.type for lab in sets["s.shp"].labels) == sorted(types)
    assert sets["key.geojson"].area and not sets["s.shp"].area

    from mayascan import pipeline
    from mayascan.params import Params

    params = Params(terrain_views=False, html_report=False)
    terrain = pipeline._build_terrain(dtm, tmp_path / "t", params)
    rows = {}
    for name, ls in sets.items():
        truth = ml.truth_in_pixels(terrain, [ls], ml.POINT_MATCH_M, ml.OUTLINE_PAD_M)
        assert len(truth) == 16
        rows[name] = sorted((round(t["row"]), round(t["col"])) for t in truth)
    assert all(np.abs(np.array(v) - np.array(rows["s.shp"])).max() <= 1 for v in rows.values())

    area, tune = ml.site_masks(terrain, [sets["s.shp"]], use_area=False)
    assert 0.2 < tune[area].mean() < 0.8  # both splits hold ground
    truth = ml.truth_in_pixels(terrain, [sets["s.shp"]], ml.POINT_MATCH_M, ml.OUTLINE_PAD_M)
    result = ml.score_site(terrain, truth, area, params)
    assert result["structures"] >= 12  # those within 30 m of the edge are left out
    assert result["default"]["hits"] == result["structures"]
    assert result["default"]["chance"] < result["structures"] / 2
    assert result["top25"]["on_structure"] > 0.5 * result["top25"]["candidates"]

    key_truth = ml.truth_in_pixels(terrain, [sets["key.geojson"]], ml.POINT_MATCH_M, ml.OUTLINE_PAD_M)
    assert all(t["certain"] and t["blind"] for t in key_truth)
    none = ml.score_site(terrain, key_truth, area, params, counts=lambda t: not t["certain"])
    assert none["structures"] == 0 and none["default"]["on_structure"] == result["default"]["on_structure"]


def test_split_cells_are_fixed_by_position():
    x = np.array([0.0, 199.0, 200.0, 5000.0, 5100.0])
    y = np.zeros(5)
    a = ml.split_of_cells(x, y)
    assert a[0] == a[1]  # the same 200 m cell
    assert np.array_equal(ml.split_of_cells(x[::-1], y)[::-1], a)


def test_record_keeps_only_tuning_cells(tmp_path):
    dtm = _dtm(tmp_path)
    s = _structures()
    _write_shp(tmp_path / "s.shp", [_xy(r, c) for r, c, _, _ in s], [k for *_, k in s])
    rec = ml.record_site(dtm, [ml.read_labels(tmp_path / "s.shp")], False, ml.POINT_MATCH_M, ml.OUTLINE_PAD_M)
    assert rec and 0 < len(rec["truth"]) < 16
    assert 0 < rec["km2"] < 0.36
    assert any(c["label"] for c in rec["cands"]) and "log_height" in rec["cands"][0]["f"]
    with pytest.raises(SystemExit):
        ml.read_labels(tmp_path / "s.txt")
