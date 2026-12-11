import io
import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from mayascan import cli, dtm_sources
from mayascan.threedep import BBox

AMERSFOORT = BBox(5.3870, 52.1550, 5.3900, 52.1570)  # about 200 m by 220 m


def test_the_source_is_chosen_by_where_the_box_is():
    assert dtm_sources.detect_source(AMERSFOORT) == "ahn"
    assert dtm_sources.detect_source(BBox(-3.20, 55.94, -3.18, 55.96)) == "scotland"  # Edinburgh
    assert dtm_sources.detect_source(BBox(-90.07, 38.65, -90.05, 38.67)) == "3dep"  # Cahokia


def test_os_grid_tile_names_give_their_extent():
    assert dtm_sources.grid_box("NS17SE_50CM_DTM_PHASE3.tif") == (215000, 670000, 220000, 675000)
    assert dtm_sources.grid_box("HY20_1M_DTM_PHASE1.tif") == (320000, 1000000, 330000, 1010000)
    assert dtm_sources.grid_box("NG2004_50cm_DTM_ScotlandNationalLiDAR.tif") == (120000, 804000, 121000, 805000)
    assert dtm_sources.grid_box("readme.tif") is None


def test_the_projected_box_contains_the_whole_lonlat_box():
    from pyproj import Transformer

    rect = dtm_sources.projected_rect(AMERSFOORT, 28992, snap_m=10.0)
    to = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True)
    for lon in (AMERSFOORT.min_lon, AMERSFOORT.max_lon):
        for lat in (AMERSFOORT.min_lat, AMERSFOORT.max_lat):
            x, y = to.transform(lon, lat)
            assert rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]
    assert all(v % 10 == 0 for v in rect)
    assert 150 < rect[2] - rect[0] < 260 and 200 < rect[3] - rect[1] < 280


def test_tiles_come_from_the_preferred_survey_and_older_ones_fill_what_it_lacks():
    new = {"key": "lidar/phase-5/dtm/NS17SE.tif", "box": [215000, 670000, 220000, 675000], "rank": 1}
    old = {"key": "lidar/phase-1/dtm/NS17.tif", "box": [210000, 670000, 220000, 680000], "rank": 7}
    oldest = {"key": "lidar/hes/dtm/NS17.tif", "box": [210000, 670000, 220000, 680000], "rank": 8}
    far = {"key": "lidar/phase-5/dtm/NS27SE.tif", "box": [225000, 670000, 230000, 675000], "rank": 1}
    tiles = [oldest, far, old, new]
    assert dtm_sources.choose_tiles((216000, 671000, 217000, 672000), tiles) == [new]
    # the box spills north of the phase 5 square: phase 1 fills the rest, and the HES survey is not needed
    assert dtm_sources.choose_tiles((216000, 674000, 217000, 676000), tiles) == [new, old]
    # a square that only touches the box at its edge is not read
    assert dtm_sources.choose_tiles((220000, 671000, 221000, 672000), tiles) == []


def _ahn_tiff(x0, y0, x1, y1, mound=None):
    """A fake AHN WCS answer: 0.5 m terrain, gently sloping, with an optional 1.2 m mound at ``mound``."""
    n = int((x1 - x0) / 0.5)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    x, y = x0 + (xx + 0.5) * 0.5, y1 - (yy + 0.5) * 0.5
    z = 5.0 + 0.002 * (x - x0) + 0.3 * np.sin((y - y0) / 120.0)
    if mound is not None:
        z += 1.2 * np.exp(-((x - mound[0]) ** 2 + (y - mound[1]) ** 2) / (2 * 4.0**2))
    buf = io.BytesIO()
    profile = dict(driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:28992",
                   transform=from_origin(x0, y1, 0.5, 0.5), nodata=3.4028234663852886e38)
    with rasterio.MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(z.astype("float32"), 1)
        buf.write(mem.read())
    return buf.getvalue()


def _box_centre_rd(bbox):
    from pyproj import Transformer

    return Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True).transform(*bbox.center)


def test_ahn_pieces_are_downloaded_once_and_cached(tmp_path, monkeypatch):
    calls = []

    def piece(x0, y0, x1, y1):
        calls.append((x0, y0))
        return _ahn_tiff(x0, y0, x1, y1)

    monkeypatch.setattr(dtm_sources, "ahn_piece", piece)
    got = dtm_sources.fetch_ahn(AMERSFOORT, tmp_path)
    assert got.epsg == 28992 and got.files and len(calls) == len(got.files)
    assert all(x % 1000 == 0 and y % 1000 == 0 for x, y in calls)
    assert "CC0" in got.metadata["licence"]
    again = dtm_sources.fetch_ahn(AMERSFOORT, tmp_path)
    assert again.files == got.files and len(calls) == len(got.files)  # served from the cache

    dtm = dtm_sources.mosaic(got, 1.0, tmp_path)
    with rasterio.open(dtm) as src:
        assert src.crs.to_epsg() == 28992 and src.res == (1.0, 1.0)
        assert src.bounds.left <= got.rect[0] and src.bounds.right >= got.rect[2]
        assert src.width < 300 and np.isfinite(src.read(1, masked=True).filled(np.nan)).all()


def test_a_box_outside_the_netherlands_has_no_ahn(tmp_path, monkeypatch):
    def empty(x0, y0, x1, y1):
        n = int((x1 - x0) / 0.5)
        buf = io.BytesIO()
        with rasterio.MemoryFile() as mem:
            with mem.open(driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:28992",
                          transform=from_origin(x0, y1, 0.5, 0.5), nodata=-9999.0) as dst:
                dst.write(np.full((n, n), -9999.0, "float32"), 1)
            buf.write(mem.read())
        return buf.getvalue()

    monkeypatch.setattr(dtm_sources, "ahn_piece", empty)
    with pytest.raises(RuntimeError, match="Netherlands only"):
        dtm_sources.fetch_ahn(AMERSFOORT, tmp_path)


def test_bbox_in_the_netherlands_runs_on_the_ahn_dtm_and_records_its_licence(tmp_path, monkeypatch, capsys):
    mound = _box_centre_rd(AMERSFOORT)
    monkeypatch.setattr(dtm_sources, "ahn_piece", lambda *box: _ahn_tiff(*box, mound=mound))
    monkeypatch.setattr(cli, "pdal_available", lambda: False)  # a DTM download needs no PDAL
    cli.main(["--bbox", AMERSFOORT.as_text(), "--name", "nl", "--runs-dir", str(tmp_path / "runs"),
              "--cache-dir", str(tmp_path / "cache")])
    assert "CC0" in capsys.readouterr().err
    run = tmp_path / "runs" / "nl"
    record = json.loads((run / "run_params.json").read_text())
    assert record["source"]["source"] == "ahn" and "CC0" in record["source"]["licence"]
    report = (run / "report.html").read_text()
    assert "Terrain data: AHN" in report and "Terrain: AHN" in report  # in the header and on the map
    rows = (run / "candidates.csv").read_text().splitlines()
    assert len(rows) >= 2  # the planted mound is found


@pytest.mark.parametrize("extra", [["--dataset", "X"], ["--all-classes"]])
def test_3dep_options_are_refused_for_other_sources(tmp_path, extra):
    with pytest.raises(SystemExit):
        cli.main(["--bbox", AMERSFOORT.as_text(), "--name", "nl", "--cache-dir", str(tmp_path), *extra])


def test_source_applies_only_with_bbox(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["-i", str(tmp_path / "x.tif"), "--name", "x", "--source", "ahn"])


def test_a_tiled_survey_of_a_download_covers_the_box_not_the_whole_pieces(tmp_path, monkeypatch):
    monkeypatch.setattr(dtm_sources, "ahn_piece", lambda *box: _ahn_tiff(*box))
    cli.main(["--bbox", AMERSFOORT.as_text(), "--name", "nl", "--runs-dir", str(tmp_path / "runs"),
              "--cache-dir", str(tmp_path / "cache"), "--tile-km", "0.2", "--jobs", "1", "--cutout-top-n", "0"])
    record = json.loads((tmp_path / "runs" / "nl" / "run_params.json").read_text())
    rect = dtm_sources.projected_rect(AMERSFOORT, 28992)
    x0, y0, x1, y1 = record["grid"]["bounds"]
    assert rect[0] - 1 <= x0 and y0 >= rect[1] - 1 and x1 <= rect[2] + 1 and y1 <= rect[3] + 1
    assert record["source"]["source"] == "ahn"


def test_a_report_credits_terrain_data_even_with_quotes_in_it(tmp_path):
    from mayascan.html_report import write_html_report
    from mayascan.params import Params

    out = write_html_report(out_dir=tmp_path, run_name="r", input_path=tmp_path / "x.tif", candidates=[],
                            params=Params(), pos_thresh=0.3, min_density=0.0, attribution="Survey's data <v3>")
    text = out.read_text()
    assert "Terrain data: Survey&#x27;s data &lt;v3&gt;" in text
    assert "Terrain: Survey&#x27;s data &lt;v3&gt;'" in text  # escaped, so the map's JavaScript string stays whole


def test_france_is_chosen_in_france_and_its_pieces_get_their_epsg_code(tmp_path, monkeypatch):
    lyon = BBox(4.800, 45.700, 4.806, 45.704)
    assert dtm_sources.detect_source(lyon) == "france"
    assert dtm_sources.detect_source(BBox(9.10, 42.10, 9.12, 42.11)) == "france"  # Corsica

    def wms(url, *a, **k):  # the service's GeoTIFF, with Lambert-93 written out without its EPSG code
        q = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&"))
        x0, y0, x1, y1 = map(float, q["BBOX"].split("%2C"))
        w, h = int(q["WIDTH"]), int(q["HEIGHT"])
        loose = rasterio.crs.CRS.from_proj4(
            "+proj=lcc +lat_0=46.5 +lon_0=3 +lat_1=49 +lat_2=44 +x_0=700000 +y_0=6600000 +ellps=WGS84 +units=m")
        z = np.full((h, w), 180.0, "float32")
        z[:10] = -9999.0
        with rasterio.MemoryFile() as mem:
            with mem.open(driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=loose,
                          transform=from_origin(x0, y1, 0.5, 0.5), nodata=-9999.0) as dst:
                dst.write(z, 1)
            return mem.read()

    monkeypatch.setattr(dtm_sources, "_get", wms)
    got = dtm_sources.fetch_france(lyon, tmp_path)
    assert got.epsg == 2154 and got.files and "Licence Ouverte" in got.metadata["licence"]
    with rasterio.open(got.files[0]) as src:
        assert src.crs.to_epsg() == 2154 and src.res == (0.5, 0.5) and src.width == 2000
        assert src.bounds.left % 1000 == 0 and src.read(1, masked=True).mask[:10].all()


def test_pieces_are_fetched_concurrently_and_returned_in_grid_order(tmp_path, monkeypatch):
    import threading
    import time

    active, peak, lock = [0], [0], threading.Lock()

    def slow(x0, y0, x1, y1):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return _ahn_tiff(x0, y0, x1, y1)

    monkeypatch.setattr(dtm_sources, "ahn_piece", slow)
    box = BBox(5.380, 52.150, 5.400, 52.165)  # about 1.4 by 1.7 km: several pieces
    got = dtm_sources.fetch_ahn(box, tmp_path)
    corners = [tuple(int(v) for v in f.stem.split("_")[-2:]) for f in got.files]
    assert len(corners) >= 4 and corners == sorted(corners)
    assert 1 < peak[0] <= dtm_sources.DOWNLOAD_THREADS


def test_wales_is_chosen_in_wales_and_the_newest_tile_of_a_square_is_used(tmp_path, monkeypatch):
    brecon = BBox(-3.420, 51.860, -3.405, 51.870)
    assert dtm_sources.detect_source(brecon) == "wales"
    rect = dtm_sources.projected_rect(brecon, 27700)
    squares = {"SO0218": (302000, 218000), "SO0219": (302000, 219000), "SO0318": (303000, 218000),
               "SO0319": (303000, 219000), "SO0220": (302000, 220000), "SO0320": (303000, 220000)}
    feats = [{"properties": {"british_gr": sq, "year": "2021",
                             "dtm_link": f"blob.example/dtm/wg_{sq}_2021dtm.tif"}} for sq in squares]
    feats.append({"properties": {"british_gr": "SO0218", "year": "2022", "dtm_link": "blob.example/dtm/wg_SO0218_2022dtm.tif"}})
    calls = []

    def get(url, *a, **k):
        calls.append(url)
        if "GetFeature" in url:
            return json.dumps({"features": feats}).encode()
        sq = url.rsplit("/", 1)[1].split("_")[1]
        x0, y0 = squares[sq]
        z = np.full((100, 100), 250.0, "float32")
        with rasterio.MemoryFile() as mem:
            with mem.open(driver="GTiff", width=100, height=100, count=1, dtype="float32", crs="EPSG:27700",
                          transform=from_origin(x0, y0 + 1000, 10, 10), nodata=-9999.0) as dst:
                dst.write(z, 1)
            return mem.read()

    monkeypatch.setattr(dtm_sources, "_get", get)
    got = dtm_sources.fetch_wales(brecon, tmp_path)
    names = sorted(f.name for f in got.files)
    assert "wg_SO0218_2022dtm.tif" in names and "wg_SO0218_2021dtm.tif" not in names
    reaching = {sq for sq, (x, y) in squares.items() if x < rect[2] and rect[0] < x + 1000 and y < rect[3] and rect[1] < y + 1000}
    assert len(names) == len(reaching) and got.epsg == 27700 and "Open Government Licence" in got.metadata["licence"]
    assert all(u.startswith("https://") for u in calls)
    before = len(calls)
    dtm_sources.fetch_wales(brecon, tmp_path)
    assert len(calls) == before  # catalogue and tiles come from the cache


def test_norway_is_chosen_where_kartverket_names_a_municipality(monkeypatch):
    asked = []

    def lookup(lon, lat):
        asked.append((lon, lat))
        return lon < 11.5  # Norway west of the border here, Sweden east of it

    monkeypatch.setattr(dtm_sources, "in_norway", lookup)
    assert dtm_sources.detect_source(BBox(10.46, 59.38, 10.48, 59.39)) == "norway"  # Borre
    assert dtm_sources.detect_source(BBox(18.05, 59.32, 18.07, 59.34)) == "3dep"  # Stockholm: no source
    assert dtm_sources.detect_source(BBox(-90.07, 38.65, -90.05, 38.67)) == "3dep"
    assert len(asked) == 2  # only boxes in the Nordic rectangle are looked up


def test_the_municipality_lookup_answers_no_outside_norway(monkeypatch):
    import urllib.error

    def urlopen(req, timeout=None):
        if "nord=59.33" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        return io.BytesIO(json.dumps({"kommunenummer": "3901", "kommunenavn": "Horten"}).encode())

    monkeypatch.setattr(dtm_sources.urllib.request, "urlopen", urlopen)
    assert dtm_sources.in_norway(10.47, 59.38) is True
    assert dtm_sources.in_norway(18.06, 59.33) is False


def test_norwegian_pieces_mark_the_services_zero_fill_as_nodata(tmp_path, monkeypatch):
    borre = BBox(10.462, 59.378, 10.468, 59.381)

    def wcs(url, *a, **k):  # the service fills ground beyond its data (sea, Sweden) with 0 and sets no nodata
        q = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&"))
        x0, y0, x1, y1 = map(float, q["bbox"].split("%2C"))
        w, h = int(q["width"]), int(q["height"])
        z = np.full((h, w), 25.0, "float32")
        z[:, :100] = 0.0
        with rasterio.MemoryFile() as mem:
            with mem.open(driver="GTiff", width=w, height=h, count=1, dtype="float32", crs="EPSG:25833",
                          transform=from_origin(x0, y1, 1.0, 1.0)) as dst:
                dst.write(z, 1)
            return mem.read()

    monkeypatch.setattr(dtm_sources, "_get", wcs)
    got = dtm_sources.fetch_norway(borre, tmp_path)
    assert got.epsg == 25833 and got.files and "CC BY 4.0" in got.metadata["licence"]
    with rasterio.open(got.files[0]) as src:
        a = src.read(1, masked=True)
        assert src.crs.to_epsg() == 25833 and src.res == (1.0, 1.0) and src.width == 1000
        assert a.mask[:, :100].all() and not a.mask[:, 100:].any()
