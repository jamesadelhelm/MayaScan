"""The US benchmark's scoring rules: what counts as found, and what chance would score."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import us_mounds as um  # noqa: E402


def cand(row, col, ring=None):
    return SimpleNamespace(px_y=row, px_x=col, footprint_rc=ring)


def square(r0, c0, r1, c1):
    return [(r0, c0), (r0, c1), (r1, c1), (r1, c0), (r0, c0)]


VALID = np.ones((200, 200), bool)


def test_point_rule_counts_candidates_within_the_radius_and_chance_is_the_covered_share():
    truth = [{"row": 50, "col": 50, "r_px": 10}, {"row": 150, "col": 150, "r_px": 10}]
    hits, chance = um.score([(55, 55)], truth, VALID)
    assert hits == 1
    disc = np.pi * 10**2 / VALID.size  # each mound's chance: one candidate's disc of radius 10
    assert chance == pytest.approx(2 * disc, rel=0.05)


def test_footprint_rule_finds_a_marker_off_a_large_mound_and_pays_for_it_in_chance():
    # a 60 m mound outlined by its candidate, with the candidate's peak 35 m from the marker
    big = cand(30, 30, square(10, 10, 70, 70))
    truth = [{"row": 65, "col": 65, "r_px": 25}]
    assert um.score([(big.px_y, big.px_x)], truth, VALID)[0] == 0
    hits, chance = um.score_footprints([big], truth, VALID, pad_px=10)
    assert hits == 1
    point_chance = um.score([(big.px_y, big.px_x)], truth, VALID)[1]
    assert chance > point_chance  # the larger area a footprint covers is charged to chance
    assert chance == pytest.approx(np.count_nonzero(um.footprint_cover([big], VALID.shape, 10)
                                                    | (np.hypot(*np.mgrid[0:200, 0:200] - np.array([30, 30])[:, None, None]) <= 25))
                                   / VALID.size, rel=1e-6)


def test_footprint_rule_never_finds_less_than_the_point_rule():
    rng = np.random.default_rng(1)
    cands = [cand(r, c, square(r - 5, c - 5, r + 5, c + 5)) for r, c in rng.integers(10, 190, (15, 2))]
    truth = [{"row": float(r), "col": float(c), "r_px": 15} for r, c in rng.integers(10, 190, (20, 2))]
    assert um.score_footprints(cands, truth, VALID, 10)[0] >= um.score([(c.px_y, c.px_x) for c in cands], truth, VALID)[0]


def test_infrastructure_mask_buffers_roads_and_buildings_and_counts_candidates_on_them():
    terrain = SimpleNamespace(dtm=np.zeros((100, 100)), transform=from_origin(500000, 4000100, 1, 1),
                              profile={"crs": "EPSG:32615"})
    from pyproj import Transformer
    to_ll = Transformer.from_crs("EPSG:32615", "EPSG:4326", always_xy=True)

    def geom(points):
        return [dict(zip(("lon", "lat"), to_ll.transform(x, y))) for x, y in points]

    road = {"tags": {"highway": "residential"}, "geometry": geom([(500000, 4000050), (500100, 4000050)])}
    house = {"tags": {"building": "yes"},
             "geometry": geom([(500020, 4000080), (500030, 4000080), (500030, 4000090), (500020, 4000090), (500020, 4000080)])}
    mask = um.infrastructure_mask([road, house], terrain)
    assert mask[50, 50] and mask[45, 10] and not mask[40, 10]  # 6 m either side of the road's centre line
    assert mask[15, 25] and mask[12, 18] and not mask[6, 25]  # the house (rows 10-20) and 2 m around it
    assert um.on_infrastructure([(50, 50), (30, 70), (15, 25)], mask) == 2


def test_planted_linear_mounds_count_when_found_anywhere_along_the_crest():
    import math

    import slope_mounds as sm

    linear = {"row": 100.0, "col": 100.0, "r_px": 11.0, "half": 20.0, "angle": 0.0, "kind": "linear"}
    rnd = {"row": 100.0, "col": 100.0, "r_px": 11.0, "kind": "round"}  # older plantings have no half or angle
    end_of_crest = [(101.0, 118.0)]  # 18 m along the crest from the centre, 1 m off it
    assert sm.found(end_of_crest, [linear, rnd]) == [True, False]
    assert sm.found([(100.0, 132.0)], [linear]) == [False]  # 12 m past the end of the crest
    across = dict(linear, angle=math.pi / 2)  # the same mound running north-south
    assert sm.found([(118.0, 101.0)], [across]) == [True] and sm.found([(101.0, 118.0)], [across]) == [False]


def test_barrow_monument_mask_pads_polygons_and_the_table_reports_random():
    import nl_barrows as nl
    from shapely.geometry import Polygon

    terrain = SimpleNamespace(dtm=np.zeros((100, 100)), transform=from_origin(1000, 2000, 1, 1))
    inside = Polygon([(1040, 1960), (1060, 1960), (1060, 1940), (1040, 1940)])  # rows 40-60, cols 40-60
    far = Polygon([(5000, 5000), (5010, 5000), (5010, 5010)])
    mask = nl.monument_mask([inside, far], terrain)
    assert mask[50, 50] and mask[50, 65] and not mask[50, 75]  # 10 m pad around the polygon
    assert not mask[5, 5]
    assert not nl.monument_mask([far], terrain).any()

    share = mask.mean()
    on = um.on_infrastructure([(50, 50), (5, 5)], mask)
    results = [{"monument_share": share, "p": {f"monument_{b}": (on, 2) for b in um.BUDGETS}}]
    assert f"1/2 = 50% (random {share:.0%})" in nl.monument_table(results, ["p"])


def test_only_single_barrow_monuments_are_in_the_answer_key():
    import nl_barrows as nl

    assert nl.ONE_BARROW.match("Terrein waarin een grafheuvel")
    assert nl.ONE_BARROW.match("Grafheuvel met 10 meterzone")
    assert not nl.ONE_BARROW.match("Terrein waarin 3 grafheuvels")
    assert not nl.ONE_BARROW.match("Grafheuvels en urnenveld")


def test_ordnance_survey_tile_names_give_their_extent():
    import scot_cairns as sc

    assert sc.grid_box("NS17SE_50CM_DTM_PHASE3.tif") == (215000, 670000, 220000, 675000)
    assert sc.grid_box("HY20_1M_DTM_PHASE1.tif") == (320000, 1000000, 330000, 1010000)
    assert sc.grid_box("NG2004_50cm_DTM_ScotlandNationalLiDAR.tif") == (120000, 804000, 121000, 805000)
    assert sc.grid_box("readme.tif") is None


def test_scottish_key_takes_single_cairns_and_barrows_only():
    import scot_cairns as sc

    for title in ("Glack, cairn 245m WNW of", "Hillhead,long cairn 320m SW of Upper Craighill",
                  "Skelpick Lodge,chambered cairn 400m ENE of", "Carnoch, kerb-cairn 210m ENE of", "Kinalty,barrow 800m ESE of"):
        assert sc.is_one_mound(title), title
    for title in ("Black Hill,fort & cairn", "Birkhill, cairns 650m ESE of", "Isle View,ring cairn 125m SW of",
                  "Lagg, square barrow and cropmarks 250m NNW of", "Bogton, cairn, field system and trackway 250m NE of",
                  "Gallow Hill,cairns SW,S and SE of", "Winding Cairn", "Fordel, barrow & ring-ditches 550m WSW of"):
        assert not sc.is_one_mound(title), title


def test_dbf_reader_reads_text_and_number_fields():
    import struct

    import scot_cairns as sc

    fields = [(b"DES_REF", b"C", 8), (b"X", b"N", 10)]
    header_len, record_len = 32 + 32 * len(fields) + 1, 1 + sum(f[2] for f in fields)
    data = struct.pack("<B3BIHH20x", 3, 26, 12, 11, 2, header_len, record_len)
    for name, kind, size in fields:
        data += name.ljust(11, b"\0") + kind + b"\0" * 4 + bytes([size, 0]) + b"\0" * 14
    data += b"\r" + b" " + b"SM5921  " + b"  344559.4" + b"*" + b"SM1     " + b"         1"
    assert sc.read_dbf(data) == [{"DES_REF": "SM5921", "X": "344559.4"}]


def test_french_register_titles_naming_one_tumulus():
    import fr_tumuli as fr

    assert fr.is_one_tumulus("tumulus", "Tumulus de Kerlabour")
    assert fr.is_one_tumulus("tumulus;site archéologique", "Tertre tumulaire de Kerleven")
    assert not fr.is_one_tumulus("tumulus", "Sept tumuli d'Ibarnaba")
    assert not fr.is_one_tumulus("tumulus", "Tertre tumulaire et menhir debout")
    assert not fr.is_one_tumulus("dolmen;tumulus", "Dolmen sous tumulus")
    assert not fr.is_one_tumulus("église", "Église Notre-Dame du Tertre")
    assert not fr.is_one_tumulus("site archéologique;tumulus", "Parcelles contenant dix-sept tertres funéraires")


def test_welsh_monuments_that_are_one_round_barrow_or_cairn():
    import wales_barrows as wb

    assert wb.is_one_round_mound("Round Barrow", "Parc Castell Round Barrow")
    assert wb.is_one_round_mound("Round Cairn", "Esgair Draenllwyn Round Cairn I")
    assert wb.is_one_round_mound("Round Barrow", "Round Barrow 100m E of Thornbush")
    assert not wb.is_one_round_mound("Round Barrow", "Mynydd Castlebythe Round Barrows")
    assert not wb.is_one_round_mound("Round Cairn", "Two Cairns on Traeth Mawr")
    assert not wb.is_one_round_mound("Ring Cairn", "Cefn Sychbant Ring Cairn")
    assert not wb.is_one_round_mound("Motte", "Tomen y Rhodwydd")
    assert not wb.is_one_round_mound("Chambered Long Cairn", "Pentre Ifan Burial Chamber")
    assert wb.ref_number("CN395") != wb.ref_number("PE395") and wb.ref_number("CN395") < wb.ref_number("CN396")


def test_norwegian_register_heights_are_read_from_the_description():
    import no_gravhauger as ng

    assert ng.recorded_height("Rundhaug. D 8m, h 0,5m. Gressbevokst.") == 0.5
    assert ng.recorded_height("Diameter:  7m.Høyde:  2m.Type:  Rundhaug") == 2.0
    assert ng.recorded_height("Diameter: 5m. Høyde:  opptil 0,7m.") == 0.7
    assert ng.recorded_height("Haug 3: Rundhaug, diameter 4 m, høyde 0,3 - 0,4 m.") == 0.35
    assert ng.recorded_height("Rundhaug, fem meter i diameter og ca 1,3 meter høy.") == 1.3
    assert ng.recorded_height("Høyde over terreng 1,3 m.") == 1.3
    assert ng.recorded_height("h. 60 cm") == 0.6
    assert ng.recorded_height("En rundhaug. 11 m i diameter.") is None
    assert [ng.height_bin(h) for h in (None, 0.2, 0.5, 1.9, 2.0)] == [
        "not recorded", "under 0.5 m", "0.5-1 m", "1-2 m", "2 m and over"]


def test_norwegian_mounds_group_on_a_grid_and_a_box_keys_every_visible_mound_in_it(monkeypatch):
    import no_gravhauger as ng

    def mound(i, x, y, visible=True):
        return {"id": f"{i}-1", "x": x, "y": y, "visible": visible, "area_m2": 50.0, "height_m": None}

    mounds = [mound(1, 0, 0), mound(2, 700, 0), mound(3, 1400, 0),  # a chain across grid cells: one group
              mound(4, 5000, 0), mound(5, 5100, 50, visible=False)]
    groups = ng._groups(mounds)
    assert sorted(len(g) for g in groups) == [2, 3]
    monkeypatch.setattr(ng, "kept", lambda g: g[0]["id"] == "4-1")
    (site,) = ng.sample_sites(mounds)
    assert [m["id"] for m in site["barrows"]] == ["4-1"]  # the invisible mound is not in the key
    assert site["box"] == (4800, -200, 5300, 250)


def test_planted_maya_structures_are_flat_topped_spaced_and_matched_on_their_footprint():
    import maya_planted as mp

    dtm = np.zeros((400, 400), np.float32)
    dtm[:, :20] = np.nan
    truth = [{"row": 200.0, "col": 200.0}]
    out, planted = mp.plant(dtm, truth, np.random.default_rng(0))
    assert sorted(p["kind"] for p in planted) == ["house"] * mp.PER_KIND + ["platform"] * mp.PER_KIND
    assert np.isnan(out[:, :20]).all()
    for i, p in enumerate(planted):
        assert np.hypot(p["row"] - 200, p["col"] - 200) > mp.AWAY_FROM_TRUTH_M
        assert all(np.hypot(p["row"] - q["row"], p["col"] - q["col"]) >= mp.SPACING_M for q in planted[:i])
        r, c = int(p["row"]), int(p["col"])
        assert out[r, c] == pytest.approx(p["height"], abs=1e-4)  # the top is flat at full height
        assert mp.on_structure(np.array([p["row"]]), np.array([p["col"]]), p)[0]
        far = p["long"] / 2 + mp.MATCH_PAD_M + 1
        assert not mp.on_structure(np.array([p["row"] + far]), np.array([p["col"] + far]), p)[0]
    assert np.nanmax(out) <= max(p["height"] for p in planted) + 1e-5
