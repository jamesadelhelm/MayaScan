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
