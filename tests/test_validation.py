import math

import numpy as np
import pytest
from pyproj import CRS
from rasterio.transform import from_origin

from mayascan.candidate import Candidate
from mayascan.clustering import cluster_candidates_meters, dedupe_candidates_by_spacing
from mayascan.geo import haversine_m
from mayascan.params import Params
from mayascan.validation import chance_hit_rate, load_known_sites, validate_candidates


def make_candidate(cand_id=1, px_x=50.0, px_y=50.0, score=1.0, lon=-89.0, lat=17.0, **kw):
    fields = {
        "peak_relief_m": 0.5, "mean_relief_m": 0.3, "area_m2": 50.0, "density": 0.5,
        "extent": 0.7, "aspect": 1.1, "consensus_support": 2, "prominence_m": 0.2,
        "compactness": 0.5, "solidity": 0.9, "peak_offset_ratio": 0.1,
        "width_m": 8.0, "height_m": 8.0,
    }
    fields.update(kw)
    return Candidate(cand_id=cand_id, px_x=px_x, px_y=px_y, score=score, lon=lon, lat=lat, **fields)


def test_haversine_one_degree_of_latitude():
    assert haversine_m(0, 0, 1, 0) == pytest.approx(111_195, rel=1e-3)


def test_validate_reports_hits_rank_and_recall():
    cands = [
        make_candidate(1, score=1.0, lat=17.0, lon=-89.0),
        make_candidate(2, score=9.0, lat=17.1, lon=-89.0),
    ]
    sites = [{"name": "near", "lat": 17.0, "lon": -89.0}, {"name": "far", "lat": 18.0, "lon": -89.0}]
    res = validate_candidates(cands, sites, match_radius_m=10)
    assert (res["hits"], res["known_sites"], res["recall"]) == (1, 2, 0.5)
    assert res["per_site"][0]["matched_rank"] == 2
    assert res["per_site"][1]["hit"] is False


def test_validate_with_no_candidates():
    res = validate_candidates([], [{"name": "a", "lat": 17.0, "lon": -89.0}], 10)
    assert res["hits"] == 0


def test_chance_hit_rate_matches_disk_area():
    mask = np.ones((400, 400), dtype=bool)
    rate = chance_hit_rate([make_candidate(px_x=200, px_y=200)], mask, match_radius_m=50, res_m=1.0)
    assert rate == pytest.approx(math.pi * 50**2 / 400**2, rel=0.02)


def test_chance_hit_rate_respects_resolution_and_mask():
    mask = np.ones((200, 200), dtype=bool)
    cand = [make_candidate(px_x=100, px_y=100)]
    fine = chance_hit_rate(cand, mask, 40, res_m=1.0)
    coarse = chance_hit_rate(cand, mask, 40, res_m=2.0)
    assert coarse == pytest.approx(fine / 4, rel=0.05)
    mask[:, :] = False
    assert chance_hit_rate(cand, mask, 40, 1.0) == 0.0
    assert chance_hit_rate([], np.ones((5, 5), dtype=bool), 40, 1.0) == 0.0


def test_load_known_sites_csv_and_geojson(tmp_path):
    csv = tmp_path / "s.csv"
    csv.write_text("name,lat,lon\nA,17.1,-89.2\nbad,x,y\n")
    assert load_known_sites(csv) == [{"name": "A", "lat": 17.1, "lon": -89.2}]

    gj = tmp_path / "s.geojson"
    gj.write_text(
        '{"features":[{"geometry":{"type":"Point","coordinates":[-89.2,17.1]},"properties":{"name":"B"}}]}'
    )
    assert load_known_sites(gj) == [{"name": "B", "lat": 17.1, "lon": -89.2}]


def test_load_known_sites_rejects_missing_columns(tmp_path):
    csv = tmp_path / "s.csv"
    csv.write_text("name,x,y\nA,1,2\n")
    with pytest.raises(ValueError, match="lat"):
        load_known_sites(csv)


def test_spacing_dedupe_keeps_highest_score():
    cands = [make_candidate(1, 50, 50, 1.0), make_candidate(2, 55, 50, 5.0), make_candidate(3, 150, 50, 0.5)]
    kept, dropped = dedupe_candidates_by_spacing(
        cands, CRS.from_epsg(32616), from_origin(282000, 1881000, 1, 1), min_spacing_m=15
    )
    assert [c.cand_id for c in kept] == [2, 3]
    assert dropped == 1


def test_clustering_separates_groups_from_noise():
    xs = np.array([0, 10, 20, 10, 1000, 1010, 1020, 1010, 5000], dtype=float)
    ys = np.array([0, 0, 0, 10, 0, 0, 0, 10, 5000], dtype=float)
    params = Params(cluster_eps_mode="fixed", cluster_eps_m=30, cluster_min_samples=3)
    assert list(cluster_candidates_meters(xs, ys, params)) == [1, 1, 1, 1, 2, 2, 2, 2, -1]
