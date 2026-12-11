import math

import numpy as np
import pytest

from mayascan import likeness as L
from mayascan.mounds import Mound


def _dome(size=101, height=1.2, radius=8.0, slope=0.0):
    y, x = np.mgrid[0:size, 0:size].astype(float)
    d = np.hypot(y - size // 2, x - size // 2)
    return np.where(d < radius, height * np.cos(np.pi * d / (2 * radius)) ** 2, 0.0) + slope * x


def test_context_describes_a_dome_falling_away_on_every_side():
    f = L.context_features(_dome(), 50, 50, 1.0)
    assert set(f) == set(L.context_names())
    assert f["top"] == pytest.approx(1.2, abs=0.1)
    assert f["p8"] == pytest.approx(-1.2, abs=0.1)  # down to the ground at its radius
    assert f["p20"] == pytest.approx(-1.2, abs=0.1)
    assert f["closed03"] == 8 and f["drop_min"] > 1.0
    assert f["bg_slope"] == pytest.approx(0.0, abs=1e-9) and f["lap_top"] < 0


def test_context_is_the_same_on_a_tilted_plane():
    flat, tilted = L.context_features(_dome(), 50, 50, 1.0), L.context_features(_dome(slope=0.1), 50, 50, 1.0)
    assert tilted["bg_slope"] == pytest.approx(0.1)
    for k in ("top", "p5", "p10", "drop_min", "closed03", "ring_sd6"):
        assert tilted[k] == pytest.approx(flat[k], abs=1e-6)


def test_context_is_missing_near_the_edge_or_in_gaps():
    z = _dome()
    assert all(math.isnan(v) for v in L.context_features(z, 10, 50, 1.0).values())
    z[30:70, 30:50] = np.nan
    assert all(math.isnan(v) for v in L.context_features(z, 50, 50, 1.0).values())


def test_tree_model_follows_thresholds_and_missing_values():
    # one stump on feature "a": a <= 0.5 (or missing) -> -1, else +1
    spec = {"features": ["a", "b"], "baseline": 0.25, "trees": [{
        "feature": [0, 0, 0], "threshold": [0.5, 0.0, 0.0], "missing_left": [1, 0, 0], "left": [1, 0, 0],
        "right": [2, 0, 0], "leaf": [0, 1, 1], "value": [0.0, -1.0, 1.0]}]}
    tm = L.TreeModel(spec)
    raw = tm.raw(tm.matrix([{"a": 0.2}, {"a": 0.9, "b": 3.0}, {}]))
    assert raw.tolist() == [-0.75, 1.25, -0.75]
    assert tm.probability(np.array([[0.9, 0.0]]))[0] == pytest.approx(1 / (1 + math.exp(-1.25)))


def test_shipped_model_reads_only_features_the_detector_records():
    m = Mound(peak_row=50, peak_col=50, prominence_m=1.0, z_top=1.0, area_m2=80.0)
    row = L.feature_row(m, 1.0, 1.0, L.context_features(_dome(), 50, 50, 1.0))
    tm = L.model()
    assert set(tm.features) == set(row)
    p = tm.probability(tm.matrix([row]))[0]
    assert 0.0 < p < 1.0
