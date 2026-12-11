"""Reviewer verdicts kept in the run's candidates.gpkg."""
from __future__ import annotations

import sqlite3

import pytest
from pyproj import Transformer
from rasterio.transform import from_origin

from mayascan import review
from mayascan.exports import write_candidates_gpkg
from tests.test_validation import make_candidate


def _run(tmp_path, n=6):
    cands = [make_candidate(i, score=float(10 - i), px_x=10.0 * i, px_y=10.0) for i in range(1, n + 1)]
    to_ll = Transformer.from_crs("EPSG:32616", "EPSG:4326", always_xy=True)
    write_candidates_gpkg(cands, from_origin(245000, 2143200, 1, 1), to_ll, review.gpkg_path(tmp_path))
    return tmp_path


def test_runs_have_empty_review_columns_that_verdicts_fill(tmp_path):
    gpkg = review.gpkg_path(_run(tmp_path))
    cols = {r[1]: r[2] for r in sqlite3.connect(gpkg).execute('PRAGMA table_info("candidates")')}
    assert cols["verdict"] == cols["verdict_note"] == cols["reviewed_utc"] == "TEXT"
    assert review.read_verdicts(gpkg) == {}

    review.set_verdict(gpkg, 2, "mound", "  flat top, ramp on the east ")
    review.set_verdict(gpkg, 4, "not_mound")
    got = review.read_verdicts(gpkg)
    assert set(got) == {2, 4}
    assert got[2].verdict == "mound" and got[2].note == "flat top, ramp on the east" and got[2].reviewed_utc
    review.set_verdict(gpkg, 4, None)  # cleared
    assert set(review.read_verdicts(gpkg)) == {2}
    with pytest.raises(ValueError):
        review.set_verdict(gpkg, 2, "maybe")
    with pytest.raises(KeyError):
        review.set_verdict(gpkg, 99, "mound")


def test_verdicts_typed_in_qgis_are_read_and_old_geopackages_gain_the_columns(tmp_path):
    gpkg = review.gpkg_path(_run(tmp_path))
    con = sqlite3.connect(gpkg)
    con.execute('UPDATE candidates SET verdict = "Not mound" WHERE cand_id = 1')  # hand-typed: case and space
    con.execute('UPDATE candidates SET verdict = "perhaps" WHERE cand_id = 3')  # not a verdict: ignored
    con.commit()
    assert {k: v.verdict for k, v in review.read_verdicts(gpkg).items()} == {1: "not_mound"}

    con.execute("ALTER TABLE candidates DROP COLUMN verdict")  # a run from before 0.5
    con.commit()
    con.close()
    review.set_verdict(gpkg, 5, "unsure")
    assert review.read_verdicts(gpkg)[5].verdict == "unsure"


def test_summary_counts_verdicts_by_rank(tmp_path):
    gpkg = review.gpkg_path(_run(tmp_path))
    order = review.ranked_ids(gpkg)
    assert order == [1, 2, 3, 4, 5, 6]  # score 9, 8, ...
    for cid, v in {1: "mound", 2: "mound", 3: "not_mound", 5: "unsure", 6: "not_mound"}.items():
        review.set_verdict(gpkg, cid, v)
    bands = review.summarize(order, review.read_verdicts(gpkg), tops=(2, 4))
    assert [(b.top, b.reviewed, b.mounds, b.not_mounds, b.unsure) for b in bands] == [
        (2, 2, 2, 0, 0), (4, 3, 2, 1, 0), (6, 5, 2, 2, 1)]
    assert bands[0].precision == 1.0 and bands[2].precision == 0.5
    table = review.summary_table(bands, len(order))
    assert "| top 2 | 2 | 2 | 0 | 0 | 100% |" in table and "| all 6 |" in table


def test_earlier_app_labels_are_carried_over_once(tmp_path):
    run = _run(tmp_path)
    (run / review.LEGACY_LABELS).write_text(
        "cand_id,label,note,updated_utc,lat,lon,score\n1,likely,big one,,,,\n2,unlikely,,,,,\n3,unknown,,,,,\n"
        "77,likely,,,,,\n", encoding="utf-8")
    review.set_verdict(review.gpkg_path(run), 2, "mound")  # a verdict already given wins
    assert review.import_legacy_labels(run) == 1
    got = review.read_verdicts(review.gpkg_path(run))
    assert {k: v.verdict for k, v in got.items()} == {1: "mound", 2: "mound"} and got[1].note == "big one"
    assert review.import_legacy_labels(run) == 0


def test_command_line_prints_the_summary(tmp_path, capsys):
    run = _run(tmp_path)
    review.set_verdict(review.gpkg_path(run), 1, "mound")
    assert review.main([str(run)]) == 0
    out = capsys.readouterr().out
    assert "| all 6 | 1 | 1 | 0 | 0 | 100% |" in out and "top" not in out.split("\n", 2)[2]  # six: only the whole list


def test_next_unreviewed_wraps_and_csv_lists_every_candidate(tmp_path):
    gpkg = review.gpkg_path(_run(tmp_path, n=3))
    order = review.ranked_ids(gpkg)
    review.set_verdict(gpkg, 1, "mound", "a, b")
    v = review.read_verdicts(gpkg)
    assert review.next_unreviewed(order, v, -1) == 1 and review.next_unreviewed(order, v, 2) == 1
    for c in (2, 3):
        review.set_verdict(gpkg, c, "unsure")
    assert review.next_unreviewed(order, review.read_verdicts(gpkg), 0) is None
    lines = review.verdicts_csv(gpkg).splitlines()
    assert lines[0] == "rank,cand_id,score,lon,lat,verdict,verdict_note,reviewed_utc"
    assert lines[1].startswith('1,1,9.0,-89.0,17.0,mound,"a, b",') and len(lines) == 4


def _app_run(tmp_path, n=3, features=False, **first):
    """A small run with a DTM, so the Review tab has something to show; ``first`` sets fields of candidate 1.
    With ``features``, the run also has likeness features (even candidates alike, odd ones alike)."""
    import numpy as np
    import rasterio

    from mayascan.exports import write_csv, write_likeness_features

    transform = from_origin(245000, 2143200, 1, 1)
    yy, xx = np.mgrid[0:200, 0:200]
    dtm = 100 + 2 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / 200.0)
    with rasterio.open(tmp_path / "dtm.tif", "w", driver="GTiff", width=200, height=200, count=1, dtype="float32",
                       crs="EPSG:32616", transform=transform) as dst:
        dst.write(dtm.astype("float32"), 1)
    to_ll = Transformer.from_crs("EPSG:32616", "EPSG:4326", always_xy=True)
    cands = []
    spots = [(100, 100), (60, 140), (150, 40)] + [(30 + 15 * k, 170) for k in range(max(0, n - 3))]
    for i, (px, py) in enumerate(spots[:n], 1):
        lon, lat = to_ll.transform(245000 + px + 0.5, 2143200 - py - 0.5)
        extra = dict(likeness_features={"a": float(i % 2 == 0), "b": 0.5}, rank_height_m=1.0, likeness=0.5) if features else {}
        cands.append(make_candidate(i, score=float(100 - i), px_x=px, px_y=py, lon=lon, lat=lat, **extra,
                                    **(first if i == 1 else {})))
    write_candidates_gpkg(cands, transform, to_ll, review.gpkg_path(tmp_path))
    write_csv(cands, tmp_path / "candidates.csv")
    if features:
        write_likeness_features(cands, tmp_path / review.FEATURES_FILE)
    return tmp_path


def _review_page(run):
    from pathlib import Path

    from webapp.candidate_data import load_candidates
    from webapp.views.review_tab import render_review_tab

    render_review_tab(Path(run), load_candidates(Path(run)))


def test_review_tab_records_a_verdict_and_moves_on(tmp_path):
    testing = pytest.importorskip("streamlit.testing.v1")
    run = _app_run(tmp_path)
    at = testing.AppTest.from_function(_review_page, args=(str(run),), default_timeout=120).run()
    assert not at.exception
    assert [m.value for m in at.metric][:2] == ["0 / 3", "0"]
    at.button(key="rv_n_1").click().run()  # rank 1: not a mound
    assert not at.exception
    assert {k: v.verdict for k, v in review.read_verdicts(review.gpkg_path(run)).items()} == {1: "not_mound"}
    assert any("**Rank 2**" in m.value for m in at.markdown)  # moved to the next unreviewed


def test_the_older_label_form_writes_the_same_verdicts(tmp_path):
    pytest.importorskip("streamlit")
    from webapp.candidate_data import load_candidate_labels, upsert_candidate_label

    run = _run(tmp_path)
    upsert_candidate_label(run, 3, "likely", "ring ditch")
    assert review.read_verdicts(review.gpkg_path(run))[3].verdict == "mound"
    review.set_verdict(review.gpkg_path(run), 4, "not_mound")  # e.g. from QGIS
    labels = load_candidate_labels(run)
    assert dict(zip(labels.cand_id, labels.label)) == {3: "likely", 4: "unlikely"}


def test_review_tab_shows_likeness_and_warns_of_steep_faces(tmp_path):
    testing = pytest.importorskip("streamlit.testing.v1")
    run = _app_run(tmp_path, likeness=0.42, flank_slope=0.9)
    at = testing.AppTest.from_function(_review_page, args=(str(run),), default_timeout=120).run()
    assert not at.exception
    facts = " ".join(m.value for m in at.markdown)
    assert "Likeness of a mound: 0.42" in facts and "Flank slope: 0.90" in facts
    assert any("bedrock" in w.value for w in at.warning)


def test_verdicts_re_rank_the_rest_toward_what_the_reviewer_called_mounds(tmp_path):
    run = _app_run(tmp_path, n=12, features=True)
    gpkg = review.gpkg_path(run)
    order = review.ranked_ids(gpkg)
    assert order == list(range(1, 13))
    assert review.adapted_scores(run, review.read_verdicts(gpkg)) is None  # nothing reviewed yet
    for cid in (2, 4, 6):
        review.set_verdict(gpkg, cid, "mound")
    for cid in (1, 3):
        review.set_verdict(gpkg, cid, "not_mound")
    verdicts = review.read_verdicts(gpkg)
    assert not review.can_adapt(verdicts) and review.adapted_scores(run, verdicts) is None  # two not-mounds
    review.set_verdict(gpkg, 5, "not_mound")
    verdicts = review.read_verdicts(gpkg)
    scores = review.adapted_scores(run, verdicts)
    adapted = review.adapted_order(order, scores)
    assert adapted[:6] == [2, 4, 6, 8, 10, 12]  # the even candidates are like the mounds
    assert review.summarize(order, verdicts)[0].mounds == 3  # the summary keeps the original ranking

    assert review.main([str(run), "--adapt"]) == 0
    lines = (run / "adapted_ranking.csv").read_text().splitlines()
    assert lines[0] == "adapted_rank,cand_id,original_rank,adapted_score,verdict"
    assert lines[1].split(",")[1:3] == ["2", "2"] and lines[1].endswith("mound")


def test_runs_without_likeness_features_cannot_be_re_ranked(tmp_path, capsys):
    run = _app_run(tmp_path, n=8)
    gpkg = review.gpkg_path(run)
    for cid, v in {1: "mound", 2: "mound", 3: "mound", 4: "not_mound", 5: "not_mound", 6: "not_mound"}.items():
        review.set_verdict(gpkg, cid, v)
    assert review.adapted_scores(run, review.read_verdicts(gpkg)) is None
    assert review.main([str(run), "--adapt"]) == 1
    assert "Cannot re-rank yet" in capsys.readouterr().out


def test_likeness_features_file_keeps_missing_values_as_null(tmp_path):
    import json

    from mayascan.exports import write_likeness_features

    cands = [make_candidate(1, likeness_features={"a": float("nan"), "b": 2.0}, rank_height_m=0.8, likeness=0.3),
             make_candidate(2)]
    assert write_likeness_features([make_candidate(3)], tmp_path / "none.json") is None
    doc = json.loads(write_likeness_features(cands, tmp_path / "f.json").read_text())
    assert doc["features"] == ["a", "b"]
    assert doc["candidates"] == [{"cand_id": 1, "rank_height_m": 0.8, "likeness": 0.3, "x": [None, 2.0]}]


def test_review_tab_offers_the_learned_order_once_there_are_enough_verdicts(tmp_path):
    testing = pytest.importorskip("streamlit.testing.v1")
    run = _app_run(tmp_path, n=12, features=True)
    at = testing.AppTest.from_function(_review_page, args=(str(run),), default_timeout=120).run()
    order_key = f"review_order_{run.name}"
    assert not at.exception and not [r for r in at.radio if r.key == order_key]
    assert any("ranked again from your verdicts" in c.value for c in at.caption)
    gpkg = review.gpkg_path(run)
    for cid, v in {2: "mound", 4: "mound", 6: "mound", 1: "not_mound", 3: "not_mound", 5: "not_mound"}.items():
        review.set_verdict(gpkg, cid, v)
    at = testing.AppTest.from_function(_review_page, args=(str(run),), default_timeout=120).run()
    assert not at.exception and at.radio(key=order_key).value == "Original ranking"
    assert any("**Rank 7**" in m.value for m in at.markdown)  # first unreviewed, original order
    at.radio(key=order_key).set_value("Learned from your verdicts").run()
    assert not at.exception
    assert any("**Rank 4**" in m.value for m in at.markdown)  # 2, 4, 6 reviewed; then 8, the best unreviewed
