# MayaScan: instructions for Claude

MayaScan finds and ranks candidate mounds and earthworks in airborne LiDAR (point clouds or DTMs) for archaeologists to review. Its value is detection people can trust, so measured detection quality comes before features.

## Layout
- `mayascan/`: pipeline package (CLI `mayascan`, detector in `mounds.py`, surveys in `survey.py`, exports, QGIS project, answer keys).
- `webapp/`: Streamlit app (`streamlit run app.py`).
- `qgis_plugin/mayascan_qgis/`: QGIS Processing plugin that runs the `mayascan` command (`scripts/build_qgis_plugin.py` zips it).
- `scripts/land_pr.sh`: lands a green pull request.
- `benchmarks/`: `us_mounds.py` (27 US sites, OSM truth, tune/test split, plus 87 fresh sites), `nl_barrows.py` (175 Dutch register barrows on AHN, tune/test), `scot_cairns.py` (918 Scottish scheduled cairns and barrows on open LiDAR, tune/test), `fr_tumuli.py` (70 French register tumuli on IGN LiDAR HD, a spot-check with imprecise points), `wales_barrows.py` (643 Cadw scheduled round barrows and cairns on Welsh Government LiDAR, tune/test), `no_gravhauger.py` (Norwegian register burial mounds and cairns on Kartverket's DTM, a 1-in-30 sample of groups, tune/test, recall by recorded height), `slope_mounds.py` (planted mounds), `maya_planted.py` (planted Maya-like house mounds and platforms, on US or given DTMs), `maya_labels.py` (scores and records mapped structures on any DTMs: answer keys, GeoJSON, GeoPackage, shapefile), `fit_likeness.py` (refits the ranking's likeness model on the tuning sites), `adapt_reviewer.py` (re-ranking from a simulated reviewer's verdicts), `run_synthetic.py`.
- `docs/USAGE.md`: every input, output and review workflow (the README keeps only the quick start). `docs/VALIDATION.md`: every published number and how it was measured. `docs/LABELLING.md`: protocol for a specialist labelling structures. `CONTRIBUTING.md`: workflow and releases.

## Commands
- `ruff check .` and `pytest -m "not integration"` before every commit; `pytest` (needs PDAL) before opening a pull request when pipeline code changed.
- `python benchmarks/us_mounds.py --split tune --detectors prominence` for detector work (data cached in `~/.cache/mayascan`).

## Workflow (enforced by branch protection and a local pre-push hook)
1. Branch from up-to-date `main` with a short descriptive name. Never commit on `main`.
2. Small, focused commits; short imperative messages; tests with every behaviour change; a CHANGELOG line under **Unreleased** for anything a user would notice.
3. Open a pull request against `main` with what changed, why, and the evidence (tests, benchmark numbers with chance rates).
4. Land it with `scripts/land_pr.sh <number>`: it waits for every check, fast-forwards `main` and `develop` to the PR head (GitHub marks the PR merged), deletes the branch locally and on origin, and updates local `main`. If the PR is behind `main`, rebase the branch, push, and run it again. Run it in the background and keep working.
5. Never force-push, rewrite published history, or push branches under `archive/`. Never commit LiDAR, DTMs or runs.
6. Tags and releases are made by the maintainer only (see CONTRIBUTING.md).

## Detector changes: validation rules
- Tune only on the benchmark's **tune** sites. Score the **test** sites only when a change is final, and increase the disclosed count of test scorings in `docs/VALIDATION.md`.
- Always report recall next to chance (random candidates at the same budget) and the candidate count.
- Check a change on both the US benchmark and the planted slope benchmark (the only one with small mounds); a gain on one that costs the other is not a win by default.
- OSM truth is incomplete (Cahokia maps about 30 of its mounds), so "false positives" include real unmapped mounds. Look at the cutouts before trusting a precision number.
- Never use the public Belize tiles as a demo or benchmark: they are height-normalized and hold no terrain.
- Record rejected ideas and why in VALIDATION.md so they are not retried blindly.
- The ranking's likeness model (`mayascan/likeness.py`, trees in `mayascan/likeness_model.json`) is fitted on the tuning sites by `benchmarks/fit_likeness.py`. After changing anything it reads (the detector's measurements or `context_features`), delete `~/.cache/mayascan/likeness/` and refit.

## Done means
Code, tests, docs and CHANGELOG updated; CI green on Python 3.10–3.14, integration and Docker; numbers in README/VALIDATION match what the code now does; the change is landed and its branch deleted.
