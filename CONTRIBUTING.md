# Contributing

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt && pip install -e ".[app]"
pre-commit install
```

PDAL (the command-line tool) is needed for point clouds and for the integration tests; `conda env create -f environment.yml` installs everything.

## Checks

```bash
ruff check .
pytest -m "not integration"   # fast, no PDAL
pytest -m integration         # end-to-end runs with PDAL
```

CI runs the same on Python 3.10–3.14, plus the integration tests in the conda environment and a Docker build that scans the bundled tile and starts the app.

A `qgis` job runs the QGIS plugin in a real, headless QGIS (conda-forge) on the bundled tile and opens the run's `.qgs` and `.qlr`. It is not a required check, since a QGIS release can break it without any change here, but a failure there should be fixed before landing plugin or project changes. Locally, with QGIS's Python and `mayascan` installed elsewhere:

```bash
QT_QPA_PLATFORM=offscreen python scripts/check_qgis.py data/lidar/sample.laz /tmp/runs --exe "$(command -v mayascan)"
```

## Branches

- `main` is always releasable. Nobody commits to it directly.
- Work happens on a short-lived branch named for the change (`qgis-project`, `rough-ground`), opened as a pull request against `main`.
- A pull request goes in when CI is green, by fast-forward, so history stays linear: `scripts/land_pr.sh <number>` waits for the checks, moves `main` and `develop` to the pull request's head (GitHub then marks it merged) and deletes the branch, locally and on GitHub. `develop` mirrors `main` for older clones.
- `main` and `develop` are protected: they accept only commits whose checks passed, and never a force push.
- Commit messages are short and imperative ("add …", "fix …"), one change per commit.
- LiDAR, DTMs and runs never go into git (`data/lidar/`, `runs/` are ignored; a pre-commit hook rejects files over 2 MB). The one exception is the bundled `data/lidar/sample.laz`.

## Versions and releases

Versions follow [semantic versioning](https://semver.org). Between releases `main` carries the next version with `.dev0` (for example `0.4.0.dev0`), and every user-visible change adds a line under **Unreleased** in [CHANGELOG.md](CHANGELOG.md).

To release, the maintainer:

1. sets the version in `pyproject.toml` and the fallback in `mayascan/__init__.py`,
2. renames **Unreleased** to the version and date,
3. merges that as a pull request, tags the commit `vX.Y.Z`, and
4. bumps `main` to the next `.dev0`.

## Changing the detector

Detection numbers are the product's claim, so changes to them follow [docs/VALIDATION.md](docs/VALIDATION.md):

- Tune only on the benchmark's **tune** sites. Score the **test** sites once, when a change is final, and add that scoring to the count in VALIDATION.md.
- Report recall next to the chance rate for the same number of random candidates.
- Never use the public Belize tiles as a demo or benchmark: they are height-normalized and hold no terrain (see VALIDATION.md).
- A change that helps the US benchmark should also be checked on the planted slope benchmark, which is the only one with small mounds.
