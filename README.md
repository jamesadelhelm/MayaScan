<p align="center"><img src="assets/mayascan_logo.svg" width="110" alt="MayaScan logo"></p>

# MayaScan

[![CI](https://github.com/jamesadelhelm/MayaScan/actions/workflows/ci.yml/badge.svg)](https://github.com/jamesadelhelm/MayaScan/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Find, rank and review possible mounds and earthworks in airborne LiDAR: from a LAZ file, a DTM, or a bounding box anywhere in the United States, the Netherlands, France, Scotland, Wales or Norway.**

LiDAR is revealing earthworks under forest and farmland, from Maya platforms to mound groups across the United States and barrows across Europe, but someone still has to look through every square kilometre. MayaScan does the first pass. It downloads free national LiDAR for a box (or reads your own), builds a ground model, writes the terrain views archaeologists read, finds and measures raised features, and ranks them so the likeliest mounds come first. Everything opens in QGIS, ArcGIS and the browser, and a review screen records your verdict on each candidate.

> **Status: research prototype, measured on held-out sites in six countries.** Among the top 25 candidates per km², MayaScan finds **68% of 80 mapped US mounds, 91% of 77 Dutch register barrows, 78% of 188 Scottish and 72% of 323 Welsh scheduled cairns and barrows**, where random candidates would find 4–7%. On the glaciated, rocky ground of Norway, where most registered burial mounds are under 1 m high, it finds only **26% of 446** (chance 2%). Most candidates are still not mapped mounds, effigy shapes are not recognised, and Maya sites are unmeasured. See [Results](#results).

![MayaScan mound outlines over a hillshade at Moundville, Alabama](assets/moundville_detections.png)

*Moundville, Alabama, from `mayascan --bbox` with default settings. Outlines: detected mounds, traced at half their height. Markers: mounds mapped in OpenStreetMap.*

## What it does

- **One command per area:** a bounding box downloads USGS 3DEP ground points in the US, or the national bare-earth DTM in the Netherlands (AHN), France (IGN LiDAR HD), Scotland, Wales and Norway; or bring your own LAZ/LAS files, tile folders or DTM rasters
- **Large areas:** big boxes and tile deliveries are processed in overlapping tiles and merged into one candidate list, report and seamless mosaics
- **Mound detection:** summits measured by prominence (how far the ground drops before higher ground), plus dome and straight-ridge fits for round and linear mounds on slopes
- **Ranking for review:** height × a learned likeness of being a mound (trees over its shape and the terrain around it, fitted on five benchmarks), with road and levee humps and steep bedrock knolls moved down
- **Terrain views:** hillshade, 16-direction hillshade, slope, sky-view factor and openness as GeoTIFFs
- **Review and answer keys:** a review screen that records verdicts (also editable in QGIS), and a tool to map an area's structures blind and score any run against them
- **GIS outputs:** a styled QGIS project, GeoPackage, GeoTIFF, GeoJSON, KML, CSV and an interactive HTML report; a QGIS Processing plugin
- **Honest numbers:** every recall is reported next to what the same number of random candidates would find, on sites kept out of tuning

| Review screen | HTML report |
|---|---|
| ![The app's Review tab: a candidate on hillshade, local relief and negative openness, with its measurements and verdict buttons](assets/review.png) | ![HTML report with summary metrics and candidate map](assets/report.png) |

## Quick start

MayaScan needs Python 3.10+ and [PDAL](https://pdal.io) (PDAL is not needed for DTM rasters or national DTM boxes).

```bash
git clone https://github.com/jamesadelhelm/MayaScan.git
cd MayaScan

# Conda: everything, PDAL included
conda env create -f environment.yml && conda activate mayascan

# or pip, with PDAL installed separately (brew install pdal, or conda install -c conda-forge pdal)
python -m venv venv && source venv/bin/activate && pip install -e ".[app]"

# or Docker, with nothing else to install
docker build -t mayascan .
```

Then:

```bash
mayascan -i data/lidar/sample.laz --name demo                        # the bundled demo tile (Effigy Mounds, Iowa)
mayascan --bbox -91.192,43.088,-91.177,43.097 --name effigy           # any US box: about 35 s for 1.2 km²
mayascan --bbox 5.760,52.040,5.775,52.050 --name veluwe               # a box in the Netherlands
mayascan -i dtm.tif --name site                                       # a bare-earth DTM raster
streamlit run app.py                                                  # the app, with the Review tab
```

Each run writes a folder under `runs/` with `report.html`, a styled QGIS project (`<run>.qgs`), `candidates.gpkg` and the terrain views. With Docker: `docker run --rm -v "$PWD":/work mayascan -i /work/tile.laz --name demo --runs-dir /work/runs`, or `docker run --rm -p 8501:8501 mayascan app` for the app.

**[docs/USAGE.md](docs/USAGE.md)** covers every input (national sources and their licences, large surveys, tile folders, DTM rasters), the outputs, the app, reviewing candidates, building an answer key, the QGIS plugin and the ranking options.

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Build the ground | Check point density and coverage, and grid ground points (or read a DTM) at 1 m | [`pointcloud.py`](mayascan/pointcloud.py), [`dtm_input.py`](mayascan/dtm_input.py) |
| 2. Find summits | Measure how far the ground drops from each local high point before it joins higher ground; ridges and bluff spurs score near zero | [`mounds.py`](mayascan/mounds.py) |
| 3. Fit domes and ridges | Fit a dome, and a straight ridge piece in 8 orientations, above the local slope everywhere; keep clean fits, for mounds on slopes and linear mounds | [`mounds.py`](mayascan/mounds.py) |
| 4. Outline and rank | Trace each footprint at half its height, measure it, and rank by height × likeness of being a mound, moving humps on roads and levees and steep knolls down | [`mounds.py`](mayascan/mounds.py) |
| 5. Report | Write terrain views, GIS files, the QGIS project and the HTML report | [`exports.py`](mayascan/exports.py), [`html_report.py`](mayascan/html_report.py) |

[`pipeline.py`](mayascan/pipeline.py) runs these steps. The formulas and every parameter are in [docs/METHODS.md](docs/METHODS.md).

## Results

Every benchmark scores held-out sites that were not used to design or tune the detector, against a register or map made by others, next to what the same number of random candidates would find:

| Held-out sites | Answer key | Top 10 / km² | Top 25 / km² | Default output | On a known monument, top 10 / km² |
|---|---|---|---|---|---|
| US, 14 sites, 80 mounds | OpenStreetMap | 45% (chance 2%) | 68% (5%) | 70% (10%) | — |
| US fresh, 86 sites, 97 mounds | OpenStreetMap | 66% (3%) | 73% (6%) | 77% (10%) | — |
| Netherlands, 55 sites, 77 barrows | National monument register | 82% (3%) | 91% (6%) | 96% (21%) | ≥ 52% (random 3%) |
| Scotland, 158 sites, 188 cairns and barrows | Scheduled monuments | 70% (3%) | 78% (7%) | 85% (17%) | ≥ 36% (random 2%) |
| Wales, 270 sites, 323 barrows and cairns | Scheduled monuments | 64% (2%) | 72% (4%) | 75% (10%) | ≥ 30% (random 1%) |
| France (spot-check), 21 sites, 24 tumuli | Historic monuments (points of unstated precision) | 58% (2%) | 62% (5%) | 67% (19%) | — |
| Norway, 122 sites, 446 burial mounds and cairns | Riksantikvaren's register | 19% (1%) | 26% (2%) | 52% (12%) | ≥ 14% (random 1%) |

- **The last column** is a floor on precision: the share of top candidates lying on any registered barrow or cairn. Unregistered mounds count against it, and many top "false positives" in the Netherlands look like real unregistered barrows.
- **The US benchmark** uses mounds mapped in OpenStreetMap at 27 sites in 12 states, split into tuning and test sites before any detector was designed; the default output holds about 47 candidates per km², of which about one in eight is a mapped mound. The fresh sites were scored once, with release 0.4.0.
- **Norway** is the hardest case: low cairns on bare rock look like the rock around them. The default output finds half, and 82% of those 2 m or higher.
- **France** is a small spot-check whose key places some tumuli 30–40 m off and includes ploughed-out ones.
- **Mounds on slopes**, which few maps record, are measured by planting synthetic mounds into real DTMs: on the test sites the default output finds 43–78% of round mounds on 3–20% slopes, against 4–45% for summits alone.

Every number, how it was measured, how often the test sites were scored, and the ideas that did not work are in [docs/VALIDATION.md](docs/VALIDATION.md). An audit of this project retracted two of its own earlier claims (a "100% recall" that chance could explain, and a demo on tiles with no topography); both now have automated checks.

![Mound detections at Effigy Mounds National Monument](assets/effigy_detections.png)

*Effigy Mounds National Monument, Iowa, with default settings. Blue: mounds found only by the dome fit, mostly rows of conical mounds along sloping ridge crests. Orange: candidates found as summits. Green: mounds mapped in OpenStreetMap; none sits on a mound visible in this LiDAR, so the benchmark cannot credit these finds.*

## Limitations

- Candidates are terrain anomalies, not confirmed sites. Expert review and field verification are always required.
- Most candidates are not mounds: natural knolls, levee and road ends, spoil piles, house pads, and mounds nobody has mapped. Mounds ploughed level are invisible to any terrain-based method.
- Effigy mounds are found, if at all, as pieces; nothing recognises their shape. Linear mounds on steep slopes (over 20%) are mostly missed.
- Performance on Maya sites is unmeasured: no public Maya LiDAR comes with a georeferenced map of structures ([details](docs/VALIDATION.md#why-there-is-no-maya-benchmark)). The app's answer-key tool and a [labelling protocol](docs/LABELLING.md) are built to create one, and `benchmarks/maya_labels.py` scores and trains on it. Idealized house mounds and platforms planted into a Yucatán G-LiHT transect are found by the default output (81% and 100%), but this measures clean shapes the ranking was trained on, not real eroded ones ([details](docs/VALIDATION.md#maya-like-structures-planted)).
- The score orders candidates; it is not a probability. `likeness` (0–1) is fitted on noisy labels and is not calibrated.
- `--bbox` covers the US, the Netherlands, France (where flown), Scotland, Wales and Norway. Not England: its open LiDAR service limits automated requests. Elsewhere, bring your own LAZ/LAS or DTM.

**Responsible use:** coordinates of archaeological features can enable looting. Do not publish precise locations of unprotected sites. In the United States, site locations on federal and tribal land are protected (ARPA, NHPA Section 304), and work near them may call for consultation with the relevant tribes and the State Historic Preservation Office. The HTML report loads map tiles from public servers, which reveals the area being viewed; use `--no-html` for sensitive areas.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and the rules for changing the detector.

```bash
pip install -r requirements-dev.txt && pre-commit install
ruff check .
pytest -m "not integration"   # unit tests; plain `pytest` also runs the end-to-end tests that need PDAL
python benchmarks/us_mounds.py --split tune      # about 400 MB of 3DEP data on first run
python benchmarks/slope_mounds.py --split tune   # planted mounds by slope class
```

| Folder | Contents |
|---|---|
| `mayascan/` | The pipeline package and the `mayascan` command |
| `webapp/`, `app.py` | The Streamlit app |
| `qgis_plugin/` | The QGIS Processing plugin |
| `benchmarks/` | US, Dutch, Scottish, Welsh, Norwegian, French, planted-mound and planted Maya-structure benchmarks, and the likeness fit |
| `docs/` | [Usage](docs/USAGE.md), [methods](docs/METHODS.md) and [validation](docs/VALIDATION.md) |
| `data/lidar/` | The bundled demo tile |

Built with PDAL, NumPy, SciPy, Rasterio, PyProj, Shapely, scikit-learn, Pandas, Matplotlib and Streamlit.

## Author and license

**James Adelhelm**, software developer. MayaScan is an independent personal project, not affiliated with or endorsed by any employer. Large language models assisted with prototyping, debugging, testing and documentation.

Code is [MIT licensed](LICENSE). The demo tile is cropped from USGS 3DEP project `IA_Eastern_3_2019` (ground returns only), courtesy of the U.S. Geological Survey. Reference mound positions and map tiles © OpenStreetMap contributors; the US benchmark answer key is available under the [Open Database License](https://opendatacommons.org/licenses/odbl/). National DTMs are credited in each run's report and in [docs/USAGE.md](docs/USAGE.md).
