<p align="center"><img src="assets/mayascan_logo.svg" width="110" alt="MayaScan logo"></p>

# MayaScan

[![CI](https://github.com/jamesadelhelm/MayaScan/actions/workflows/ci.yml/badge.svg)](https://github.com/jamesadelhelm/MayaScan/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A geospatial pipeline that turns raw airborne LiDAR into a ranked, reviewable list of terrain anomalies.**

LiDAR has changed Maya archaeology by revealing structures under forest canopy, but someone still has to look through every square kilometer. MayaScan explores how much of that first pass can be automated. It builds a ground model from a point cloud, isolates subtle relief, measures and ranks each anomaly, and exports results for GIS and the browser.

> **Status: research prototype.** It finds 9 of 15 planted mounds with no false positives on synthetic data, and it **missed both reference mounds in its first real-terrain test**. See [Results](#results).

![Hillshade and Local Relief Model of the demo tile, with candidates and known mounds](assets/demo_effigy.png)

*Demo tile at Effigy Mounds National Monument, Iowa (USGS 3DEP). Orange: MayaScan candidates. Green: mapped mounds, which this run does not find.*

## Features

- **End-to-end pipeline:** LAZ/LAS → DTM → multi-scale Local Relief Model → candidates → clusters → reports, from one command
- **Region-based detection:** connected components measured for prominence, compactness, solidity, aspect, and peak offset, with consensus across several thresholds
- **Input quality checks:** point density, DTM coverage, UTM zone boundaries, and height-normalized data that contains no topography
- **Validation with a chance baseline:** recall is reported next to what random points would score
- **GIS outputs:** GeoTIFF, GeoJSON, KML, CSV, and an interactive Leaflet report
- **Streamlit app:** presets, run comparison, score breakdowns, and analyst labels
- **Reproducible runs:** every resolved parameter and threshold is saved to `run_params.json`

| Streamlit app | HTML report |
|---|---|
| ![Streamlit app showing the candidate map after a run](assets/app.png) | ![HTML report with summary metrics and candidate map](assets/report.png) |

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Check the input | Measure point density and coverage; warn about unusable data | [`pointcloud.py`](mayascan/pointcloud.py) |
| 2. Build the ground | Turn the point cloud into an elevation grid, optionally removing vegetation first | [`pointcloud.py`](mayascan/pointcloud.py) |
| 3. Isolate relief | Subtract the broad landscape so that small bumps stand out | [`terrain.py`](mayascan/terrain.py) |
| 4. Find regions | Outline raised areas and measure their size and shape | [`regions.py`](mayascan/regions.py) |
| 5. Filter and score | Drop ridges, slopes, and noise; rank what is left | [`scoring.py`](mayascan/scoring.py) |
| 6. Group | Cluster nearby candidates | [`clustering.py`](mayascan/clustering.py) |
| 7. Report | Write maps, GIS files, and reports for a person to review | [`exports.py`](mayascan/exports.py), [`html_report.py`](mayascan/html_report.py) |

[`pipeline.py`](mayascan/pipeline.py) runs these steps in order. The formulas and every parameter are in [docs/METHODS.md](docs/METHODS.md).

## Quick start

Requires Python 3.10+ and [PDAL](https://pdal.io) (`brew install pdal`, or `conda install -c conda-forge pdal`).

```bash
git clone https://github.com/jamesadelhelm/MayaScan.git
cd MayaScan
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python maya_scan.py -i data/lidar/sample.laz --name demo \
  --pos-thresh 0.35 --min-peak 0.2 --min-density 0
```

The run takes 5 to 20 seconds (the first is slowest) and writes about 12 candidates to `runs/demo/`. Open `runs/demo/report.html` to review them. The fixed thresholds are needed because the tile mixes flat plateau with steep bluffs.

For the app, which opens on the demo tile with matching settings (click **Run MayaScan** in the sidebar):

```bash
streamlit run app.py
```

The Karst and Balanced presets are better starting points for flat, low-relief tiles.

## Results

| Benchmark | Recall | Chance baseline |
|---|---|---|
| Synthetic tile, default preset (8 m radius) | 9/15, 0 false positives | 0.7% |
| Synthetic tile, Karst preset (8 m radius) | 12/15, 0 false positives | 0.9% |
| Effigy Mounds, Iowa (25 m radius) | 0/2 | 6.6% |
| Effigy Mounds, Iowa (100 m radius) | 2/2, not meaningful | 61.4% |

An audit of this project retracted two of its own earlier claims: a "100% recall" result that chance could explain, and a Belize demo built on tiles that turned out to contain no topography. Both problems now have automated checks. The full account is in [docs/VALIDATION.md](docs/VALIDATION.md).

## Limitations

- Candidates are terrain anomalies, not confirmed sites. Expert review and field verification are always required.
- Performance on real Maya sites is unmeasured.
- Steep or mixed terrain produces strong false relief, which is the main open problem.
- Scores rank candidates within one run. They are not probabilities, and their weights are heuristic.
- Each tile is processed alone, so features on tile edges can be missed.

**Responsible use:** coordinates of archaeological features can enable looting. Do not publish precise locations of unprotected sites.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest                        # unit and end-to-end tests
pytest -m "not integration"   # skip tests that need PDAL
python benchmarks/run_synthetic.py
```

```
maya_scan.py     Command-line entry point
app.py           Streamlit entry point
mayascan/        Pipeline package
webapp/          Streamlit app package
presets.py       Detection presets shared by the app and benchmarks
tests/           Unit and integration tests
benchmarks/      Synthetic and real-terrain benchmarks
docs/            Methods and validation
data/lidar/      Bundled demo tile
```

Built with PDAL, NumPy, SciPy, Rasterio, PyProj, scikit-learn, Pandas, Matplotlib, and Streamlit.

## Author and license

**James Adelhelm**, software developer. MayaScan is an independent personal project, not affiliated with or endorsed by any employer.

Large language models assisted with prototyping, debugging, testing, and documentation.

Code is [MIT licensed](LICENSE). The demo tile is cropped from USGS 3DEP project `IA_Eastern_3_2019` (ground returns only), courtesy of the U.S. Geological Survey. Reference mound positions and map tiles © OpenStreetMap contributors.
