<p align="center"><img src="assets/mayascan_logo.svg" width="110" alt="MayaScan logo"></p>

# MayaScan

[![CI](https://github.com/jamesadelhelm/MayaScan/actions/workflows/ci.yml/badge.svg)](https://github.com/jamesadelhelm/MayaScan/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Turn airborne LiDAR into the terrain views archaeologists read and a ranked list of possible earthworks, from a LAZ file or any area of the United States.**

LiDAR is revealing earthworks under forest and farmland, from Maya platforms in Central America to mound groups across the United States, but someone still has to look through every square kilometer. MayaScan automates the first pass. Give it a bounding box and it downloads free USGS 3DEP LiDAR, builds a ground model, writes standard visualizations as GeoTIFFs, finds, measures and ranks raised features, and exports everything for QGIS, ArcGIS and the browser.

> **Status: research prototype.** The data download, terrain views and GIS exports work on real US data. Automatic detection does not yet: it finds 9 of 15 planted mounds on synthetic data, and it **missed both reference mounds in its first real-terrain test**. See [Results](#results).

![Hillshade, sky-view factor and negative openness at Effigy Mounds](assets/views_effigy.png)

*Terrain views from `mayascan --bbox`: the same 3DEP data at Effigy Mounds rendered three ways. The rows of small dark dots in negative openness are mound groups that barely show in a standard hillshade. Green circles: two mounds mapped in OpenStreetMap.*

## Features

- **Any US area in one command:** give a bounding box, and MayaScan picks the best USGS 3DEP dataset, streams only that area's ground points, and caches them
- **Terrain views for interpretation:** hillshade, 16-direction hillshade, slope, sky-view factor, and positive and negative openness as GeoTIFFs
- **End-to-end pipeline:** LAZ/LAS → DTM → multi-scale Local Relief Model → candidates → clusters → reports, from one command
- **Region-based detection:** connected components measured for prominence, compactness, solidity, aspect, and peak offset, with consensus across several thresholds
- **Input quality checks:** point density, DTM coverage, UTM zone boundaries, and height-normalized data that contains no topography
- **Validation with a chance baseline:** recall is reported next to what random points would score
- **GIS outputs:** GeoPackage (candidate points and footprints), GeoTIFF, GeoJSON, KML, CSV, and an interactive Leaflet report
- **Streamlit app:** presets, run comparison, score breakdowns, and analyst labels
- **Reproducible runs:** every resolved parameter, threshold and data source is saved to `run_params.json`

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
pip install -e ".[app]"       # installs the `mayascan` command and the app
```

### Any area in the United States

```bash
# See which USGS 3DEP datasets cover a box (min_lon,min_lat,max_lon,max_lat)
mayascan --bbox -91.192,43.088,-91.177,43.097 --list-datasets

# Download, process, and report (about 35 seconds for this 1.2 km² box)
mayascan --bbox -91.192,43.088,-91.177,43.097 --name effigy \
  --pos-thresh 0.35 --min-peak 0.2 --min-density 0
```

Boxes are limited to 10 km² by default (`--max-area-km2`). Downloads are cached in `~/.cache/mayascan`, so reruns with other settings skip the download. Use `--dataset NAME` to pick a specific survey.

### A local LAZ/LAS file

```bash
mayascan -i data/lidar/sample.laz --name demo --pos-thresh 0.35 --min-peak 0.2 --min-density 0
```

The fixed thresholds are needed on tiles that mix flat ground with steep bluffs. The Karst and Balanced presets are better starting points for flat, low-relief tiles.

### What you get

| Output | Open it in |
|---|---|
| `views/*.tif`: hillshade, multi-direction hillshade, slope, sky-view factor, openness | QGIS, ArcGIS |
| `candidates.gpkg`: candidate points and footprints with every metric | QGIS, ArcGIS |
| `dtm.tif`, `lrm.tif` | QGIS, ArcGIS |
| `report.html`: map, ranked candidates, cutouts | A browser |
| `candidates.kml`, `.geojson`, `.csv` | Google Earth, web maps, spreadsheets |
| `run_params.json`: settings, thresholds, data source | Reproducing the run |

### The app

```bash
streamlit run app.py
```

The app opens on the bundled demo tile with matching settings. Click **Run MayaScan** in the sidebar, or choose **USGS 3DEP area** as the source and enter a bounding box.

## Results

| Benchmark | Recall | Chance baseline |
|---|---|---|
| Synthetic tile, default preset (8 m radius) | 9/15, 0 false positives | 0.7% |
| Synthetic tile, Karst preset (8 m radius) | 12/15, 0 false positives | 0.9% |
| Effigy Mounds, Iowa (25 m radius) | 0/2 | 6.6% |
| Effigy Mounds, Iowa (100 m radius) | 2/2, not meaningful | 61.4% |

![Hillshade and Local Relief Model of the demo tile, with candidates and known mounds](assets/demo_effigy.png)

*Demo tile at Effigy Mounds National Monument, Iowa (USGS 3DEP). Orange: MayaScan candidates. Green: mapped mounds, which this run does not find.*

An audit of this project retracted two of its own earlier claims: a "100% recall" result that chance could explain, and a Belize demo built on tiles that turned out to contain no topography. Both problems now have automated checks. The full account is in [docs/VALIDATION.md](docs/VALIDATION.md).

## Limitations

- Candidates are terrain anomalies, not confirmed sites. Expert review and field verification are always required.
- Performance on real Maya sites is unmeasured.
- Steep or mixed terrain produces strong false relief, which is the main open problem.
- Scores rank candidates within one run. They are not probabilities, and their weights are heuristic.
- Each tile is processed alone, so features on tile edges can be missed.
- The 3DEP download covers the United States and its territories only. Outside it, bring your own LAZ/LAS.

**Responsible use:** coordinates of archaeological features can enable looting. Do not publish precise locations of unprotected sites. In the United States, site locations on federal and tribal land are protected (ARPA, NHPA Section 304), and work near them may call for consultation with the relevant tribes and the State Historic Preservation Office. The HTML report loads map tiles from public servers, which reveals the area being viewed; use `--no-html` for sensitive areas.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest                        # unit and end-to-end tests
pytest -m "not integration"   # skip tests that need PDAL
python benchmarks/run_synthetic.py
```

```
maya_scan.py     Command-line entry point (same as the `mayascan` command)
app.py           Streamlit entry point
mayascan/        Pipeline package, including 3DEP download, terrain views, and presets
webapp/          Streamlit app package
tests/           Unit and integration tests
benchmarks/      Synthetic and real-terrain benchmarks
docs/            Methods and validation
data/lidar/      Bundled demo tile
```

Built with PDAL, NumPy, SciPy, Rasterio, PyProj, Shapely, scikit-learn, Pandas, Matplotlib, and Streamlit. LiDAR data: USGS 3D Elevation Program (public domain).

## Author and license

**James Adelhelm**, software developer. MayaScan is an independent personal project, not affiliated with or endorsed by any employer.

Large language models assisted with prototyping, debugging, testing, and documentation.

Code is [MIT licensed](LICENSE). The demo tile is cropped from USGS 3DEP project `IA_Eastern_3_2019` (ground returns only), courtesy of the U.S. Geological Survey. Reference mound positions and map tiles © OpenStreetMap contributors.
