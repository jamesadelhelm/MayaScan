<p align="center"><img src="assets/mayascan_logo.svg" width="110" alt="MayaScan logo"></p>

# MayaScan

[![CI](https://github.com/jamesadelhelm/MayaScan/actions/workflows/ci.yml/badge.svg)](https://github.com/jamesadelhelm/MayaScan/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Turn airborne LiDAR into the terrain views archaeologists read and a ranked list of possible earthworks, from a LAZ file or any area of the United States.**

LiDAR is revealing earthworks under forest and farmland, from Maya platforms in Central America to mound groups across the United States, but someone still has to look through every square kilometer. MayaScan automates the first pass. Give it a bounding box and it downloads free national LiDAR (USGS 3DEP in the United States, AHN in the Netherlands, IGN's LiDAR HD in France, the public-sector LiDAR in Scotland and Wales), builds a ground model, writes standard visualizations as GeoTIFFs, finds, measures and ranks raised features, and exports everything for QGIS, ArcGIS and the browser.

> **Status: research prototype.** Held-out sites in five countries, against five independent answer keys: among the top 25 candidates per km², MayaScan finds **62% of 80 mapped US mounds, 90% of 77 Dutch register barrows, 76% of 188 Scottish and 72% of 323 Welsh scheduled cairns and barrows**, where random candidates would find 4–7%. Its default output finds 70%, 96%, 85% and 75%. On the glaciated, rocky ground of Norway, where most registered burial mounds are under 1 m high, it finds only **25% of 446** in the top 25 per km² (chance 2%) and half in its default output. Round mounds on hillslopes and ridge crests are found too, and linear mounds on slopes in part, but effigy shapes are not recognised as such, and most candidates are not mapped mounds. See [Results](#results).

![MayaScan mound outlines over a hillshade at Moundville, Alabama](assets/moundville_detections.png)

*Moundville, Alabama, from `mayascan --bbox` with default settings. Outlines: detected mounds, traced at half their prominence. Markers: mounds mapped in OpenStreetMap.*

## Features

- **Any US area in one command:** give a bounding box, and MayaScan picks the best USGS 3DEP dataset, streams only that area's ground points, and caches them
- **The Netherlands, France, Scotland, Wales and Norway too:** a box there downloads the national bare-earth DTM instead (AHN, CC0; IGN LiDAR HD, Licence Ouverte; Scottish and Welsh public-sector LiDAR, Open Government Licence; Kartverket's height model, CC BY 4.0). The Dutch and Scottish benchmarks measure on exactly this data
- **Terrain views for interpretation:** hillshade, 16-direction hillshade, slope, sky-view factor, and positive and negative openness as GeoTIFFs
- **End-to-end pipeline:** LAZ/LAS → DTM → mound candidates → clusters → reports, from one command
- **DTM rasters too:** a bare-earth GeoTIFF, VRT, Imagine or ASCII grid, or a folder of them, for data that is only published as a DTM; no PDAL needed
- **Large areas and tile deliveries:** a big box or a folder of LAZ/LAS tiles is processed in overlapping tiles and merged into one candidate list, report, and seamless DTM and terrain-view mosaics
- **Mound detection by prominence:** every summit is measured by how far the ground drops before it reaches higher ground, so mounds stand out and bluff edges and ridges do not
- **Mounds on slopes:** a dome fitted above the local slope or ridge finds mounds that are not summits, such as rows of conical mounds on sloping ridge crests; each candidate gets a traced footprint, area and shape
- **Linear mounds on slopes:** a straight ridge piece fitted the same way finds linear mounds that run along or down a slope, keeping only crests that end within 70 m, so roads and levees are left out
- **Benchmarked in four countries:** US mounds from OpenStreetMap (27 sites, plus 86 fresh ones), Dutch barrows from the national monument register on AHN, and Scottish and Welsh cairns and barrows from the scheduled monuments on open LiDAR, each with tuning and held-out test sites kept apart; a smaller spot-check on French tumuli
- **Input quality checks:** point density, DTM coverage, UTM zone boundaries, and height-normalized data that contains no topography
- **Recall against chance:** every recall is reported next to what the same number of random candidates would score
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
| 3. Find summits | Take every local high point of the lightly smoothed ground | [`mounds.py`](mayascan/mounds.py) |
| 4. Measure prominence | Find how far the ground drops from each summit before it joins higher ground; ridges and bluff spurs score near zero | [`mounds.py`](mayascan/mounds.py) |
| 5. Fit domes | Fit a dome plus a curved surface around every point; keep domes that stand out cleanly from slopes and ridges | [`mounds.py`](mayascan/mounds.py) |
| 5b. Fit ridges | Fit a straight ridge piece the same way in 8 orientations; keep crests that end within 70 m as linear candidates | [`mounds.py`](mayascan/mounds.py) |
| 6. Outline and rank | Trace each footprint at half its height, measure its shape, and rank by height × likeness of being a mound, moving humps on roads and levees and steep knolls down | [`mounds.py`](mayascan/mounds.py) |
| 7. Group | Cluster nearby candidates | [`clustering.py`](mayascan/clustering.py) |
| 8. Report | Write maps, terrain views, GIS files, and reports for a person to review | [`exports.py`](mayascan/exports.py), [`html_report.py`](mayascan/html_report.py) |

The original Local Relief Model detector is still available with `--detector lrm`.

[`pipeline.py`](mayascan/pipeline.py) runs these steps in order. The formulas and every parameter are in [docs/METHODS.md](docs/METHODS.md).

## Quick start

MayaScan needs Python 3.10+ and [PDAL](https://pdal.io). Pick one way to install:

```bash
git clone https://github.com/jamesadelhelm/MayaScan.git
cd MayaScan

# 1. Conda: everything, PDAL included, in one environment
conda env create -f environment.yml && conda activate mayascan

# 2. Or pip, with PDAL installed separately (brew install pdal, or conda install -c conda-forge pdal)
python -m venv venv && source venv/bin/activate
pip install -e ".[app]"

# 3. Or Docker, with nothing else to install
docker build -t mayascan .
docker run --rm -v "$PWD":/work mayascan -i /work/tile.laz --name demo --runs-dir /work/runs
docker run --rm -p 8501:8501 -v "$PWD/runs":/opt/mayascan/runs mayascan app   # the app, at localhost:8501
```

`mayascan --version` confirms the install. If PDAL is missing, `mayascan` says how to install it.

### Any area in the United States

```bash
# See which USGS 3DEP datasets cover a box (min_lon,min_lat,max_lon,max_lat)
mayascan --bbox -91.192,43.088,-91.177,43.097 --list-datasets

# Download, process, and report (about 35 seconds for this 1.2 km² box)
mayascan --bbox -91.192,43.088,-91.177,43.097 --name effigy
```

Downloads are cached in `~/.cache/mayascan`, so reruns with other settings skip the download. Use `--dataset NAME` to pick a specific survey.

Boxes are limited to 10 km² by default. Raise the limit with `--max-area-km2` to survey a larger area: boxes over 10 km² are processed in 2 km tiles with 200 m overlap on one grid, then merged into one set of candidates, one report, and DTM and terrain-view mosaics (`dtm.vrt`, `views/*.vrt`) that open as single layers in QGIS. Candidates near tile edges are measured exactly as in one large raster, and each is reported once.

```bash
mayascan --bbox -91.20,43.08,-91.16,43.12 --name effigy_nm --max-area-km2 20   # 14 km², 6 tiles
```

### The Netherlands, France, Scotland, Wales and Norway

```bash
mayascan --bbox 5.760,52.040,5.775,52.050 --name veluwe       # AHN 0.5 m DTM, about a minute for 1.1 km²
mayascan --bbox 1.000,44.000,1.012,44.008 --name quercy       # IGN LiDAR HD 0.5 m DTM, about 35 s for 0.9 km²
mayascan --bbox -3.640,57.560,-3.625,57.570 --name moray      # Scottish public-sector LiDAR DTM
mayascan --bbox -3.420,51.860,-3.405,51.870 --name brecon     # Welsh Government LiDAR 1 m DTM
mayascan --bbox 10.462,59.378,10.478,59.388 --name borre      # Kartverket 1 m DTM, about 30 s for 1.1 km²
```

A box whose centre is in the Netherlands downloads AHN's 0.5 m DTM from PDOK in 1 km pieces; one in France downloads IGN's LiDAR HD 0.5 m DTM (MNT) from the Géoplateforme the same way; one in Scotland reads the Scottish Remote Sensing Portal's DTMs from their public bucket, newest survey first, older surveys filling what it lacks, and only the part of each tile inside the box; one in Wales downloads the 1 km tiles of the Welsh Government's 2020–2023 LiDAR DTM (1 m) listed in DataMapWales' tile catalogue; one in Norway (Kartverket's municipality lookup decides, since Norway's longitude and latitude range also holds Sweden and Finland) downloads Kartverket's national 1 m DTM in 1 km pieces. Each is resampled to MayaScan's 1 m grid and run as a DTM raster, with the same size limit and tiling as 3DEP boxes; `--source ahn|france|scotland|wales|norway|3dep` overrides the choice. Pieces and tiles download four at a time. The source, tiles and licence are recorded under `source` in `run_params.json`, and the licence is printed: AHN is CC0, IGN's data needs the credit *IGN LiDAR HD* under the Licence Ouverte 2.0, and the Scottish and Welsh data need the attribution *Contains public sector information licensed under the Open Government Licence v3.0*, and Kartverket's under CC BY 4.0 the credit *© Kartverket*. AHN and the Scottish and Welsh DTMs are the inputs of the [Dutch](docs/VALIDATION.md#dutch-barrows), [Scottish](docs/VALIDATION.md#scottish-cairns-and-barrows) and [Welsh](docs/VALIDATION.md#welsh-barrows-and-cairns) benchmarks. In France only a small spot-check exists ([French tumuli](docs/VALIDATION.md#french-tumuli-spot-check): 15 of 24 protected tumuli in the top 25 candidates per km² on its held-out sites, chance 4%). LiDAR HD does not yet cover all of France; a box without it stops with a message.

Tiles run in parallel, by default on half the cores and at most 4 at once (`--jobs N` to change; each 2 km tile needs about 1.2 GB of memory). With 4 jobs the 14 km² survey above takes about a minute once its downloads are cached. If a survey is interrupted or some tiles fail, rerun the same command with `--resume`: finished tiles are reused when the settings match, and only the rest are processed.

### A local LAZ/LAS file

```bash
mayascan -i data/lidar/sample.laz --name demo
```

### A folder of LAZ/LAS tiles

```bash
mayascan -i path/to/delivery/ --name site_survey
```

Give a folder instead of a file to survey a whole delivery, such as a national mapping agency's tiles or a project's flight lines. MayaScan reads every `.laz` and `.las` file in the folder and its subfolders, cuts their combined extent into 2 km tiles with 200 m overlap (`--tile-km` to change), and gathers each tile's points from whichever files reach it. A mound on the boundary between two files is measured from both and reported once. The outputs are the same merged candidates, report and mosaics as a large 3DEP box. Files in feet (such as US State Plane deliveries), in degrees, or in a mix of coordinate systems are converted to metres in the UTM zone of the data, so a delivery can be scanned as it arrives. Every file needs a coordinate system in its header. Like a single file, classified input is gridded from its ground class (2); files with no classification are gridded from the lowest of all their points, and `--try-smrf` classifies ground first.

A file in feet or degrees is converted to metres first, as for folders. Candidates are reported down to 0.3 m of prominence. Use `--mound-min-prominence 0.5` for a shorter list of clearer features, or 0.2 to look for lower mounds.

### A DTM raster, or a folder of them

```bash
mayascan -i dtm.tif --name site_dtm
mayascan -i path/to/dtm_tiles/ --name region --input-crs EPSG:27700
```

Many archives publish LiDAR only as a bare-earth DTM (GeoTIFF, `.vrt`, `.img`, `.asc`). MayaScan puts it on the same grid a point cloud would get: projected metres (UTM when the raster is in feet, degrees or several CRSs), heights in metres, and 1 m cells. Finer rasters are averaged to 1 m. A coarser raster keeps its own resolution, with a warning that small mounds will be missed. A folder of rasters, or one raster over 10 km², is surveyed in tiles like a folder of point clouds. `--input-crs` gives the CRS of rasters that have none, as ASCII grids often do. PDAL is not needed. The raster must be bare earth: a surface model with trees and buildings will be full of false candidates. Where both exist, point clouds are the better input: on the benchmark the USGS 1 m DEM found 51 of 97 mapped mounds in the top 25 candidates per km², against 58 from the ground points of the same areas, with 70% more candidates ([details](docs/VALIDATION.md#dem-products-as-input)).

### What you get

| Output | Open it in |
|---|---|
| `<run>.qgs`: every layer below, styled (local relief over a 16-direction hillshade, top 50 candidates labelled by rank, other views ready to switch on); `<run>.qlr`: the same layers, to drag into a project you already have open | QGIS 3.x or 4.x |
| `views/*.tif`: hillshade, multi-direction hillshade, slope, sky-view factor, openness | QGIS, ArcGIS |
| `candidates.gpkg`: candidate points and footprints with every metric, and a `verdict` column for review | QGIS, ArcGIS |
| `dtm.tif`, `mound_density.tif`, `point_density.tif` (points per m² behind the DTM; where it is low, the terrain there is less certain) | QGIS, ArcGIS |
| `report.html`: map, ranked candidates, cutouts | A browser |
| `candidates.kml`, `.geojson`, `.csv` | Google Earth, web maps, spreadsheets |
| `run_params.json`: settings, thresholds, data source | Reproducing the run |

The QGIS project points to files by relative paths, so open it inside the run folder, or from the run ZIP the app prepares (which also carries the run's answer key). `python -m mayascan.qgis_project runs/RUN` writes one for an older run.

### Reviewing candidates

MayaScan ranks candidates for a person to check. The app's **Review** tab (in Results) goes through them in rank order: each candidate is shown on a 16-direction hillshade, local relief and negative openness, with its height, its area, how it was found, and warnings when a ridge runs on through it (a road or bank, perhaps) or when few ground points lie under it. Click **Mound**, **Not a mound** or **Unsure**, add a note if you like, and the next unreviewed candidate opens.

Verdicts are saved in the run's `candidates.gpkg` (columns `verdict`, `verdict_note`, `reviewed_utc`). The run's QGIS project shows reviewed candidates as stars, diamonds and crosses, and its attribute form has a drop-down for the verdict, so a review can be done or finished in QGIS instead. `python -m mayascan.review runs/RUN` prints how many of the top 10, 25, 50 and 100 candidates were judged mounds: the ranking's precision on your own ground, which no benchmark can give. Rerunning with `--overwrite` replaces the GeoPackage and its verdicts; download them first (CSV, in the tab).

### Building an answer key

Recall and precision need a map of the structures in an area, including the ones the detector misses. The app's **Answer key** tab (in Results) builds one from any run:

1. Choose or create a key file (`runs/answer_keys/<run>.geojson` by default). It belongs to the area, not the run, so it survives reruns.
2. The area is cut into 100 m cells shown in a fixed random order, on local relief, a 16-direction hillshade, or the run's sky-view factor and openness. Click to mark each structure (type: mound, platform, building, linear, other; certain or probable), click a mark to remove it, then mark the cell reviewed.
3. The detector's candidates are hidden unless you show them for a cell; structures marked after that are flagged, so recall can be reported on structures marked blind.
4. Score any run of the same area: in the tab, or `python -m mayascan.answer_key runs/RUN runs/answer_keys/KEY.geojson`. Only reviewed cells count, and every rate is shown next to what random candidates would get.

The key is GeoJSON in WGS84, so it also opens and edits in QGIS, and the run's QGIS project shows it. Treat it like any site record: it holds structure locations.

### The app

```bash
streamlit run app.py
```

The app opens on the bundled demo tile with the **Mound prominence** preset. Click **Run MayaScan** in the sidebar, or choose **Area by bounding box** as the source and enter a box in the United States, the Netherlands, France, Scotland, Wales or Norway. Boxes up to 50 km² and local folders of LAZ/LAS tiles run as tiled surveys, and their merged results open in the same review screens.

### In QGIS

The QGIS plugin adds **MayaScan** to the Processing toolbox: *Find mounds in a DTM raster*, *in a point cloud (LAZ/LAS)* and *in an area (USGS 3DEP, AHN, France, Scotland, Wales, Norway)*. It runs the `mayascan` command installed as above, shows its progress, and adds the run to the open project as one styled group (local relief over a 16-direction hillshade, the other terrain views, the ground point density with thin data in red, and the ranked candidates). For a point cloud without a ground class, tick *Classify ground with SMRF*. It works in QGIS 3.28 and later, including QGIS 4.

```bash
python scripts/build_qgis_plugin.py   # writes dist/mayascan_qgis-<version>.zip
```

In QGIS: *Plugins → Manage and Install Plugins → Install from ZIP*. If QGIS cannot find `mayascan` (it does not see your shell's PATH), give its full path under the algorithm's *Advanced parameters* or set `MAYASCAN_EXE`. `which mayascan` (or `where mayascan` on Windows) prints it.

## Results

Every benchmark scores held-out sites that were not used to design or tune the detector, against a register or map made by others, next to what the same number of random candidates would find:

| Held-out sites | Answer key | Top 10 / km² | Top 25 / km² | Default output | On a known monument, top 10 / km² |
|---|---|---|---|---|---|
| US, 14 sites, 80 mounds | OpenStreetMap | 41% (chance 2%) | 62% (5%) | 70% (10%) | — |
| US fresh, 86 sites, 97 mounds | OpenStreetMap | 66% (3%) | 73% (6%) | 77% (10%) | — |
| Netherlands, 55 sites, 77 barrows | National monument register | 78% (3%) | 90% (6%) | 96% (21%) | ≥ 50% (random 3%) |
| Scotland, 158 sites, 188 cairns and barrows | Scheduled monuments | 62% (3%) | 76% (7%) | 85% (17%) | ≥ 33% (random 2%) |
| Wales, 270 sites, 323 barrows and cairns | Scheduled monuments | 64% (2%) | 72% (4%) | 75% (10%) | ≥ 30% (random 1%) |
| France (spot-check), 21 sites, 24 tumuli | Historic monuments (points of unstated precision) | 50% (2%) | 54% (5%) | 67% (19%) | — |
| Norway, 122 sites, 446 burial mounds and cairns | Riksantikvaren's register | 17% (1%) | 25% (2%) | 52% (12%) | ≥ 12% (random 1%) |

The French spot-check is small and its key places some tumuli 30–40 m off and includes ploughed-out ones ([details](docs/VALIDATION.md#french-tumuli-spot-check)). The last column is a floor on precision: the share of top candidates lying on any registered barrow or cairn monument. Unregistered mounds count against it. The fresh US sites were scored with release 0.4.0. Norway is the hardest case: its burial mounds are mostly under 1 m high on glaciated, rocky ground, where bedrock knolls outrank them; the default output finds half of them, and 82% of those 2 m or higher ([details](docs/VALIDATION.md#norwegian-burial-mounds)).

**US mound benchmark** ([details](docs/VALIDATION.md)): 188 mounds mapped in OpenStreetMap at 27 sites in 12 states, split into tuning and held-out test sites before any detector was designed. A mound counts as found if a candidate lies on it (within its radius plus 10 m, or 25 m of a point marker). The chance column is what the same number of randomly placed candidates would find.

| Held-out test sites (14 sites, 80 mounds) | Found | Chance |
|---|---|---|
| Top 10 candidates per km² | 33/80 = 41% | 2% |
| Top 25 candidates per km² | 50/80 = 62% (95% CI 51–75%) | 5% |
| Default output (429 candidates, ~47 per km²) | 56/80 = 70% | 10% |
| Original LRM detector, default output | 11/80 = 14% | 3% |

**Fresh held-out sites** ([details](docs/VALIDATION.md#fresh-held-out-sites)): every other mound mapped in OpenStreetMap with 3DEP coverage (86 sites, 97 mounds, mostly single named mounds), scored once with release 0.4.0 before anyone looked at them. The top 25 candidates per km² find 71 of 97 (73%, chance 6%) and the default output 75 of 97 (77%, chance 10%). Most misses are effigy mounds.

On the tuning sites the default output finds 63 of 97 (65%, chance 11%). The test sites have now been scored seventeen times, each time after a change was settled on the tuning sites ([details](docs/VALIDATION.md#tuning-and-testing)). Results vary a lot by site: 11 of 15 mapped mounds at Moundville, but 4 of 11 at Casper Bluff.

**Dutch barrows** ([details](docs/VALIDATION.md#dutch-barrows)): a second, independent check in another country, on other LiDAR (AHN), against the national register of protected monuments instead of OpenStreetMap. On the held-out half (55 sites, 77 single-barrow monuments), the current detector finds 69 (90%, chance 6%) in its top 25 candidates per km² and 74 (96%, chance 21%) in its default output, which is dense on heath and dune ground (about 108 candidates per km²). Because barrows outside the register count against it, precision has only a floor: at 10 candidates per km², about half of the candidates on both the tuning and the test sites lie on a registered barrow monument, against 3% for random ones.

**Scottish cairns and barrows** ([details](docs/VALIDATION.md#scottish-cairns-and-barrows)): a third check, on upland and moorland ground, against Historic Environment Scotland's scheduled monuments on the open Scottish LiDAR. On the held-out half (158 sites, 188 single cairns and barrows) the detector finds 143 (76%, chance 7%) in its top 25 candidates per km² and 159 (85%, chance 17%) in its default output; the original LRM detector found 76 (40%). At 10 candidates per km², at least 33% of candidates lie on a scheduled cairn, barrow or mound, against 2% for random ones.

**Mounds on slopes** ([details](docs/VALIDATION.md#mounds-on-slopes)): few mapped mounds sit on slopes, so synthetic mounds 8–16 m across were planted into the real DTMs of the tuning sites. Share found in the default output:

| Slope | 0–3% | 3–7% | 7–12% | 12–20% | 20–35% |
|---|---|---|---|---|---|
| Summits only (previous version) | 83% | 35% | 4% | 5% | 4% |
| With the dome fit (default) | 94% | 80% | 66% | 54% | 43% |

On the held-out test sites the same comparison gives 45% → 78% on 3–7% slopes, 11% → 68% on 7–12%, 4% → 43% on 12–20% and 3% → 24% on 20–35%. The dome fit adds 4–6 candidates per km². Planted linear mounds 28–66 m long gain little from the dome fit, and most on level ground were already found (75 of 84 on the tuning sites). On slopes, the ridge fit raises them from 45 to 105 of 167 on the tuning sites and from 75 to 137 of 235 on the test sites, for 3 more candidates per km² and no loss on mapped or round mounds ([details](docs/VALIDATION.md#linear-mounds-on-slopes)).

![Mound detections at Effigy Mounds National Monument](assets/effigy_detections.png)

*Effigy Mounds National Monument, Iowa, with default settings. Blue: mounds found only by the dome fit, mostly rows of conical mounds along sloping ridge crests that the previous version missed. Orange: candidates found as summits. Green: mounds mapped in OpenStreetMap; none sits on a mound visible in this LiDAR, so the benchmark cannot credit these finds.*

**Sparse point clouds** ([details](docs/VALIDATION.md#sparse-point-clouds)): with the test sites' ground points thinned to 0.5 per m², the default output still finds 53 of 80 mapped mounds (66%, chance 10%), because DTM cells that sparse ground leaves empty are filled from nearby points. Without that fill it found 40 of the 76 still on data.

**Synthetic tile** (15 planted mounds, 8 m radius): 13/15 found with no false positives, against 9/15 for the original detector.

![Hillshade, sky-view factor and negative openness at Effigy Mounds](assets/views_effigy.png)

*Terrain views of the same area. The rows of small dark dots in negative openness are the mound rows. The views do not depend on the detector, so they help a person check its candidates and find what it misses.*

An audit of this project retracted two of its own earlier claims: a "100% recall" result that chance could explain, and a Belize demo built on tiles that turned out to contain no topography. Both problems now have automated checks. The full account is in [docs/VALIDATION.md](docs/VALIDATION.md).

## Limitations

- Candidates are terrain anomalies, not confirmed sites. Expert review and field verification are always required.
- Most candidates are not mounds. At the default output about one in seven is a mapped mound; the rest are natural knolls, levee and road ends, spoil piles, house pads, and mounds nobody has mapped. OpenStreetMap lacks many real mounds (it maps about 30 of Cahokia's), so the measured precision is a floor.
- Effigy mounds are found, if at all, as straight pieces (a linear candidate on a bear's body, a dome on its head); nothing recognises their shape. Linear mounds on steep slopes (over 20%) are still mostly missed, and the planted mounds that measure the gain on slopes are smooth and straight, so real ones will do worse.
- The benchmark's answer key is OpenStreetMap, not a survey. Some markers are misplaced or mark mounds that are gone, and unmapped mounds count against the detector.
- Performance on Maya sites is unmeasured: no public Maya LiDAR comes with a georeferenced map of structures ([details](docs/VALIDATION.md#why-there-is-no-maya-benchmark)). On public NASA G-LiHT DEMs from the Yucatán, the top candidates sit on platforms, but many lower ones are bumps in rough ground; `--mound-min-retention 0.3` drops most of them, along with some small real mounds.
- The score is a height in meters (prominence or fitted dome height), lowered for humps on longer ridges such as road embankments and levees, and for tops with faces far steeper than the ground around them, such as bedrock knolls, and multiplied by the candidate's `likeness` of being a mound (0–1, from a model of its shape fitted on the benchmarks' tuning sites). It ranks candidates; it is not a probability. Mounds built on a narrow ridge crest can be ranked lower too (`--rank-by-height` turns this off). Each candidate also gets a footprint `regularity` (0–1); ranking by it (`--rank-by-shape`) helped on the tuning sites but not on the held-out ones.
- Run neighbouring LAZ/LAS files as one folder (`-i folder/`), not one file at a time: separate runs can miss features on the edges between files.
- `--bbox` downloads cover the United States and its territories (3DEP), the Netherlands (AHN), France (IGN LiDAR HD, where flown), Scotland, Wales and Norway. Not England: its open LiDAR service limits automated requests. Elsewhere, bring your own LAZ/LAS or DTM.

**Responsible use:** coordinates of archaeological features can enable looting. Do not publish precise locations of unprotected sites. In the United States, site locations on federal and tribal land are protected (ARPA, NHPA Section 304), and work near them may call for consultation with the relevant tribes and the State Historic Preservation Office. The HTML report loads map tiles from public servers, which reveals the area being viewed; use `--no-html` for sensitive areas.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch and release workflow and the rules for changing the detector.

```bash
pip install -r requirements-dev.txt && pre-commit install
ruff check .
pytest                        # unit and end-to-end tests
pytest -m "not integration"   # skip tests that need PDAL
python benchmarks/run_synthetic.py
python benchmarks/us_mounds.py --split tune   # downloads about 400 MB of 3DEP data on first run; score --split test only for a final change
python benchmarks/slope_mounds.py --split tune # planted mounds by slope class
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
environment.yml  Conda environment, PDAL included
Dockerfile       Container with the command and the app
CHANGELOG.md     What changed in each version
```

Built with PDAL, NumPy, SciPy, Rasterio, PyProj, Shapely, scikit-learn, Pandas, Matplotlib, and Streamlit. LiDAR data: USGS 3D Elevation Program (public domain).

## Author and license

**James Adelhelm**, software developer. MayaScan is an independent personal project, not affiliated with or endorsed by any employer.

Large language models assisted with prototyping, debugging, testing, and documentation.

Code is [MIT licensed](LICENSE). The demo tile is cropped from USGS 3DEP project `IA_Eastern_3_2019` (ground returns only), courtesy of the U.S. Geological Survey. Reference mound positions and map tiles © OpenStreetMap contributors; the benchmark answer key is available under the [Open Database License](https://opendatacommons.org/licenses/odbl/).
