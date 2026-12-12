# Using MayaScan

The [README](../README.md) has the quick start. This page covers every kind of input, what a run writes, and how to review its candidates. The method and its parameters are in [METHODS.md](METHODS.md), and how well it works in [VALIDATION.md](VALIDATION.md).

## Any area in the United States

```bash
# See which USGS 3DEP datasets cover a box (min_lon,min_lat,max_lon,max_lat)
mayascan --bbox -91.192,43.088,-91.177,43.097 --list-datasets

# Download, process, and report (about 35 seconds for this 1.2 km² box)
mayascan --bbox -91.192,43.088,-91.177,43.097 --name effigy
```

MayaScan picks the best 3DEP dataset for the box and streams only its ground points. Downloads are cached in `~/.cache/mayascan`, so reruns with other settings skip the download. `--dataset NAME` picks a specific survey.

Boxes are limited to 10 km² by default; `--max-area-km2` raises the limit. Larger boxes are processed in 2 km tiles with 200 m overlap on one grid and merged into one set of candidates, one report, and DTM and terrain-view mosaics (`dtm.vrt`, `views/*.vrt`) that open as single layers in QGIS. Candidates near tile edges are measured exactly as in one large raster, and each is reported once.

```bash
mayascan --bbox -91.20,43.08,-91.16,43.12 --name effigy_nm --max-area-km2 20   # 14 km², 6 tiles
```

Tiles run in parallel, by default on half the cores and at most 4 at once (`--jobs N`; each 2 km tile needs about 1.2 GB of memory). With 4 jobs the 14 km² survey above takes about a minute once its downloads are cached. If a survey is interrupted or some tiles fail, rerun the same command with `--resume`: finished tiles are reused when the settings match.

## The Netherlands, France, Scotland, Wales and Norway

```bash
mayascan --bbox 5.760,52.040,5.775,52.050 --name veluwe       # AHN 0.5 m DTM, about a minute for 1.1 km²
mayascan --bbox 1.000,44.000,1.012,44.008 --name quercy       # IGN LiDAR HD 0.5 m DTM, about 35 s for 0.9 km²
mayascan --bbox -3.640,57.560,-3.625,57.570 --name moray      # Scottish public-sector LiDAR DTM
mayascan --bbox -3.420,51.860,-3.405,51.870 --name brecon     # Welsh Government LiDAR 1 m DTM
mayascan --bbox 10.462,59.378,10.478,59.388 --name borre      # Kartverket 1 m DTM, about 30 s for 1.1 km²
```

The box's centre decides the source; `--source ahn|france|scotland|wales|norway|3dep` overrides it. Each national DTM is resampled to MayaScan's 1 m grid and run as a DTM raster, with the same size limit and tiling as 3DEP boxes. Pieces and tiles download four at a time and are cached.

| Country | Data | Licence and credit |
|---|---|---|
| Netherlands | AHN 0.5 m DTM, from PDOK in 1 km pieces | CC0 |
| France | IGN LiDAR HD 0.5 m DTM (MNT), from the Géoplateforme in 1 km pieces; not yet flown everywhere (a box without it stops with a message) | Licence Ouverte 2.0, credit *IGN LiDAR HD* |
| Scotland | Scottish Remote Sensing Portal DTMs, newest survey first, older surveys filling gaps | Open Government Licence v3.0 |
| Wales | Welsh Government 2020–2023 LiDAR DTM (1 m), whole 1 km tiles listed in DataMapWales' catalogue | Open Government Licence v3.0 |
| Norway | Kartverket's national 1 m DTM in 1 km pieces (whether a box is in Norway is asked of Kartverket's municipality lookup) | CC BY 4.0, credit *© Kartverket* |

The UK data need the attribution *Contains public sector information licensed under the Open Government Licence v3.0*. The source, tiles and licence are recorded under `source` in `run_params.json` and credited in the HTML report. England is not covered: its open LiDAR service limits automated requests.

## A local LAZ/LAS file, or a folder of tiles

```bash
mayascan -i data/lidar/sample.laz --name demo
mayascan -i path/to/delivery/ --name site_survey
```

A folder is surveyed whole: every `.laz` and `.las` file in it and its subfolders is read, their combined extent is cut into 2 km tiles with 200 m overlap (`--tile-km` to change), and each tile gathers its points from whichever files reach it. A mound on the boundary between two files is measured from both and reported once, so run neighbouring files as one folder, not one at a time.

Files in feet (such as US State Plane deliveries), in degrees, or in a mix of coordinate systems are converted to metres in the UTM zone of the data. Every file needs a coordinate system in its header. Classified input is gridded from its ground class (2); files with no classification are gridded from the lowest of all their points, and `--try-smrf` classifies ground first.

Candidates are reported down to 0.3 m of height. `--mound-min-prominence 0.5` gives a shorter list of clearer features, 0.2 looks for lower mounds.

## A DTM raster, or a folder of them

```bash
mayascan -i dtm.tif --name site_dtm
mayascan -i path/to/dtm_tiles/ --name region --input-crs EPSG:27700
```

Many archives publish LiDAR only as a bare-earth DTM (GeoTIFF, `.vrt`, `.img`, `.asc`). MayaScan puts it on the grid a point cloud would get: projected metres, heights in metres, 1 m cells. Finer rasters are averaged to 1 m; a coarser raster keeps its resolution, with a warning that small mounds will be missed. `--input-crs` gives the CRS of rasters that have none, as ASCII grids often do. PDAL is not needed.

The raster must be bare earth: a surface model with trees and buildings will be full of false candidates. Where both exist, point clouds are the better input: on the US benchmark the USGS 1 m DEM found 51 of 97 mapped mounds in the top 25 candidates per km², against 58 from the ground points of the same areas ([details](VALIDATION.md#dem-products-as-input)).

## What a run writes

| Output | Open it in |
|---|---|
| `<run>.qgs`: every layer below, styled (local relief over a 16-direction hillshade, top 50 candidates labelled by rank, other views ready to switch on); `<run>.qlr`: the same layers, to drag into an open project | QGIS 3.x or 4.x |
| `views/*.tif`: hillshade, multi-direction hillshade, slope, sky-view factor, openness | QGIS, ArcGIS |
| `candidates.gpkg`: candidate points and footprints with every measurement (height, likeness, flank slope, regularity, through-ridge…), and a `verdict` column for review | QGIS, ArcGIS |
| `dtm.tif`, `mound_density.tif`, `point_density.tif` (ground points per m² behind the DTM; where it is low, the terrain is less certain) | QGIS, ArcGIS |
| `report.html`: map, ranked candidates, cutouts | A browser |
| `candidates.kml`, `.geojson`, `.csv` | Google Earth, web maps, spreadsheets |
| `run_params.json`: settings, thresholds, data source | Reproducing the run |

The QGIS project points to files by relative paths, so open it inside the run folder, or from the run ZIP the app prepares. `python -m mayascan.qgis_project runs/RUN` writes one for an older run.

## The app

```bash
streamlit run app.py
```

The app opens on the bundled demo tile. Click **Run MayaScan** in the sidebar, or choose **Area by bounding box** and enter a box in any of the countries above. Boxes up to 50 km² and local folders of LAZ/LAS tiles run as tiled surveys, and their merged results open in the same screens.

![The app after a run of the demo tile: settings in the sidebar, results with the candidate map](../assets/app.png)

## Reviewing candidates

MayaScan ranks candidates for a person to check. The app's **Review** tab (in Results) goes through them in rank order: each is shown on a 16-direction hillshade, local relief and negative openness, with its height, area, how it was found, its likeness of being a mound and its flank slope, and warnings when a ridge runs on through it (a road or bank, perhaps), when a face is much steeper than the ground around it (bedrock, a boulder or a cut edge, perhaps) or when few ground points lie under it. Click **Mound**, **Not a mound** or **Unsure**, add a note if you like, and the next unreviewed candidate opens.

Once you have called at least three candidates mounds and three not mounds, an **Order** switch appears: *Learned from your verdicts* re-ranks the rest so that candidates like the ones you called mounds come up next, and ones like those you rejected go down (a correction of the likeness model fitted on your verdicts; it learns your ground and the kind of mound you are looking for). The counts of mounds among the top candidates always use the original ranking. `python -m mayascan.review runs/RUN --adapt` writes the same order to `adapted_ranking.csv`. Runs keep what the model read about each candidate in `likeness_features.json` for this.

Verdicts are saved in the run's `candidates.gpkg` (columns `verdict`, `verdict_note`, `reviewed_utc`). The run's QGIS project shows reviewed candidates as stars, diamonds and crosses, and its attribute form has a drop-down for the verdict, so a review can be done or finished in QGIS. `python -m mayascan.review runs/RUN` prints how many of the top 10, 25, 50 and 100 candidates were judged mounds: the ranking's precision on your own ground, which no benchmark can give. Rerunning with `--overwrite` replaces the GeoPackage and its verdicts; download them first (CSV, in the tab).

## Building an answer key

Recall and precision need a map of the structures in an area, including the ones the detector misses. The app's **Answer key** tab (in Results) builds one from any run:

1. Choose or create a key file (`runs/answer_keys/<run>.geojson` by default). It belongs to the area, not the run, so it survives reruns.
2. The area is cut into 100 m cells shown in a fixed random order, on local relief, a 16-direction hillshade, or the run's sky-view factor and openness. Click to mark each structure (type: mound, platform, building, linear, other; certain or probable), click a mark to remove it, then mark the cell reviewed.
3. The detector's candidates are hidden unless you show them for a cell; structures marked after that are flagged, so recall can be reported on structures marked blind.
4. Score any run of the same area: in the tab, or `python -m mayascan.answer_key runs/RUN runs/answer_keys/KEY.geojson`. Only reviewed cells count, and every rate is shown next to what random candidates would get.

The key is GeoJSON in WGS84, so it also opens and edits in QGIS. Treat it like any site record: it holds structure locations.

[LABELLING.md](LABELLING.md) is a protocol for a specialist building a key that MayaScan can be measured and trained on.

### Scoring and training on mapped structures

`benchmarks/maya_labels.py` scores MayaScan against structures mapped on any 1 m DTMs. The labels can be an answer key, or points or footprint polygons as GeoJSON, GeoPackage or shapefile.

The labelled area is split into tuning and test cells (200 m, fixed by position). The script prints, next to chance:
- recall among the top 10, 25 and 50 candidates per km² and in the default output;
- precision;
- recall by structure type.

`--certain-only` and `--blind-only` limit recall to structures marked certain, or marked with the candidates hidden.

`--record FILE` saves the tuning cells' candidates. `python benchmarks/fit_likeness.py --extra maya=FILE` then refits the ranking with them as a further benchmark. It also reports how they rank when left out.

```bash
python benchmarks/maya_labels.py --dtm runs/transect/dtm.tif --labels structures.shp --split tune
python benchmarks/maya_labels.py --dtm runs/transect/dtm.tif --labels structures.shp --record ~/maya_tune.json
python benchmarks/fit_likeness.py --extra maya=$HOME/maya_tune.json --no-write
```

## In QGIS

The QGIS plugin adds **MayaScan** to the Processing toolbox: *Find mounds in a DTM raster*, *in a point cloud (LAZ/LAS)* and *in an area (USGS 3DEP, AHN, France, Scotland, Wales, Norway)*. It runs the `mayascan` command, shows its progress, and adds the run to the open project as one styled group. For a point cloud without a ground class, tick *Classify ground with SMRF*. It works in QGIS 3.28 and later, including QGIS 4.

```bash
python scripts/build_qgis_plugin.py   # writes dist/mayascan_qgis-<version>.zip
```

In QGIS: *Plugins → Manage and Install Plugins → Install from ZIP*. If QGIS cannot find `mayascan` (it does not see your shell's PATH), give its full path under the algorithm's *Advanced parameters* or set `MAYASCAN_EXE`. `which mayascan` (or `where mayascan` on Windows) prints it.

## Ranking options

By default candidates are ranked by height × likeness of being a mound, with humps on longer ridges (roads, levees, field banks) and tops with faces much steeper than their ground moved down ([METHODS.md](METHODS.md#scoring)). Every candidate is still reported; only the order changes.

- `--rank-by-height` ranks by height alone.
- `--rank-by-shape` also multiplies by footprint regularity; it helped on the tuning sites but not on the held-out ones.
- `--mound-min-retention 0.3` drops bumps that lose most of their relief when smoothed (rough ground, tree throws), along with some small real mounds.
- `--detector lrm` runs the original Local Relief Model detector.
