# Changelog

Recall figures are from the US mound benchmark's held-out test sites at the default output, next to what the same number of random candidates would find. See [docs/VALIDATION.md](docs/VALIDATION.md).

## Unreleased

Data
- `--bbox` works in the Netherlands and Scotland: a box there downloads AHN's 0.5 m DTM (PDOK, CC0) or the Scottish public-sector LiDAR DTMs (Open Government Licence v3.0, newest survey first) and runs on it as a DTM raster, tiled like a 3DEP box when large. `--source auto|3dep|ahn|scotland` (default auto, by the box's location). The source and licence are recorded in `run_params.json`.
- `--bbox` works in France too (`--source france`): IGN's LiDAR HD 0.5 m DTM from the Géoplateforme, in cached 1 km pieces (Licence Ouverte 2.0). A small spot-check measures detection on it (below).
- `--bbox` works in Wales too (`--source wales`): the Welsh Government's 2020–2023 LiDAR DTM (1 m), whole 1 km tiles from DataMapWales' catalogue, newest flight of each square (Open Government Licence v3.0).
- `--bbox` works in Norway too (`--source norway`): Kartverket's national 1 m DTM in cached 1 km pieces (CC BY 4.0). Whether a box is in Norway is asked of Kartverket's municipality lookup, since the Nordic latitudes also hold Sweden and Finland.
- The app's bounding-box source and the QGIS plugin's area tool say so: *Area by bounding box (US, Netherlands, France, Scotland, Wales, Norway)* and *Find mounds in an area (USGS 3DEP, AHN, France, Scotland, Wales, Norway)*; the app's run list names AHN, French, Scottish, Welsh and Norwegian surveys.
- AHN and IGN pieces and Scottish tile windows download four at a time: 9 AHN pieces took 42 s instead of 162 s.
- Every HTML report credits its terrain data in its header and on its map (USGS 3DEP, AHN, IGN LiDAR HD, Kartverket or the British LiDAR's Open Government Licence attribution), and `run_params.json` records the licence.

Detector
- Dome candidates higher than half their radius (flanks over about 38°) are dropped: earth does not stand that steep, and such fits come from boulders, stumps, posts and data-gap edges. No change on the US test sites; planted round mounds on slopes +4 of 190 at 25 candidates per km² on the tuning sites.
- DTM rasters given as input have gaps of up to 50 m² inside their data filled with the nearest value, as MayaScan's own gridding fills cells that sparse ground leaves empty. AHN leaves such gaps under trees, which often grow on barrows. Dutch test sites: 63 of 77 barrows in the top 25 candidates per km² (was 59 of 76; chance 6%).
- Candidates are placed at their highest point instead of their footprint's centroid. On a hill or ridge end carrying a cairn or barrow, the footprint is the hill's and its centroid lay 20–30 m down the slope from the monument. Held-out test sites, top 25 candidates per km²: Welsh 219 of 323 (was 189; chance 4%), Scottish 142 of 188 (was 133; chance 7%), Dutch unchanged, US 49 of 80 (was 51; chance 5%: OpenStreetMap markers at the middle of two large platform mounds, still covered by their candidates' footprints).
- Tops with a face much steeper than the ground around them (bedrock knolls, boulders, quarry faces) rank lower, keeping at least 30% of their height so a tall tumulus with a built face stays near the top; every candidate exports `flank_slope`, and `--rank-by-height` turns this off. Held-out test sites, top 25 candidates per km²: US 50 of 80 (was 49, chance 5%), Dutch 64 of 77 (was 63), Scottish 145 of 188 (was 142), Welsh 219 of 323 (same), Norwegian 104 of 446 (was 86, chance 2%); French tumuli 15 of 24 (was 14) but 12 instead of 14 at 10 per km².
- Candidates are ranked by height × their `likeness` of being a mound (0–1, exported): a logistic model of nine measurements (dome or straight-ridge fit, retention, flank slope, footprint size and regularity, height, ground roughness, through-ridge), fitted on the tuning sites of five benchmarks (`benchmarks/fit_likeness.py`). Held-out test sites, top 25 candidates per km²: Dutch 69 of 77 (was 64, chance 6%), Welsh 231 of 323 (was 219), Norwegian 110 of 446 (was 104), US 50 of 80 (same), Scottish 143 of 188 (was 145), French tumuli 13 of 24 (was 15); planted round mounds 175 of 365 (was 137) and linear 48 of 341 (was 37). `--rank-by-height` ranks without it.
- The likeness is now learned: gradient-boosted trees over 49 features, the candidate's measurements and a description of the terrain within 30 m of its top (how the ground falls away ring by ring and in eight directions, how round it is, how rough and sloped its surroundings are), fitted on the tuning sites of five benchmarks with planted small mounds added so that small, clean mounds are not pushed down (`benchmarks/fit_likeness.py`; the trees ship as `mayascan/likeness_model.json` and run on numpy). Held-out test sites, top 10 candidates per km²: US 37 of 80 (was 33, chance 2%), Dutch 67 of 77 (was 60), Scottish 132 of 188 (was 116), Welsh 208 of 323 (was 206), Norwegian 85 of 446 (was 75), French tumuli 14 of 24 (was 12); at 25 per km² every benchmark the same or better; planted round mounds 197 of 365 (was 175) and linear 93 of 341 (was 48). Fewer top candidates on US roads and buildings (12 instead of 19 of 229).
- Flat-topped, rectangular structures (Maya-like house mounds and platforms) are no longer ranked low: the likeness is also trained on idealized ones planted into the tuning DTMs. Planted platforms 1–3 m high among the top 25 candidates per km² on the US test sites: 81 of 109 (was 57); house mounds 33 of 85 (was 29). On the held-out test sites of the mapped benchmarks the change is within noise (top 25 per km² over five benchmarks 619 of 1,114, was 617; at 10 per km² 522, was 529).

- Terrain views are 3× faster with identical output (the horizon search takes one arctangent per direction and searches directions in parallel; the 16-light hillshade shades one surface): 3.6 s instead of 12.3 s on a 4.9-million-cell raster. With the faster dome fit below, a run on that raster takes about half as long as before.
- Detection is faster: the dome fit transforms the DTM once and fits every radius from it, in parallel (5× faster, same results to float rounding). Detection on a 4.9-million-cell raster took 8.9 s instead of 15.9 s, with the same candidates and the same benchmark results.

Benchmarks
- `benchmarks/maya_labels.py` scores MayaScan against mapped structures on any DTMs: an answer key from the app, or points or polygons as GeoJSON, GeoPackage or shapefile, in any CRS. It uses the benchmarks' rules: a tuning and a test split, recall at 10 / 25 / 50 candidates per km² and in the default output next to chance, precision, and recall by type. `--record` saves the tuning cells for `fit_likeness.py --extra`, which refits the ranking with them. [docs/LABELLING.md](docs/LABELLING.md) is a protocol for a specialist making such labels.
- A planted Maya-structure benchmark (`benchmarks/maya_planted.py`): idealized house mounds and platforms planted into the US benchmark's DTMs or any 1 m DTM (`--dtm`), such as a G-LiHT transect over Yucatán forest. It shows whether such shapes are found and ranked, not how real eroded structures fare.
- A Dutch barrow benchmark (`benchmarks/nl_barrows.py`): 175 single-barrow national monuments from the Cultural Heritage Agency's register, on AHN's DTM, in 110 sites split into tuning and test. Release 0.4.0 on the test half: 58 of 76 barrows in the top 25 candidates per km² (chance 6%), 72 of 76 in the default output (chance 17%).
- The Dutch benchmark also reports a lower bound on precision: the share of top candidates on any registered barrow monument, several-barrow monuments included. Release 0.4.0 on the tuning sites: 39% at 10 candidates per km², against 3% for random candidates.
- A third, fresh held-out split in `us_mounds.py` (`--split fresh`): every other OSM-mapped mound with 3DEP coverage, 87 sites, mostly single mounds. Scored once with release 0.4.0: the top 25 candidates per km² find 71 of 97 mounds (chance 6%) and the default output 75 of 97 (chance 10%). `build_us_mounds_truth.py --add-to` documents how it was built.
- A French tumulus spot-check (`benchmarks/fr_tumuli.py`): 70 single tumuli from the Mérimée register on IGN LiDAR HD, downloaded by MayaScan's own `--bbox` code; 40 sites have LiDAR HD so far. Held-out sites: 15 of 24 in the top 25 candidates per km² (chance 4%), 17 of 24 in the default output (chance 19%). Most misses are ploughed-out tumuli or register points off the mound.
- A Norwegian burial mound benchmark (`benchmarks/no_gravhauger.py`): Riksantikvaren's register of burial mounds and cairns (about 51,000 with outlines, NLOD) on Kartverket's 1 m DTM, a 1-in-30 sample of mound groups in 247 sites split into tuning and test, with recall by the height the register records. The hardest benchmark: on the test half 86 of 446 in the top 25 candidates per km² (chance 2%) and 234 of 446 in the default output (chance 12%); mounds 2 m and over 55% and 82%. Bedrock knolls outrank most burial mounds.
- A Welsh barrow and cairn benchmark (`benchmarks/wales_barrows.py`): 643 scheduled single round barrows and cairns (Cadw, Open Government Licence) on the Welsh Government's 1 m LiDAR DTM, downloaded by MayaScan's own `--bbox` code, in 540 sites split into tuning and test. Test half, scored once at creation: 189 of 323 in the top 25 candidates per km² (chance 4%), 213 of 323 in the default output (chance 10%); at least 23% of the top 10 per km² lie on a scheduled mound monument (random 1%).
- A Scottish cairn and barrow benchmark (`benchmarks/scot_cairns.py`): 918 scheduled single cairns and barrows (Historic Environment Scotland) on the Scottish public-sector LiDAR (cloud-optimised GeoTIFFs read only around each site), 323 sites with data split into tuning and test. On the test half: 133 of 188 in the top 25 candidates per km² (chance 7%), 149 of 188 in the default output (chance 17%); at least 30% of the top 10 per km² lie on a scheduled mound monument (random 2%).

Review
- Re-ranking from your verdicts: after three mounds and three not-mounds, the Review tab can order the rest by a correction of the likeness model fitted on your verdicts, so candidates like your mounds come next (`python -m mayascan.review RUN --adapt` writes `adapted_ranking.csv`). Simulated on the benchmarks' tuning sites with a model that never saw the region and the registers standing in for the reviewer of the top 10 candidates per km², the top 25 per km² find 715 instead of 686 of 1,311 mounds (Welsh 232 instead of 212; `benchmarks/adapt_reviewer.py`). Every run now writes `likeness_features.json`.
- The app's Review tab, the map popups and the HTML report show each candidate's likeness of being a mound and its flank slope, and the Review tab warns when a face is much steeper than the ground around it (possibly bedrock, a boulder or a cut edge).
- A **Review** tab in the app goes through a run's candidates in rank order on hillshade, local relief and negative openness, and records *mound*, *not a mound* or *unsure* with a note. Verdicts are kept in the run's `candidates.gpkg` (new `verdict`, `verdict_note` and `reviewed_utc` columns), where the run's QGIS project shows them with their own symbols and offers a drop-down to set them. `python -m mayascan.review RUN` counts mounds among the top 10 / 25 / 50 / 100 candidates. Labels from the app's earlier labelling form are carried over, and that form now writes the same verdicts.

QGIS
- Each run's QGIS project has a hidden *Ground points per m²* layer that shows where the DTM rests on thin data (red under about 1 point per m², clear from 2).
- The plugin's point-cloud tool can classify ground with SMRF, for files without a ground class.

Docs
- A shorter README for new users: what it does, a quick start, how it works, results and limitations. Every input, output and review workflow is now in `docs/USAGE.md`. New screenshots of the app, the review screen and the HTML report.

## 0.4.0 (2026-12-10)

Project
- Tested on Python 3.10–3.14. Pull requests, a pre-commit setup (ruff, a guard against committing LiDAR) and a written workflow in CONTRIBUTING.md. Between releases `main` reports the next version with `.dev0`.
- CI runs the QGIS plugin in a headless QGIS and opens each run's `.qgs` and `.qlr` (`scripts/check_qgis.py`).

Detection
- Linear mounds on slopes: a straight ridge piece is fitted like the dome, in 8 orientations, and a crest that ends within 70 m becomes a candidate (`detected_by` = linear, with `linear_m` and `crest_length_m` exported). Roads, levees and long natural ridges run on and are left out. Planted linear mounds on slopes found at the default output: 39 → 102 of 165 on the tuning sites and 76 → 139 of 235 on the held-out test sites (10th scoring), for 2–3 more candidates per km². Mapped mounds at every budget and planted round mounds are unchanged; the test sites' default output still finds 57 of 80 (chance 9%), now with 395 candidates. Linear candidates rank at 0.3 of their height. `--mound-linear-fit 0` turns this off.
- Runs from point clouds write `point_density.tif` (points per m² behind the DTM, mosaicked in surveys), and every candidate exports `point_density` at its peak, so candidates on thin data (under canopy, older LiDAR) can be told apart. Ranking is unchanged.
- `--resolution-m` other than 1 m prints a note: on the tuning sites 0.5 m and 2 m DTMs found 50 and 48 of 97 mapped mounds in the top 25 candidates per km², against 58 at 1 m (chance 6%).
- VALIDATION.md measures the USGS 3DEP 1 m DEM as input: on the tuning sites it finds 51 of 97 mapped mounds in the top 25 candidates per km² (chance 6%), against 58 from the ground points, with 658 candidates instead of 389. The README now recommends point clouds where both exist.
- A classified LAZ/LAS file is gridded from its ground class (2), not the lowest of all its points, which kept roofs and low vegetation. Measured on the tuning sites with every point class: the top 25 candidates per km² find 58 of 97 mapped mounds instead of 14 (chance 6%), with 389 candidates instead of 2,520. Files without a classification are still gridded from all points (noise removed), with a warning to try `--try-smrf`. Downloads and the benchmark are unchanged.
- `--all-classes` downloads no longer keep noise points (the filter that was meant to drop them kept every point), and SMRF no longer fails on datasets that store a return number of 0.
- The app's SMRF box is off by default: on classified data the provider's ground class did better than SMRF (58 against 52 of 97 at 25 per km², with 389 against 547 candidates).
- Sparse ground no longer breaks detection. Where ground points are sparse (older LiDAR, ground under dense canopy), DTM cells with no point within 1.4 cells take the lowest point within 2.3 cells; empty cells in dense data (cliff faces, buildings, water) stay empty. With the tuning sites' ground thinned to 0.5 points per m², the default output finds 59 of 97 mapped mounds instead of 39 of 93; on the held-out test sites 53 of 80 instead of 40 of 76 (11th scoring, chance 10%). At full density the test sites' default output still finds 57 of 80 (chance 10%) with 429 candidates instead of 395, and the top 10 / 25 / 50 per km² find 33 / 51 / 55 instead of 34 / 51 / 57, mostly from wooded patches of sparse ground the detector used to skip. `--no-sparse-fill` gives the previous DTM. Gridding takes about twice as long.
- The ridge fit runs its 8 orientations on all cores (about 1 s per km² instead of 4, same results); a survey's tile processes share the cores between them.
- `through_ridge` no longer reads past the edge of the data, so a tiled survey again gives exactly the candidates of one run.
- `slope_mounds.py` counts a planted linear mound as found anywhere along its crest, not only near its centre; linear-mound recall was undercounted (level ground, tuning sites: 75 of 84 found, not 59).
- Candidates that are humps on a longer ridge (road or rail embankments, levees, field banks) now rank lower; none is dropped, and `--rank-by-height` restores the previous order. On the held-out test sites (8th and 9th scorings) the top 10 / 25 / 50 candidates per km² find 34 / 51 / 57 of 80 mapped mounds (chance 2 / 5 / 10%), against 32 / 51 / 57 ranked by height, and a quarter fewer of the top 50 per km² sit on mapped roads, rails and buildings (23 of 448 against 30). The default output is unchanged: 57 of 80 (chance 9%). It costs one planted linear mound in 250–340 on slopes, where part of a long crest reads as a ridge.
- Every candidate records `through_ridge`: whether a ridge runs on through it past both ends of its footprint, as road and rail embankments, levees and field banks do. Exported in CSV, GeoJSON and GeoPackage; the app's map flags values over 0.5 as a possible road or bank.
- `us_mounds.py` counts top candidates on mapped roads, railways and buildings (OpenStreetMap, cached), a direct measure of junk: 2–3% on the tuning sites, against 6% for random placement.
- `us_mounds.py` also scores a footprint rule: a mound counts as found when it lies inside a candidate's outline grown by 10 m, with chance scored the same way. OpenStreetMap marks some large mounds off their summits; on the tuning sites this rule gives 52 / 67 / 73% at 10 / 25 / 50 candidates per km² (chance 4 / 8 / 14%), against 41 / 60 / 69% (chance 3 / 6 / 11%) for the stricter point rule, which stays the headline. `slope_mounds.py --rank-by-height` and `us_mounds.py`'s `prominence-height` score the previous ranking.

QGIS
- A QGIS plugin (`qgis_plugin/`, packaged by `scripts/build_qgis_plugin.py`): find mounds in a DTM raster, a LAZ/LAS file or a US area from the Processing toolbox, with progress and cancel, and the styled run added to the open project. It runs the separately installed `mayascan` command, so QGIS's own Python needs nothing extra. Run headless in QGIS 3.40 and 4.4.

Output
- Each run writes `<run>.qgs`, a QGIS project with the terrain views, candidates and answer key already styled, using relative paths. Loaded and rendered in QGIS 3.40 and 4.4. The app's run ZIP includes it and the answer key it uses. `python -m mayascan.qgis_project RUN` adds one to an older run. A `<run>.qlr` layer definition with the same styled layers adds a run to a project that is already open (drag it onto the map).

Review
- Answer keys: an **Answer key** tab in the app to mark structures cell by cell over a run's terrain, blind to the detector by default, and to score runs against the key (recall and precision inside reviewed cells, next to chance). `python -m mayascan.answer_key RUN KEY` scores from the command line. Needs `plotly` (now in the `app` extra).

Input
- DTM rasters as input: `-i dtm.tif` (also `.vrt`, `.img`, `.asc`) or a folder of them, warped to metres on the usual grid, averaged from finer data, surveyed in tiles when large. No PDAL needed. `--input-crs` for rasters without a CRS. The app accepts them too.
- A TerraScan FastBinary file named `.laz` (as NASA G-LiHT publishes its ground points) is recognised and explained, instead of PDAL's "invalid file signature".

Detection
- Every mound candidate records its height (`relief_m`) and a footprint `regularity` (0–1: solidity² × how near the top sits to the footprint's midline), in the CSV, GeoJSON, GeoPackage, reports and app.
- `--rank-by-shape` ranks candidates by height × regularity. It found more mapped mounds on the tuning sites but slightly fewer on the held-out test sites, so ranking by height stays the default. See [docs/VALIDATION.md](docs/VALIDATION.md#ranking-by-footprint-regularity).

- `--mound-min-retention` drops narrow bumps in rough ground (karst, tree throws). Off by default: at 0.3 it drops a quarter to half of the candidates on a Maya transect (depending on the DTM), but also 1 in 9 planted round mounds, mostly small ones on slopes. Every candidate's `retention` is exported.

Benchmarks
- `us_mounds.py --detectors prominence-rough` and `slope_mounds.py --min-retention` score the rough-ground filter.
- `us_mounds.py --detectors prominence-shape` and `slope_mounds.py --rank-by-shape` score the regularity ranking.

## 0.3.0 (2026-12-09)

Detection
- Mounds are found by topographic prominence: how far the ground drops from a summit before it joins higher ground. Held-out recall 68% against 9% for random candidates, up from 15% for the local relief model.
- Mounds on slopes are found by fitting a dome above the local surface. Rows of conical mounds on sloping ridge crests at Effigy Mounds are now detected. Linear mounds on slopes are still mostly missed.
- Results no longer depend on where a raster or survey tile ends: DTM grids are snapped to whole cells, PDAL's search radius can no longer tie, and nodata beyond the edge of the data is treated like the raster edge. Held-out recall 71% against 9%.

Data and scale
- Areas over 10 km² are surveyed in overlapping tiles and merged into one candidate list, one report, and DTM and terrain-view mosaics.
- A folder of LAS/LAZ files is surveyed as one area (`-i folder/`).
- Files in feet (such as US State Plane), in degrees, or in a mix of coordinate systems are converted to metres.
- Survey tiles run in parallel (`--jobs`), and interrupted surveys continue where they stopped (`--resume`).
- The app runs large boxes and folders as surveys and opens their results.

Installation
- `environment.yml` installs everything, PDAL included, with conda. A Dockerfile runs the command and the app with nothing else installed.
- `mayascan --version`, and a clear message with install instructions when PDAL is missing.

Benchmarks
- `benchmarks/us_mounds.py`: 188 mounds mapped at 27 US sites, split into tuning and held-out test sites.
- `benchmarks/slope_mounds.py`: synthetic mounds planted into real DTMs by slope class.

## 0.2.0 (2026-12-08)

- `mayascan --bbox` streams USGS 3DEP ground points for any US area.
- Terrain views as GeoTIFFs: hillshade, multi-direction hillshade, slope, sky-view factor, openness.
- GeoPackage export of candidate points and footprints.
- Installable `mayascan` command.

## 0.1.0

- Local relief model detector, Streamlit app, HTML and Markdown reports.
- The Belize demo and the early recall claims were retracted in December 2026; see [docs/VALIDATION.md](docs/VALIDATION.md).
