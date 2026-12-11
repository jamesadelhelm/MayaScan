# Methods and parameters

## How it works

0. **Data (with `--bbox`)** — MayaScan downloads the public index of USGS 3DEP point cloud boundaries ([hobuinc/usgs-lidar](https://github.com/hobuinc/usgs-lidar), cached for 30 days), picks the dataset that covers the most of the box, preferring the newest and then the densest, and streams only the points inside the box from the `usgs-lidar-public` Entwine Point Tile bucket with PDAL. By default it keeps only USGS-classified ground points (class 2), reprojects to the UTM zone of the box centre, and caches the LAZ so reruns are fast. SMRF is skipped on this ground-only data because reclassifying it can remove mound tops. `--all-classes` keeps every class except noise (7, 18) and runs SMRF instead. The dataset name, URL, year, box and coverage are recorded under `source` in `run_params.json`. A box whose centre is in the Netherlands, France, Scotland, Wales or Norway downloads that country's bare-earth DTM instead (`--source` overrides): AHN's 0.5 m DTM from PDOK's coverage service in cached 1 km pieces, IGN's LiDAR HD 0.5 m DTM from the Géoplateforme's raw-data WMS (`image/geotiff`, float metres) in cached 1 km pieces rewritten with their EPSG code (2154), or the Scottish Remote Sensing Portal's DTM tiles (cloud-optimised GeoTIFFs; only the window inside the box is read), taking whole surveys in order of preference (the national programme, then phases 6 to 1, then local surveys) until their grid squares cover the box, or the Welsh Government's 1 m DTM tiles listed in DataMapWales' WFS tile catalogue (cached for 30 days; the newest flight of each 1 km square), or Kartverket's national 1 m DTM from its coverage service (WCS 1.0.0) in cached 1 km pieces, where the service's 0 fill for sea and ground beyond Norway becomes nodata. Whether a box in the Nordic latitudes is in Norway is asked of Kartverket's municipality lookup. The pieces are mosaicked onto the 1 m grid in the national CRS (RD New, Lambert-93, British National Grid, UTM 33N) and processed as a DTM raster; source, tiles and licence go under `source` in `run_params.json`.

   **Large areas.** A box over 10 km², any box given `--tile-km`, and any folder given to `-i` is surveyed in tiles ([`survey.py`](../mayascan/survey.py)):
   - The area is cut into square tiles (2 km by default) on one grid: for a box, its envelope in the UTM zone of its center; for a folder, the union of the files' header extents in the files' own CRS when they share one projected CRS in metres, otherwise in the UTM zone of the data's center. Every file must have a CRS in its header.
   - **Units.** Coordinates in feet or degrees, and files in different CRSs, are reprojected with PDAL to that UTM zone. Heights are converted to metres using the unit of the file's vertical CRS (for example NAVD88 height in US survey feet) or, when there is none, the unit of its horizontal CRS, as in nearly all state and national deliveries. A single input file is converted the same way before gridding. Each conversion is logged and recorded in `run_params.json`. The bundled Iowa tile, converted to Iowa North State Plane with heights in US survey feet, gives the same candidates (within 2 cm) as the original in metres.
   - Each tile's points are taken with 200 m of overlap on every side and gridded with fixed bounds, so all tile DTMs line up cell for cell. For a box they are downloaded and reprojected to the zone, and one dataset is used wherever it covers at least half a tile, so tiles do not switch between surveys. For a folder they are cropped with PDAL from every file whose extent reaches the tile and merged into one temporary LAZ, which is deleted once the tile's DTM is built. Splitting the synthetic test tile into four files gives the same candidates, to the centimetre, as surveying it whole, and a survey of the bundled Iowa tile in 300 m tiles gives exactly the candidates of a single run. That rests on three rules that apply to every run: DTM grids are snapped to whole cells (the header extent padded by one cell, since headers are often rounded); PDAL takes points within 1.41421 cells of each cell centre, just under its default √2, because centimetre coordinates often sit exactly on the √2 circle and floating-point rounding would otherwise decide them differently for different grid origins; and nodata connected to the raster border (beyond the edge of the data) is treated exactly like the raster edge by the edge buffer, the prominence search and the dome fit, whose windows must lie inside the data.
   - Each tile runs the terrain views and the prominence detector. A candidate is kept only by the tile whose core (the tile without its overlap) contains it, so every place belongs to exactly one tile. The overlap is wider than the 150 m prominence window, so candidates near tile edges are measured as in one large raster.
   - The kept candidates are renumbered by score, clustered together, and exported once for the whole area. The DTM, LRM, density raster and every terrain view are mosaicked as GDAL VRTs of the tile cores. The HTML report's cutouts are read from these mosaics.
   - Tiles without points (open water, gaps between files or in 3DEP coverage) are skipped and listed in `run_params.json` with each tile's source, coverage and candidate count. A folder survey also lists every input file with its point count and extent.
   - Tiles are processed in parallel worker processes (`--jobs`), each logging to `tiles/<tile>/process.log`. The merged output is the same whatever the number of jobs and whichever tile finishes first. Each finished tile saves its candidates to `tile_result.json`, tagged with a hash of the settings, data source and grid, and `--resume` reuses only tiles whose tag matches. A tile that fails with an unexpected error is recorded as failed, and the survey finishes without it.
   - Surveys use the prominence detector only, because the LRM detector's thresholds are percentiles of each tile.

1. **Point cloud QC** — PDAL reports estimated point density. For all-return data MayaScan warns below 4 pts/m², more strongly below 1 pt/m². For ground-only data the thresholds are 1 and 0.25 ground pts/m². Both scale with the DTM cell area. It aborts if under 5% of the DTM is populated, and warns if the tile looks height-normalized (see [VALIDATION.md](VALIDATION.md)).

2. **Ground model** — PDAL builds a DTM at the requested resolution (default 1 m/px, which the detector was tuned for; 0.5 m and 2 m both did worse, see [VALIDATION.md](VALIDATION.md#dtm-resolution)) from the lowest point within 1.41421 cells of each cell centre. A classified file (any class other than 0 and 1) is gridded from its ground class (2) only; the lowest of all points would keep roofs, and low vegetation wherever the canopy hides the ground. A file that was never classified is gridded from all its points except noise (classes 7 and 18), with a warning to try `--try-smrf` ([VALIDATION.md](VALIDATION.md#point-classes)). Where ground points are sparse (older LiDAR, or ground under dense canopy) some cells have no point that close; they take the lowest point within 2.26 cells instead, but only where the cells around them average under 0.8 points per cell. In dense data an empty cell marks a cliff face, building or water and stays empty. Unfilled, the gaps of sparse ground cut the data into pieces and keep summits out: at half a ground point per m², a third of the benchmark's mounds were lost ([VALIDATION.md](VALIDATION.md#sparse-point-clouds)). `--no-sparse-fill` turns this off. The same pass writes `point_density.tif`, the points per m² around each cell (smoothed over about 5 m), and every candidate records `point_density` at its peak: below about one point per m² the DTM there rests on few points, so a candidate is less certain, as at the wooded bluffs where filling sparse ground added candidates ([VALIDATION.md](VALIDATION.md#sparse-point-clouds)). Runs from DTM rasters have neither. If `--try-smrf` is set, PDAL's SMRF classifier reclassifies ground first (noise removed, and return numbers of 0, which some datasets store, set to 1 so SMRF accepts them). SMRF parameters (`--smrf-scalar`, `--smrf-slope`, `--smrf-threshold`, `--smrf-window`) can be tuned for non-standard terrain.

   **From a DTM raster instead (`-i dtm.tif` or a folder of rasters).** Steps 1–2 are replaced by a warp onto the same grid: the raster's own CRS if it is projected in metres, otherwise the UTM zone of the data's center; heights scaled to metres by the vertical CRS unit, or else the horizontal unit; cells on whole multiples of the resolution. Rasters finer than the requested resolution are averaged into each cell; others are interpolated bilinearly. A raster more than 1.5 times coarser than the requested resolution keeps its own (the detector was tuned on 1 m DTMs and small mounds are then missed). The warp uses exact coordinate transforms and reads a margin around each tile, so a tiled survey of rasters gives the same DTM cell for cell, and the same candidates, as one large raster. Overlapping rasters: the first in file-name order wins. Gaps of up to 50 m² inside the data (where the raster has no ground point: under trees, posts and benches) take the nearest value, as MayaScan's own gridding fills cells that sparse ground leaves empty; larger gaps (buildings, water) and gaps reaching a tile's edge stay empty. The point density check does not apply. Interpolated DEM products rank less well than a DTM made from the points: they cover buildings, water and cliff faces that a point DTM leaves empty, and their smoother surface lets more low bumps through ([VALIDATION.md](VALIDATION.md#dem-products-as-input)).

3. **Mound detection (default: `--detector prominence`)**, in [`mounds.py`](../mayascan/mounds.py):
   - **Summits.** The DTM is smoothed with a 1 m Gaussian. Every local maximum at least 10 m from the tile edge and 2 cells from nodata is a candidate summit. A summit defers to any higher cell within 10 m.
   - **Prominence.** Each summit's prominence is how far the ground must drop from its top before it joins higher ground, searched within 150 m (capped at 15 m). Lowering a water level from the summit, its "island" escapes once it touches higher ground or the window edge; the level where that happens is found by bisection to 2 cm.
     - A mound on a terrace or plain has a closed contour, so its prominence is close to its height.
     - A bluff spur or ridge nose connects straight back to higher ground, so its prominence is near zero. This is what separates mounds from the bluff edges that dominate a local relief model.
     - A cheap check discards summits that cannot reach the minimum prominence before the full measurement.
   - **Footprint.** The footprint is the contour at half the prominence, traced at sub-pixel accuracy. It is exported as a polygon, and its area, elongation, compactness and solidity are recorded.
   - **Why summits are not enough.** Prominence shrinks on hillslopes and ridge crests, because the saddle on the uphill side rises. A 1 m, 10 m-wide mound keeps about 0.65 m on a 2% grade and 0.3 m on 6%, and a small mound on steeper ground is not a summit at all.
   - **Dome fit.** Around every cell, a quadratic surface plus a round dome is fitted by least squares within 2.5 dome radii, for dome radii of 3, 4, 6, 8 and 11 m:

     z = a + bx + cy + dx² + exy + fy² + H · cos²(πr / 2R) for r < R

     The quadratic absorbs the slope, ridge or valley the mound sits on, and H is the mound's height above it. Each coefficient is a correlation with a fixed kernel, so the whole raster is fitted with seven FFT correlations per radius. For each cell, the radius with the largest t-statistic of H is kept.
   - **Accepting a dome.** A dome counts only if H is at least `--mound-dome-fit` (default 6) times the residual standard deviation of the fit. Bluff edges, gully heads, tree throws and rough ground fit the template poorly and fail this test. A smooth mound on a slope passes it easily. A dome higher than half its radius (flanks steeper than about 38°) is not taken either: earth does not stand that steep, and such fits come from boulders, stumps, posts and the edges of gaps in the data. Local maxima of H that pass, and are at least 12 m from nodata and the edge, are dome peaks.
   - **Merging.** A dome peak within 8 m of a summit describes the same mound: the summit records the dome height. Other dome peaks become new candidates, marked `detected_by = dome`, outlined at half their height above a quadratic fitted to the ring outside the dome.
   - **Linear mounds (ridge fit).** The same least-squares fit is made with a straight piece of ridge instead of a dome: level along its crest for 10 m each way, cos² across with a half-width of 3, 5 or 7 m, in 8 orientations 22.5° apart, on a quadratic surface. The regressors are made orthonormal over the window, so each fit costs eight correlations, all sharing one Fourier transform of the DTM block. Local maxima of the ridge height (one per 15 m) that pass `--mound-linear-fit` (default 6, as for domes), stand 0.3–2 m high and are away from the edge are followed along their crest, up to 12° off the fitted orientation. Where the ridge fitted at that orientation falls below 40% of the peak's height, the crest ends; if both ends are within 70 m in total, and no summit or dome lies within 8 m of the crest, it becomes a candidate marked `detected_by = linear`, outlined at half its height above a quadratic fitted to the ground beside the crest. It records `linear_m` (the fitted height) and `crest_length_m`. Crests that run on (roads, levees, field banks, natural ridges), or that reach a place with no fit (the edge of the data), are not taken. Taller short ridges are mostly terrace edges and spurs, and built linear mounds are low, hence the 2 m limit.
   - **Height and output.** A candidate's height (`relief_m`) is the largest of prominence, accepted dome height and linear ridge height, in meters. Candidates with height ≥ `--mound-min-prominence` (default 0.3 m) are reported. Every candidate also records its fitted dome height and radius. A density raster of the footprints feeds clustering.
   - **Rough ground (`--mound-min-retention`, off by default).** Each candidate records its retention: the share of its local relief (the DTM minus the DTM smoothed at 8 m) that its top keeps when the DTM is smoothed at 2.5 m. Bumps under about 4 m across keep little. With `--mound-min-retention 0.3`, candidates keeping less are dropped; this removes most rough-ground bumps and tree throws, and also some real mounds under about 8 m across ([VALIDATION.md](VALIDATION.md#rough-ground-and-tree-throws)).
   - **Ridges through a candidate.** Each candidate records `through_ridge`: whether a raised crest runs through it and on past both ends of its footprint, as roads, rail beds, levees and field banks do and mounds do not. It is the best pair of opposite directions of the lowest local relief from inside the footprint to 15 m beyond it, over the candidate's own local relief ([VALIDATION.md](VALIDATION.md#roads-levees-and-embankments)). It is exported, and by default the score is multiplied by exp(−max(0, through_ridge − 0.3) / 0.5), so humps on longer ridges rank lower but are still reported; `--rank-by-height` turns this off.
   - **Ranking.** Candidates are ranked by height times their likeness of being a mound, highest first, with humps on longer ridges and tops with faces much steeper than their ground moved down (see [Scoring](#scoring); `--rank-by-height` turns this off). Each also records a footprint regularity; `--rank-by-shape` also multiplies by it (see [Scoring](#scoring)).
   - **Limits.** The dome template is round and the ridge template straight. Effigy mounds are found, if at all, in pieces, and nothing recognises their shape. On level ground, prominence does the work and the fits add little. See [VALIDATION.md](VALIDATION.md#linear-mounds-on-slopes).

4. **Original detector (`--detector lrm`).** Kept for comparison and for tiles where it was tuned:
   - **Local Relief Model:** a broad Gaussian-smoothed surface is subtracted from a narrower one, across several scale pairs (small 1–2 px, large 8–16 px), keeping the maximum at each pixel. The max-fusion operator is not published in peer-reviewed literature.
   - **Regions:** pixels above the relief threshold (`--pos-thresh`, a percentile or meters) become connected regions, cleaned up morphologically. With consensus enabled, a region must also appear at N of several percentile thresholds.
   - **Metrics and filters:** each region's area, peak relief, ring prominence, extent, aspect, compactness, solidity and peak offset are measured. A candidate-density surface rewards spatially grouped regions. Regions are dropped by thresholds on all of these, plus slope, edge proximity and spacing.
   - **Score:** a multiplicative score ranks what is left (see below).

   On mapped US mounds it finds a third or less of what the prominence detector finds at the same number of candidates.

5. **Depression detection (optional).** With `--detect-depressions`, the LRM is inverted and the LRM region pipeline runs again. Depression candidates (plazas, aguadas, quarries) are appended to the output with `feature_type=depression` and shown as dashed blue markers in the report. They are not included in mound clustering.

6. **Clustering** — Mound candidates are clustered with DBSCAN using an automatic or fixed radius. Each candidate is annotated with its cluster ID and distance to the densest member of its cluster.

7. **Terrain views** — Unless `--no-views` is set, MayaScan writes standard LiDAR-prospection visualizations to `views/` as GeoTIFFs: hillshade (315°, 35° sun), a 16-direction mean hillshade, slope, sky-view factor, and positive and negative openness (Kokalj & Hesse, *Airborne laser scanning raster data visualization: a guide to good practice*, 2017). Sky-view factor and openness search 16 directions out to `--view-radius-m` (default 10 m), stepping pixel by pixel as the Relief Visualization Toolbox does. On a plane, openness is 90°; mounds read above 90° in positive openness and below 90° in negative openness. These views do not depend on the detector, so features it misses can still be found by eye.

8. **Reporting** — Every run writes a run folder with GIS exports (GeoPackage with point and footprint layers, GeoJSON, KML, CSV), diagnostic plots, a `run_params.json` for reproducibility, and an HTML report with an interactive Leaflet map.

## Scoring

With the default detector, **score = height × exp(−max(0, through_ridge − 0.3) / 0.5) × max(0.3, exp(−max(0, flank_slope − 0.4) / 0.25)) × likeness**, times 0.3 for linear candidates. Height (`relief_m`) is the largest of prominence, accepted dome height and linear ridge height, in meters: a physical height, comparable across runs and sites. The second factor is 1 unless a ridge runs on through the candidate past both ends of its footprint, as on road and rail embankments, levees and field banks; a hump fully on a longer ridge (through_ridge 1) keeps a quarter of its score. The third is 1 unless the top has a face much steeper than the ground around it: `flank_slope` is the steepest slope of the smoothed DTM within 8 m of the top, less the slope of a plane fitted to the ground 18–30 m away. Earth and stone mounds, even on a hillside, stay within about 0.4 (22°) of their ground; bedrock knolls, boulders, quarry faces and cut edges do not, and a top with a face 0.65 steeper than its ground keeps 37% of its score, but never less than 30%, so a tall tumulus or cairn with a built, near-vertical face still ranks near the top ([VALIDATION.md](VALIDATION.md#steep-faced-knolls)). The fourth, `likeness` (0–1), is how likely a candidate is to be a mapped or registered mound, by gradient-boosted trees (300 trees of up to 15 leaves) over 49 features. Fourteen are the detector's measurements: height and footprint area (as logarithms, area also squared), how cleanly a dome or a straight ridge fits its top, how much of its relief it keeps when smoothed at 2.5 m (`retention`; noise bumps and tree throws keep little), `flank_slope`, footprint `regularity`, the roughness of the ground 18–30 m away, `through_ridge`, the ranking height before likeness, the dome fit, and how it was found. The other 35 describe the terrain within 30 m of its top, about a plane fitted to the ground 20–30 m away (`likeness.context_features`): how far the ground has fallen below the top in each 1 m ring out to 20 m, how evenly in eight directions (the smallest, second smallest, median and largest fall within 15 m, how many directions fall 0.3 m, and how far out the lowest point lies), how uneven the rings at 3, 6, 10 and 15 m are, the slope and roughness of that ground, and the curvature of the top and of the ring 4–10 m out. A mound falls away evenly on every side and then levels out; a spur stays high on one side, a knoll on rough ground is one bump among many. The trees were fitted on the tuning sites of the US, Dutch, Scottish, Welsh and Norwegian benchmarks, each weighted equally, with small mounds, and Maya-like house mounds and platforms, planted into the tuning DTMs added as positives (the registers alone teach that small means unlikely, and hold hardly any rectangular, flat-topped structures), by `benchmarks/fit_likeness.py`, which writes them to `mayascan/likeness_model.json`; MayaScan evaluates them with numpy alone. Fitted on four benchmarks they improve the ranking of the fifth ([VALIDATION.md](VALIDATION.md#learned-likeness)). It is not a calibrated probability: the labels miss unmapped mounds, so it is low for most candidates. Candidates with height ≥ `--mound-min-prominence` are reported, whatever their score, highest score first. `--rank-by-height` ranks by height alone, without any of these factors. Linear candidates are a newer and less certain kind, so they are listed after summits and domes of similar height; the factor 0.3 was the largest that cost no mapped or planted mound among the top candidates on the tuning sites. A high score means a tall, isolated rise, which may be a mound, a natural knoll, a spoil pile or a building pad.

Every candidate also records a footprint **regularity** (0–1): solidity² × exp(−d / 1.06), measured on the half-height footprint. Solidity is area / convex-hull area. d is the distance from the top to the footprint's centroid across the footprint's long axis, in standard deviations of the footprint in that direction. Distance along the long axis is ignored, because the top of a linear mound can be anywhere along its crest. Built mounds, round or linear, have convex footprints with the top on their midline; natural knolls, spurs and noise bumps are often lobed, notched or lopsided.

`--rank-by-shape` also multiplies the score by regularity. It does not change which candidates are reported. The formula was chosen on the tuning sites from six rankings. It found more mapped mounds there but slightly fewer on the held-out test sites, so it is not the default ([VALIDATION.md](VALIDATION.md#ranking-by-footprint-regularity)). Effigy mounds with limbs are not convex and rank lower under it.

The LRM detector ranks candidates by a multiplicative score:

```
Score =
  Density^1.00
  × PeakRelief^1.00
  × Extent^0.35
  × ConsensusSupport^0.40
  × Prominence^0.75
  × Compactness^0.20
  × Solidity^0.20
  × Area^0.50
```

That score is meaningful only for ranking within a single run. It is not a probability, and its exponents are heuristic.

The Streamlit app shows a **Settings check** badge based on parameter-output checks (candidate count in range, at least one cluster, noise fraction, and for the LRM detector two score thresholds). It reflects whether the settings produced a plausible output, not whether real features are present.

## Key parameters

### Mound detection (default)

| Flag | Default | Effect |
|---|---|---|
| `--detector` | `prominence` | `lrm` switches to the original detector; the options below this table apply only to it. |
| `--mound-min-prominence` | 0.3 m | Report candidates scoring at least this much (prominence or dome height). 0.2 finds lower mounds and more noise; 0.5 gives a short list of clear features. |
| `--mound-dome-fit` | 6 | How cleanly a dome must stand out from the fit around it to count as a mound on a slope. 5 finds slightly more; 8 fewer and cleaner; 0 turns the dome fit off. |
| `--mound-linear-fit` | 6 | The same for the straight ridge piece that finds linear mounds on slopes; 0 turns the ridge fit off (about 1 s per km² faster on a multi-core machine, 4 s on one core). |
| `--edge-buffer-m` | 10 m | Ignore summits this close to the tile edge. |
| `--no-sparse-fill` | off | Leave DTM cells with no ground point within 1.4 cells empty, as before 0.4, instead of filling them where the ground is sparse. Gridding is then about twice as fast. |

Review candidates from the top of the ranking. On the benchmark, the top 10 per km² held 38–40% of mapped mounds and the default output 65–70%.

### Where to start with the LRM detector

Use the **LRM: Balanced** preset for a first pass. Review the HTML report map and candidate table. Adjust only if the results are clearly too sparse or too noisy.

### Detection thresholds

| Flag | Default | Effect |
|---|---|---|
| `--pos-thresh auto:p96` | 96th LRM percentile | Raise to get fewer, stronger candidates. Lower to increase recall at cost of more noise. |
| `--min-density auto:p60` | 60th density percentile | Lower if the tile is sparse or has few candidates. |
| `--density-sigma 40` | 40 pixels | Controls how broadly candidate density is smoothed. |
| `--max-slope-deg 20` | 20° (q75 slope) | Lower in very flat terrain; raise in sloped or hilly areas. |

### If you get too few candidates

Try `--pos-thresh auto:p95` and `--min-density auto:p50`. Relax shape filters: lower `--min-compactness` to 0.08, `--min-solidity` to 0.40, `--min-extent` to 0.30. If the tile is vegetation-dense, use `--try-smrf`.

### If you get too many candidates (noisy output)

Raise `--pos-thresh auto:p97`. Increase `--min-peak` to 0.50 or 0.60, `--min-compactness` to 0.25, `--min-solidity` to 0.58. Increase `--consensus-min-support` to 3.

### Shape filters

| Flag | Purpose |
|---|---|
| `--min-peak 0.30` | Minimum relief at the peak pixel (m). Maya residential platforms typically 0.2–0.8 m. |
| `--min-area-m2 25` / `--max-area-m2 1200` | Size bounds. Increase max for large platforms. |
| `--min-extent 0.38` | Bbox fill ratio [0,1]; suppresses elongated blobs. |
| `--max-aspect 3.5` | Long/short axis ratio; suppresses ridges and walls. |
| `--min-prominence 0.10` | Region mean minus surrounding-ring mean (m). |
| `--min-compactness 0.20` | Circularity 4πA/P² [0,1]; suppresses linear features. |
| `--min-solidity 0.50` | Area / convex-hull area [0,1]; suppresses fragmented shapes. |
| `--max-peak-offset 0.60` | Centroid-to-peak distance / √area; suppresses slope faces and ridge segments. 0 disables. |
| `--max-tpi 0` | Maximum Topographic Position Index at the centroid; suppresses ridge crests. 0 disables. |
| `--edge-buffer-m 10` | Drop regions within this distance of the tile edge. |
| `--min-spacing-m 15` | Score-ordered deduplication radius. |

### Consensus

| Flag | Purpose |
|---|---|
| `--consensus-percentiles 95,96,97` | Threshold levels to run. |
| `--consensus-min-support 2` | Minimum number of runs that must agree. |
| `--consensus-radius-m 12` | Centroid-distance guard (overlap is the primary criterion). |
| `--no-consensus` | Disable consensus entirely for a single-threshold run. |

### Clustering

| Flag | Purpose |
|---|---|
| `--cluster-eps auto` | DBSCAN radius, estimated from k-distance knee. Use a fixed value (meters) if auto gives bad results. |
| `--min-samples 4` | Minimum candidates to form a cluster. |
