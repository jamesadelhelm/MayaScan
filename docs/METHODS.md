# Methods and parameters

## How it works

0. **Data (with `--bbox`)** — MayaScan downloads the public index of USGS 3DEP point cloud boundaries ([hobuinc/usgs-lidar](https://github.com/hobuinc/usgs-lidar), cached for 30 days), picks the dataset that covers the most of the box, preferring the newest and then the densest, and streams only the points inside the box from the `usgs-lidar-public` Entwine Point Tile bucket with PDAL. By default it keeps only USGS-classified ground points (class 2), reprojects to the UTM zone of the box centre, and caches the LAZ so reruns are fast. SMRF is skipped on this ground-only data because reclassifying it can remove mound tops. `--all-classes` keeps every class except noise (7, 18) and runs SMRF instead. The dataset name, URL, year, box and coverage are recorded under `source` in `run_params.json`.

1. **Point cloud QC** — PDAL reports estimated point density. For all-return data MayaScan warns below 4 pts/m², more strongly below 1 pt/m². For ground-only data the thresholds are 1 and 0.25 ground pts/m². Both scale with the DTM cell area. It aborts if under 5% of the DTM is populated, and warns if the tile looks height-normalized (see [VALIDATION.md](VALIDATION.md)).

2. **Ground model** — PDAL builds a DTM at the requested resolution (default 1 m/px) from the minimum return per cell. If `--try-smrf` is set, PDAL's SMRF classifier runs first to isolate ground returns from unclassified or vegetation-heavy data. SMRF parameters (`--smrf-scalar`, `--smrf-slope`, `--smrf-threshold`, `--smrf-window`) can be tuned for non-standard terrain.

3. **Local Relief Model (LRM)** — The LRM isolates micro-topographic relief by subtracting a broadly Gaussian-smoothed surface from a narrower one. MayaScan does this across multiple scale pairs and retains the maximum at each pixel, preserving the strongest relief signal regardless of which scale best matches a given feature. Default sigma pairs (small: 1–2 px; large: 8–16 px) are tuned for features 5–200 m² at 1 m resolution, covering typical Maya platform and mound sizes. The max-fusion operator is not published in peer-reviewed literature; users should cross-check results against known features before treating output as authoritative.

4. **Region detection** — Pixels above the relief threshold are extracted as connected regions and cleaned up morphologically (opening, closing, small-component removal).

5. **Consensus filtering** — If enabled, the same detection runs at multiple LRM percentile thresholds. A candidate is kept only if it appears in at least N of those runs, determined by real raster overlap. Consensus applies only to `auto:pNN` thresholds; a fixed `--pos-thresh` is a single-threshold run. This reduces one-threshold noise but can suppress isolated true positives.

6. **Region metrics** — Each region is measured: area, peak relief, local prominence (region mean minus surrounding ring mean), bounding-box extent, aspect ratio, compactness (4πA/P²), and solidity (A / convex-hull area).

7. **Candidate-density surface** — A smoothed density raster is built by blurring the candidate-region mask across the tile and sampled per region. This gives a bonus to features in spatially coherent groups and penalizes isolated outliers.

8. **Shape and density filters** — Candidates are dropped by minimum/maximum thresholds on all the above metrics, plus slope, tile-edge proximity, and centroid spacing. Remaining candidates are scored and ranked.

9. **Depression detection (optional)** — With `--detect-depressions`, the LRM is inverted and the same pipeline runs again. Depression candidates (aguadas, plazas, quarries) are appended to the output with `feature_type=depression` and shown as dashed blue markers in the report. They are not included in mound clustering.

10. **Clustering** — Mound candidates are clustered with DBSCAN using an automatic or fixed radius. Each candidate is annotated with its cluster ID and distance to the densest member of its cluster.

11. **Terrain views** — Unless `--no-views` is set, MayaScan writes standard LiDAR-prospection visualizations to `views/` as GeoTIFFs: hillshade (315°, 35° sun), a 16-direction mean hillshade, slope, sky-view factor, and positive and negative openness (Kokalj & Hesse, *Airborne laser scanning raster data visualization: a guide to good practice*, 2017). Sky-view factor and openness search 16 directions out to `--view-radius-m` (default 10 m), stepping pixel by pixel as the Relief Visualization Toolbox does. On a plane, openness is 90°; mounds read above 90° in positive openness and below 90° in negative openness. These views do not depend on the detector, so features it misses can still be found by eye.

12. **Reporting** — Every run writes a run folder with GIS exports (GeoPackage with centroid and footprint layers, GeoJSON, KML, CSV), diagnostic plots, a `run_params.json` for reproducibility, and an HTML report with an interactive Leaflet map.

## Scoring

Candidates are ranked by this multiplicative score:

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

The score is meaningful only for ranking within a single run. It is not a probability, not comparable across runs, and the exponents are heuristic — they have not been calibrated against confirmed archaeological features.

The Streamlit app shows a **Settings check** badge based on five parameter-output checks (candidate count in range, at least one cluster, score thresholds, noise fraction). This badge reflects whether the run's parameter settings produced a plausible output; it says nothing about whether real features are present.


## Key parameters

### Where to start

Use the **Balanced** preset and accept its defaults for a first pass. Review the HTML report map and candidate table. Adjust only if the results are clearly too sparse or too noisy.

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
