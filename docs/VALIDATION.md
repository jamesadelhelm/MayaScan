# Validation

Every number here is reproducible from a script in [`benchmarks/`](../benchmarks). Short version: the pipeline works on controlled data, and **has not been shown to find real archaeological features**.

## Synthetic tile

`benchmarks/run_synthetic.py` builds a 500 × 500 m point cloud with 15 Gaussian mounds (0.33–0.62 m tall, σ = 3–6 m) and 2 elongated ridges as false-positive traps, then scores each shipped preset. A mound counts as found if a candidate lies within 8 m.

| Preset | Recall | False positives | Chance baseline |
|---|---|---|---|
| Balanced (default) | 9/15 (60%) | 0 | 0.7% |
| Strict | 0/15 (0%) | 0 | 0.0% |
| Exploratory | 8/15 (53%) | 0 | 0.6% |
| Karst / low-relief | 12/15 (80%) | 0 | 0.9% |
| Demo / mixed terrain | 3/15 (20%) | 0 | 0.2% |

- In the default run, matched candidates are within 0.4 m of the true center.
- On the default run, five of the misses were removed by the candidate-density gate, which penalizes isolated features.
- Strict finds nothing because its 0.60 m minimum peak relief exceeds almost every planted mound.
- The demo preset uses a fixed 0.35 m threshold chosen for the bundled bluff tile, which is too high for most planted mounds.
- Earlier versions of the README reported 14/15. That figure could not be reproduced: the documented command scored 2/15 on the commits from that period and 9/15 today.

This shows that detection, shape filtering, and georeferencing are consistent. It says nothing about real sites: the mounds are idealized, on flat ground.

## Effigy Mounds National Monument (USGS 3DEP)

`benchmarks/effigy_mounds.py` streams a 1.27 km² tile at about 13 pts/m² and compares candidates with two mound positions from OpenStreetMap (Great Bear, Little Bear). It uses hand-set thresholds (`--pos-thresh 0.35 --min-peak 0.2 --min-density 0`).

| Match radius | Recall | Chance baseline |
|---|---|---|
| 25 m | 0/2 | 6.6% |
| 50 m | 0/2 | 22.2% |
| 100 m | 2/2 | 61.4% |

**This is a negative result.** An earlier version reported the 100 m row as 100% recall. At that radius a random point "hits" 61% of the time, so two random points would both hit about 38% of the time. The nearest candidates are 80 m and 81 m away, and the hillshade shows earthworks at the mapped positions while the candidates sit on natural spurs beside ravines.

![Bundled demo tile: candidates versus known mounds](../assets/demo_effigy.png)

The likely cause is visible in the right-hand panel. Near bluff edges the relief signal reaches several meters, which swamps 1 m mounds and pushes percentile thresholds above 3 m. The percentile-based presets find neither mound on this tile.

## Why there is no Maya benchmark

The public Belize tiles used during development (OpenTopography `OTDS.022019.32616.2`) are height-normalized. Their [metadata](https://opentopography.s3.sdsc.edu/dataspace/OTDS.022019.32616.2/docs/western_belize_metadata.pdf) says they "have been normalized and have no ground or topography data". In all 13 tiles checked, ground returns average within 0.003 m of zero.

A relief model of such a tile measures normalization residuals, not terrain, so earlier Belize demo results were removed. Presets adjusted on those tiles should be treated as uncalibrated. The pipeline now warns when its input looks height-normalized and records `suspected_height_normalized` in `run_params.json`.

## Chance baseline

`--validate-against` reports `chance_hit_rate`: the share of valid terrain within the match radius of any candidate. That is the recall random reference points would score. Recall only counts as evidence when it is clearly higher.

## What would change this

1. Slope-robust relief (for example, detrending before the LRM) so mixed plateau and bluff terrain is usable.
2. A benchmark with surveyed mound footprints instead of two map points.
3. Un-normalized LiDAR over a mapped Maya site, such as restricted NCALM or PACUNAM data.
