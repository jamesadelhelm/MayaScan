# Validation

Every number here is reproducible from a script in [`benchmarks/`](../benchmarks).

In short: on 14 US mound sites that were held out while the detector was designed, the default settings report 38 candidates per km² and find 54 of 80 mapped mounds (68%). If the same number of candidates were placed at random, they would find 9%. The original detector found 15%. Most candidates are still not mapped mounds, so every candidate needs review by a person.

## US mound benchmark

`benchmarks/us_mounds.py` runs the pipeline on 27 US mound sites and scores the candidates against mounds mapped in OpenStreetMap.

### The answer key

[`benchmarks/us_mounds_truth.geojson`](../benchmarks/us_mounds_truth.geojson) holds 188 individually mapped mounds at 27 sites in 12 states. It covers Mississippian platform mounds (Cahokia, Moundville, Etowah, Kincaid, Ocmulgee), Woodland conical and effigy mounds (Wisconsin, Iowa, Minnesota), and Gulf Coast shell mounds (Crystal River). [`build_us_mounds_truth.py`](../benchmarks/build_us_mounds_truth.py) documents how it was extracted:
1. Query features tagged as burial mounds, or archaeological sites named "… Mound".
2. Drop features that describe a whole site, such as "… Mound Group" or "… Mounds Site".
3. Group the remaining mounds into sites.
4. Keep sites with at least three mounds and USGS 3DEP coverage.

OpenStreetMap is not a survey, which limits the scores in three ways:
- About 80% of the mounds are hand-placed points, and some sit 20–30 m from the mound they mark.
- Some mapped mounds have been plowed flat, built over or placed beside the mound. On the tuning sites, 29 of 97 mapped mounds have no summit with even 5 cm of prominence within their match radius.
- Many real mounds are not mapped. Wherever a detector finds one, it counts as a false positive.

All three push every detector's score down equally, so comparisons between detectors and against chance stay fair, but the absolute numbers understate both recall and precision.

### Scoring

- **Found:** a mapped outline counts as found if a candidate lies within its equivalent radius plus 10 m of its center. A point marker counts as found if a candidate lies within 25 m of it.
- **Excluded:** mounds within 30 m of the box edge or on nodata are skipped.
- **Candidate budgets:** recall is measured at fixed numbers of candidates (the top 10, 25 and 50 per km²), so detectors that report different numbers of candidates are compared fairly. It is also measured at each detector's default output.
- **Chance baseline:** every recall comes with the recall expected if the same number of candidates were placed at random, which is the average share of valid terrain within each mound's match radius of a candidate.
- **Confidence intervals:** the 95% interval resamples sites.

### Tuning and testing

The sites were split in two before any detector was designed:
- **Tuning sites** (13 sites, 97 mounds) were used to compare designs.
- **Test sites** (14 sites, 80 mounds) were scored to check the result.

The test sites were scored three times:
1. After the first version of the detector, which took its candidates from peaks of multi-scale convexity. It found 42% at 25 candidates/km².
2. After a change found by inspecting a tuning site (Effigy Mounds): using every summit as a candidate, so that a large landform no longer hides the small mounds near it.
3. Once more after one test site (Ashland, KY) became usable. Its first download came back empty, and a bug fix made MayaScan fall back to the next dataset.

No setting was chosen by looking at test-site results.

### Results

Default settings. USGS 3DEP ground points, 1 m DTM.

**Held-out test sites:** 14 sites, 80 mapped mounds, 9.1 km².

| Detector | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output | 95% CI at 25 / km² |
|---|---|---|---|---|---|
| Prominence (default) | 33/80 = 41% (chance 2%) | 44/80 = 55% (chance 5%) | 58/80 = 72% (chance 9%) | 54/80 = 68% (chance 9%), 348 candidates | 41%–68% |
| LRM (original) | 9/80 = 11% (chance 2%) | 11/80 = 14% (chance 2%) | 11/80 = 14% (chance 3%) | 12/80 = 15% (chance 3%), 136 candidates | 3%–26% |

**Tuning sites:** 13 sites, 97 mapped mounds, 9.1 km².

| Detector | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output | 95% CI at 25 / km² |
|---|---|---|---|---|---|
| Prominence (default) | 40/97 = 41% (chance 3%) | 56/97 = 58% (chance 6%) | 62/97 = 64% (chance 11%) | 57/97 = 59% (chance 10%), 321 candidates | 41%–72% |
| LRM (original) | 14/97 = 14% (chance 2%) | 17/97 = 18% (chance 3%) | 17/97 = 18% (chance 3%) | 17/97 = 18% (chance 3%), 103 candidates | 5%–27% |

At its default output the prominence detector reports about 37 candidates per km². Roughly one in six of them is a mapped mound. The rest are mostly natural knolls, levee and road-embankment ends, spoil piles, house pads, and real mounds that are not mapped.

![Moundville detections](../assets/moundville_detections.png)

**Per site:** mounds found among the top 25 candidates per km², and at the default output (with that output's candidate count).

| Site | Split | Mapped mounds | Prominence @25/km² | LRM @25/km² | Prominence default (candidates) |
|---|---|---|---|---|---|
| Cahokia Mounds, Collinsville IL | tune | 30 | 18 | 9 | 18 (131) |
| Moundville, Hale County AL | test | 15 | 11 | 6 | 13 (61) |
| Eagle Township mound group, Richland County WI | tune | 12 | 8 | 0 | 8 (5) |
| Casper Bluff, Jo Daviess County IL | test | 11 | 3 | 1 | 4 (53) |
| Albany Mounds, Whiteside County IL | tune | 8 | 1 | 0 | 1 (29) |
| Kolomoki Mounds, Early County GA | test | 8 | 4 | 0 | 3 (20) |
| High Cliff State Park, Calumet County WI | tune | 7 | 1 | 0 | 2 (15) |
| Vilas Park, Madison WI | test | 7 | 3 | 0 | 7 (16) |
| Kincaid Mounds, Massac County IL | tune | 7 | 6 | 1 | 6 (30) |
| Pinson Mounds (central), Madison County TN | test | 6 | 3 | 0 | 4 (44) |
| Indian Mounds Park, Saint Paul MN | tune | 6 | 6 | 0 | 6 (10) |
| Mendota mound group, Madison WI | test | 6 | 2 | 0 | 2 (10) |
| Angel Mounds, Vanderburgh County IN | tune | 6 | 5 | 3 | 5 (34) |
| Crystal River, Citrus County FL | test | 4 | 2 | 2 | 2 (16) |
| Grand Mound, Koochiching County MN | tune | 5 | 2 | 1 | 3 (12) |
| Ocmulgee Mounds, Macon GA | test | 5 | 4 | 0 | 4 (54) |
| Batesville Mounds, Panola County MS | tune | 4 | 4 | 1 | 4 (25) |
| Mound group near Ashland, Boyd County KY | test | 4 | 4 | 0 | 4 (9) |
| Aztalan State Park, Jefferson County WI | test | 3 | 2 | 1 | 3 (19) |
| Yahara mound group, Madison WI | tune | 3 | 1 | 0 | 0 (0) |
| Dudgeon-Monroe mound group, Madison WI | test | 3 | 0 | 0 | 0 (14) |
| Pinson Mounds (Mounds 28–30), Madison County TN | tune | 3 | 3 | 2 | 3 (16) |
| Wickliffe Mounds, Ballard County KY | test | 3 | 1 | 0 | 3 (9) |
| Effigy Mounds NM (Great Bear group), Allamakee County IA | tune | 3 | 0 | 0 | 0 (9) |
| Marietta Earthworks, Washington County OH | test | 2 | 2 | 0 | 2 (13) |
| Effigy Mounds NM (north), Allamakee County IA | tune | 3 | 1 | 0 | 1 (5) |
| Etowah Mounds, Bartow County GA | test | 3 | 3 | 1 | 3 (10) |

### Where it fails

- **Mounds on slopes.** Prominence is measured against the saddle on the uphill side. A 1 m mound 10 m across keeps 0.65 m of prominence on a 2% grade, 0.3 m on 6%, and on steeper ground a small mound is not a summit at all. The rows of conical mounds along the sloping ridge tops at Effigy Mounds are plainly visible in the terrain views but are not detected. Use the views (`views/openness_negative.tif`) to read such areas by eye.
- **Low, broad mounds.** Many Cahokia mounds have been plowed down to swells under 0.3 m high and 50 m across.
- **Rough wooded ground.** At High Cliff, the effigy mounds are barely distinguishable from tree-throw pits and mounds.
- **Natural knolls.** A natural knoll with a closed contour looks exactly like a mound to this method. The ranking puts tall features first, so on bluff-top sites the top of the list is often natural.

### What did not work

Each of these was tried on the tuning sites and dropped:

| Change | Recall at 25 candidates/km² (tuning sites) | Why it was dropped |
|---|---|---|
| Final method: rank summits by prominence | 58% | — |
| Rank by multi-scale convexity (a slope-invariant local relief) | 38% | Bluff crests produce meters of convexity. |
| Convexity variants: weakest direction, isotropy gates, size normalization | 31–39% | Bluff crests still ranked high; elongated and effigy mounds lost. |
| Gradient-boosted ranking on 20 shape features (leave-one-site-out) | 22% | Too few mounds to train on, and the labels are noisy. |
| Remove the local tilt before measuring prominence | −6 points | Bluff spurs became closed bumps. |
| Add convexity peaks as candidates for mounds on slopes | −7 to −23 points | They added more false positives than mounds. |
| Drop elongated or very large footprints | −4 to −5 points | Linear and platform mounds are real. |
| Less smoothing (0 or 0.5 m instead of 1 m) | −2 to −3 points | More noise summits, and up to 6× slower. |

## Synthetic tile

`benchmarks/run_synthetic.py` builds a 500 × 500 m point cloud and scores each shipped preset against it. A mound counts as found if a candidate lies within 8 m. The tile contains:
- 15 Gaussian mounds, 0.33–0.62 m tall with σ = 3–6 m
- 2 elongated ridges as false-positive traps

| Preset | Recall | False positives | Chance baseline |
|---|---|---|---|
| Mound prominence (default) | 13/15 (87%) | 1 | 1.1% |
| LRM: Balanced | 9/15 (60%) | 0 | 0.7% |
| LRM: Strict | 0/15 (0%) | 0 | 0.0% |
| LRM: Exploratory | 8/15 (53%) | 0 | 0.6% |
| LRM: Karst / low-relief | 12/15 (80%) | 0 | 0.9% |
| LRM: Demo / mixed terrain | 3/15 (20%) | 0 | 0.2% |

- The prominence detector's false positive is the taller planted ridge (0.40 m). The detector keeps elongated features on purpose: linear and effigy mounds are real.
- Its two misses are the two smallest mounds (0.33 and 0.35 m tall, σ = 3 m), which smoothing brings under the 0.3 m default.
- Earlier versions of the README reported 14/15 for the LRM detector. That figure could not be reproduced: the documented command scored 2/15 on the commits from that period.

This shows that detection, outlining and georeferencing are consistent on idealized mounds. It says nothing about real sites.

## Earlier negative result at Effigy Mounds

An earlier benchmark compared the LRM detector with two mound positions at Effigy Mounds National Monument. It found neither within 25 m, against a 6.6% chance baseline. An earlier version of this project had reported that run as "100% recall" at a 100 m radius, where random points hit 61% of the time; that claim was retracted. The relief signal near bluff edges reaches several meters, swamping 1 m mounds. That finding led to the prominence detector. Both Effigy Mounds sites are now part of the US benchmark, where they remain among the hardest.

![Bundled demo tile: LRM candidates versus known mounds](../assets/demo_effigy.png)

## Why there is no Maya benchmark

The public Belize tiles used during development (OpenTopography `OTDS.022019.32616.2`) are height-normalized. Their [metadata](https://opentopography.s3.sdsc.edu/dataspace/OTDS.022019.32616.2/docs/western_belize_metadata.pdf) says they "have been normalized and have no ground or topography data". In all 13 tiles checked, ground returns average within 0.003 m of zero.

A relief model of such a tile measures normalization residuals, not terrain, so earlier Belize demo results were removed. The pipeline warns when its input looks height-normalized and records `suspected_height_normalized` in `run_params.json`. The check flags a DTM whose median is within 0.25 m of zero and whose 1st–99th percentile spread is under 2 m. That covers every normalized tile checked, and it no longer flags real coastal ground such as Crystal River.

## Chance baseline

`--validate-against` reports `chance_hit_rate`: the share of valid terrain within the match radius of any candidate. That is the recall random reference points would score. Recall only counts as evidence when it is clearly higher.

## What would change this

1. A survey-grade answer key (for example, state site files used under a data agreement) instead of OpenStreetMap markers.
2. A slope-aware measure that recovers mounds on ridge flanks without promoting bluff spurs.
3. Un-normalized LiDAR over a mapped Maya site, such as restricted NCALM or PACUNAM data.
