# Validation

Every number here is reproducible from a script in [`benchmarks/`](../benchmarks).

In short: on 14 US mound sites that were held out while the detector was designed, the default settings report 44 candidates per km² and find 56 of 80 mapped mounds (70%). If the same number of candidates were placed at random, they would find 9%. The original detector found 15%. Mounds planted on real hillslopes are found far more often since the dome fit was added: on 7–12% slopes, 70% instead of 15% (see [Mounds on slopes](#mounds-on-slopes)). Most candidates are still not mapped mounds, so every candidate needs review by a person.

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
4. After the dome fit for mounds on slopes was added. It was designed on the tuning sites and on mounds planted into their DTMs; the test sites were scored after its settings were fixed, and once more after a bug fix to how the fit treats the edge of the raster, which changed one candidate.

No setting was chosen by looking at test-site results.

### Results

Default settings. USGS 3DEP ground points, 1 m DTM.

**Held-out test sites:** 14 sites, 80 mapped mounds, 9.1 km².

| Detector | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output | 95% CI at 25 / km² |
|---|---|---|---|---|---|
| Prominence + dome fit (default) | 32/80 = 40% (chance 2%) | 50/80 = 62% (chance 5%) | 56/80 = 70% (chance 9%) | 56/80 = 70% (chance 9%), 398 candidates | 47%–78% |
| Prominence only (`--mound-dome-fit 0`) | 33/80 = 41% (chance 2%) | 44/80 = 55% (chance 5%) | 58/80 = 72% (chance 9%) | 54/80 = 68% (chance 9%), 348 candidates | 41%–68% |
| LRM (original) | 9/80 = 11% (chance 2%) | 11/80 = 14% (chance 2%) | 11/80 = 14% (chance 3%) | 12/80 = 15% (chance 3%), 136 candidates | 3%–26% |

**Tuning sites:** 13 sites, 97 mapped mounds, 9.1 km².

| Detector | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output | 95% CI at 25 / km² |
|---|---|---|---|---|---|
| Prominence + dome fit (default) | 39/97 = 40% (chance 3%) | 58/97 = 60% (chance 6%) | 63/97 = 65% (chance 11%) | 59/97 = 61% (chance 10%), 366 candidates | 45%–74% |
| Prominence only (`--mound-dome-fit 0`) | 40/97 = 41% (chance 3%) | 56/97 = 58% (chance 6%) | 62/97 = 64% (chance 11%) | 57/97 = 59% (chance 10%), 321 candidates | 41%–72% |
| LRM (original) | 14/97 = 14% (chance 2%) | 17/97 = 18% (chance 3%) | 17/97 = 18% (chance 3%) | 17/97 = 18% (chance 3%), 103 candidates | 5%–27% |

At its default output the detector reports about 42 candidates per km². Roughly one in seven of them is a mapped mound. The rest are mostly natural knolls, levee and road-embankment ends, spoil piles, house pads, and real mounds that are not mapped.

On mapped mounds the dome fit changes little: most were mapped on level ground, where prominence already works. It gains 6 mounds at 25 candidates/km² on the test sites and loses 1–2 at the other budgets. Its value shows on slopes, below.

![Moundville detections](../assets/moundville_detections.png)

**Per site:** mounds found among the top 25 candidates per km², and at the default output (with that output's candidate count).

| Site | Split | Mapped mounds | Prominence @25/km² | LRM @25/km² | Prominence default (candidates) |
|---|---|---|---|---|---|
| Cahokia Mounds, Collinsville IL | tune | 30 | 18 | 9 | 18 (141) |
| Moundville, Hale County AL | test | 15 | 11 | 6 | 13 (64) |
| Eagle Township mound group, Richland County WI | tune | 12 | 8 | 0 | 8 (5) |
| Casper Bluff, Jo Daviess County IL | test | 11 | 3 | 1 | 4 (54) |
| Albany Mounds, Whiteside County IL | tune | 8 | 2 | 0 | 2 (31) |
| Kolomoki Mounds, Early County GA | test | 8 | 4 | 0 | 4 (27) |
| High Cliff State Park, Calumet County WI | tune | 7 | 1 | 0 | 2 (15) |
| Vilas Park, Madison WI | test | 7 | 7 | 0 | 7 (22) |
| Kincaid Mounds, Massac County IL | tune | 7 | 6 | 1 | 6 (31) |
| Pinson Mounds (central), Madison County TN | test | 6 | 3 | 0 | 4 (47) |
| Indian Mounds Park, Saint Paul MN | tune | 6 | 6 | 0 | 6 (10) |
| Mendota mound group, Madison WI | test | 6 | 2 | 0 | 2 (11) |
| Angel Mounds, Vanderburgh County IN | tune | 6 | 5 | 3 | 5 (38) |
| Crystal River, Citrus County FL | test | 4 | 2 | 2 | 3 (19) |
| Grand Mound, Koochiching County MN | tune | 5 | 2 | 1 | 3 (12) |
| Ocmulgee Mounds, Macon GA | test | 5 | 4 | 0 | 4 (66) |
| Batesville Mounds, Panola County MS | tune | 4 | 4 | 1 | 4 (26) |
| Mound group near Ashland, Boyd County KY | test | 4 | 4 | 0 | 4 (10) |
| Aztalan State Park, Jefferson County WI | test | 3 | 3 | 1 | 3 (25) |
| Yahara mound group, Madison WI | tune | 3 | 1 | 0 | 0 (2) |
| Dudgeon-Monroe mound group, Madison WI | test | 3 | 0 | 0 | 0 (18) |
| Pinson Mounds (Mounds 28–30), Madison County TN | tune | 3 | 3 | 2 | 3 (19) |
| Wickliffe Mounds, Ballard County KY | test | 3 | 2 | 0 | 3 (9) |
| Effigy Mounds NM (Great Bear group), Allamakee County IA | tune | 3 | 0 | 0 | 0 (28) |
| Marietta Earthworks, Washington County OH | test | 2 | 2 | 0 | 2 (16) |
| Effigy Mounds NM (north), Allamakee County IA | tune | 3 | 2 | 0 | 2 (8) |
| Etowah Mounds, Bartow County GA | test | 3 | 3 | 1 | 3 (10) |

### Where it fails

- **Linear and effigy mounds on slopes.** The dome template is round, so mounds longer than about 25 m on slopes are still mostly missed (see below). Use the terrain views (`views/openness_negative.tif`) to read such areas by eye.
- **Mismatched markers at Effigy Mounds.** The default output at the Great Bear group grew from 9 to 28 candidates, most of them the conical mounds along the ridge crests, but none of the three OpenStreetMap markers there sits on a mound visible in the LiDAR, so the benchmark still scores 0 of 3.
- **Low, broad mounds.** Many Cahokia mounds have been plowed down to swells under 0.3 m high and 50 m across.
- **Rough wooded ground.** At High Cliff, the effigy mounds are barely distinguishable from tree-throw pits and mounds.
- **Natural knolls.** A natural knoll with a closed contour looks exactly like a mound to this method. The ranking puts tall features first, so on bluff-top sites the top of the list is often natural.

### What did not work

Each of these was tried on the tuning sites and dropped:

| Change | Recall at 25 candidates/km² (tuning sites) | Why it was dropped |
|---|---|---|
| Final method: summits ranked by prominence, plus well-fitting domes for mounds on slopes | 60% | — |
| Summits ranked by prominence alone (the previous version) | 58% | Kept as `--mound-dome-fit 0`. |
| Rank by multi-scale convexity (a slope-invariant local relief) | 38% | Bluff crests produce meters of convexity. |
| Convexity variants: weakest direction, isotropy gates, size normalization | 31–39% | Bluff crests still ranked high; elongated and effigy mounds lost. |
| Gradient-boosted ranking on 20 shape features (leave-one-site-out) | 22% | Too few mounds to train on, and the labels are noisy. |
| Remove the local tilt before measuring prominence | −6 points | Bluff spurs became closed bumps. |
| Add convexity peaks as candidates for mounds on slopes (twice: mean and weakest-direction convexity) | −7 to −23 points | They added more false positives than mounds, mostly on bluff faces. |
| Elongated (capsule) dome templates for linear mounds on slopes | no gain | Linear mounds longer than the fit window look like ridges to the quadratic; 6× slower. |
| Drop elongated or very large footprints | −4 to −5 points | Linear and platform mounds are real. |
| Less smoothing (0 or 0.5 m instead of 1 m) | −2 to −3 points | More noise summits, and up to 6× slower. |

## Mounds on slopes

Prominence is measured against the saddle on the uphill side, so it shrinks on slopes: a 1 m mound 10 m across keeps 0.65 m on a 2% grade and 0.3 m on 6%, and on steeper ground a small mound is not a summit at all. The dome fit was added for these mounds (see [METHODS.md](METHODS.md)). Few mapped mounds sit on slopes, so the US benchmark cannot measure it. `benchmarks/slope_mounds.py` does instead:
- It plants synthetic mounds into the real DTMs of the benchmark sites. Round mounds are 0.4–1.2 m high and 8–16 m across; linear mounds are 0.4–1.0 m high and 28–66 m long.
- Up to four of each kind go into each slope class at each site, two plantings per site, away from mapped mounds.
- A planted mound counts as found if a candidate lies within its radius plus 5 m.

The planted mounds have the same smooth profile as the dome template, so these are upper bounds for real mounds of the same size. Real mounds are eroded, irregular and often smaller.

**Tuning sites** (used to choose the dome-fit settings). Default output:

| Detector | Mound | 0–3% | 3–7% | 7–12% | 12–20% | 20–35% | Candidates / km² |
|---|---|---|---|---|---|---|---|
| Summits only | round | 71/86 | 33/71 | 8/53 | 1/33 | 0/29 | 35 |
| Summits + dome fit (default) | round | 82/86 | 57/71 | 37/53 | 16/33 | 16/29 | 40 |
| Summits only | linear | 48/82 | 14/67 | 4/47 | 1/30 | 0/27 | 35 |
| Summits + dome fit (default) | linear | 48/82 | 14/67 | 4/47 | 1/30 | 0/27 | 40 |

**Held-out test sites** (scored once, after the settings were fixed). Default output:

| Detector | Mound | 0–3% | 3–7% | 7–12% | 12–20% | 20–35% | Candidates / km² |
|---|---|---|---|---|---|---|---|
| Summits only | round | 86/108 | 37/86 | 6/74 | 1/54 | 0/38 | 38 |
| Summits + dome fit (default) | round | 103/108 | 71/86 | 47/74 | 22/54 | 6/38 | 44 |
| Summits only | linear | 59/106 | 19/83 | 6/72 | 6/48 | 1/31 | 38 |
| Summits + dome fit (default) | linear | 59/106 | 19/83 | 6/72 | 6/48 | 1/31 | 44 |

Among the top 25 candidates per km², planted round mounds on 3–20% slopes go from 16 of 157 to 50 of 157 on the tuning sites, and from 26 of 214 to 78 of 214 on the test sites. That ranking has a cost: dome candidates outrank planted linear mounds, which fall from 31 to 20 of 253 on the tuning sites and from 34 to 18 of 340 on the test sites, most of them on level ground. In the default output, linear mounds are unaffected.

At Effigy Mounds the dome fit finds the rows of conical mounds along the ridge crests, which prominence alone missed:

![Effigy Mounds detections](../assets/effigy_detections.png)

*`mayascan --bbox -91.192,43.088,-91.177,43.097` with default settings. Orange: candidates found as summits. Blue: candidates found only by the dome fit. Green: the three mounds mapped in OpenStreetMap, none of which sits on a mound visible in this LiDAR. The large orange outlines are ridge ends that stand above their saddles, traced at half their prominence; several mounds sit on them.*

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
2. A way to find linear and effigy mounds on slopes, which the round dome template misses.
3. Un-normalized LiDAR over a mapped Maya site, such as restricted NCALM or PACUNAM data.
