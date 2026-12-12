# Validation

Every number here is reproducible from a script in [`benchmarks/`](../benchmarks).

In short: on 14 US mound sites that were held out while the detector was designed, the default settings report 47 candidates per km² and find 56 of 80 mapped mounds (70%). If the same number of candidates were placed at random, they would find 10%. The original detector found 15%. Mounds planted on real hillslopes are found far more often since the dome fit was added: on 7–12% slopes of the tuning sites, 61% instead of 4% (see [Mounds on slopes](#mounds-on-slopes)). Most candidates are still not mapped mounds, so every candidate needs review by a person.

## US mound benchmark

`benchmarks/us_mounds.py` runs the pipeline on 27 US mound sites and scores the candidates against mounds mapped in OpenStreetMap.

### The answer key

[`benchmarks/us_mounds_truth.geojson`](../benchmarks/us_mounds_truth.geojson) holds 188 individually mapped mounds at 27 sites in 12 states. It covers Mississippian platform mounds (Cahokia, Moundville, Etowah, Kincaid, Ocmulgee), Woodland conical and effigy mounds (Wisconsin, Iowa, Minnesota), and Gulf Coast shell mounds (Crystal River). [`build_us_mounds_truth.py`](../benchmarks/build_us_mounds_truth.py) documents how it was extracted:
1. Query features tagged as burial mounds, or archaeological sites named "… Mound".
2. Drop features that describe a whole site, such as "… Mound Group" or "… Mounds Site".
3. Group the remaining mounds into sites.
4. Keep sites with at least three mounds and USGS 3DEP coverage.

A third split, the **fresh** sites, was added after release 0.4.0: every other mound in OpenStreetMap's tags with 3DEP coverage, in groups of any size (87 sites, 100 mounds, mostly single named mounds). See [Fresh held-out sites](#fresh-held-out-sites).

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
- **Footprint rule (second measure, since December 2026):** a mound also counts as found when it lies inside a candidate's half-height footprint grown by 10 m, and chance is scored the same way (the share of terrain within the match radius of a candidate or inside a grown footprint). OpenStreetMap often marks large mounds off their summits and puts several markers on one long mound; the candidate's outline covers them while its peak is far away. The point rule above stays the headline number because it is the stricter of the two.

### Tuning and testing

The sites were split in two before any detector was designed:
- **Tuning sites** (13 sites, 97 mounds) were used to compare designs.
- **Test sites** (14 sites, 80 mounds) were scored to check the result.

The test sites have been scored twenty times:
1. After the first version of the detector, which took its candidates from peaks of multi-scale convexity. It found 42% at 25 candidates/km².
2. After a change found by inspecting a tuning site (Effigy Mounds): using every summit as a candidate, so that a large landform no longer hides the small mounds near it.
3. Once more after one test site (Ashland, KY) became usable. Its first download came back empty, and a bug fix made MayaScan fall back to the next dataset.
4. After the dome fit for mounds on slopes was added. It was designed on the tuning sites and on mounds planted into their DTMs; the test sites were scored after its settings were fixed, and once more after a bug fix to how the fit treats the edge of the raster, which changed one candidate.
5. After changes that make every result independent of where a raster or survey tile ends: DTM grids snapped to whole cells, a PDAL search radius that cannot tie, and nodata beyond the edge of the data treated like the raster edge. These were made so that a survey gives exactly the same candidates as one large raster, not to raise a score; the tuning sites were scored first (61% → 63% at the default output).
6. After ranking by footprint regularity was chosen on the tuning sites. It did not hold up on the test sites, so it was made an option (`--rank-by-shape`) and the default was left as it was ([details](#ranking-by-footprint-regularity)).
7. After the ranking that demotes humps on longer ridges (roads, levees, field banks) was chosen on the tuning sites and checked on the planted mounds. It became the default; `--rank-by-height` gives the previous ranking ([details](#roads-levees-and-embankments)).
8. Once more after two fixes that were not tuning: `through_ridge` read past the edge of the data, so a survey tile and one large raster disagreed on one candidate; and the planted-mound benchmark counted a linear mound as found only near its centre, not anywhere along its crest. The first changed the top 50 candidates per km² at two test sites (checked by comparing candidate lists, without the answer key) but no recall; the second changed only linear-mound counts.
9. After the ridge fit for linear mounds was settled on the tuning sites ([details](#linear-mounds-on-slopes)); this was the 10th scoring.
10. After DTM gridding began filling the empty cells that sparse ground leaves, settled on the tuning sites thinned to 1 and 0.5 points per m² ([details](#sparse-point-clouds)). Every DTM changed, so every result below was measured again in this 11th scoring, at full density and thinned to 0.5 points per m².
11. After dome candidates steeper than earth stands (height over half the radius) were dropped ([details](#steep-domes)); this was the 12th scoring. Nothing changed on the test sites (the same 429 candidates at the default output), so the tables below stand.
12. After ranking by height × √regularity was chosen on the tuning sites of all three benchmarks (13th scoring). It did not hold up on the test sites and was not adopted, so the tables below stand ([details](#what-did-not-work)).
13. After candidates began to be placed at their highest point instead of their footprint's centroid, chosen on the tuning sites of the Welsh and Scottish benchmarks (14th scoring). The default rows below are from this scoring; the other rows were measured before it ([details](#candidates-placed-at-their-highest-point)).
14. After steep-faced tops were ranked lower, chosen on the tuning sites of all benchmarks (15th scoring), and again after a floor was added to that demotion when the French tumuli showed its cost (16th scoring). Measured before the likeness ranking ([details](#steep-faced-knolls)).
15. After the ranking began to multiply height by a fitted likeness of being a mound, fitted and checked on the tuning sites of all benchmarks (17th scoring). The default rows below are from it; the other rows were measured before it ([details](#likeness-of-being-a-mound)).
16. After the likeness became gradient-boosted trees over the detector's measurements and the terrain around each top, with planted mounds added to its training, chosen on the tuning sites of all benchmarks (18th scoring; [details](#learned-likeness)). Measured after the rows below.
17. After planted Maya-like house mounds and platforms were added to the likeness's training, checked on the tuning sites of all benchmarks (19th scoring; [details](#maya-like-structures-planted)). The default row below is from it.
18. After a second sample of Norwegian register groups, used only for fitting, was added to the likeness's training, chosen on the tuning sites (20th scoring). It did not hold up on the test sites and was not adopted, so the tables below stand ([details](#what-did-not-work)).

No setting was chosen by looking at test-site results.

The fresh sites have been scored once, with release 0.4.0 as it was tagged, before anyone looked at them ([details](#fresh-held-out-sites)). They are held out like the test sites.

### Results

Default settings. USGS 3DEP ground points, 1 m DTM.

**Held-out test sites:** 14 sites, 80 mapped mounds, 9.2 km².

| Detector | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output | 95% CI at 25 / km² |
|---|---|---|---|---|---|
| Prominence + dome + ridge fit (default) | 36/80 = 45% (chance 2%) | 54/80 = 68% (chance 5%) | 59/80 = 74% (chance 10%) | 56/80 = 70% (chance 10%), 429 candidates | 56%–81% |
| Same, learned likeness without Maya-like shapes (before the 19th scoring) | 37/80 = 46% (chance 2%) | 52/80 = 65% (chance 5%) | 59/80 = 74% (chance 10%) | 56/80 = 70% (chance 10%), 429 candidates | 54%–80% |
| Same, logistic likeness (before the 18th scoring) | 33/80 = 41% (chance 2%) | 50/80 = 62% (chance 5%) | 59/80 = 74% (chance 10%) | 56/80 = 70% (chance 10%), 429 candidates | 51%–75% |
| Same, without the likeness ranking (before the 17th scoring) | 31/80 = 39% (chance 2%) | 50/80 = 62% (chance 5%) | 56/80 = 70% (chance 10%) | 56/80 = 70% (chance 10%), 429 candidates | 47%–78% |
| Same, steep-faced tops not ranked lower (before the 15th scoring) | 30/80 = 38% (chance 2%) | 49/80 = 61% (chance 5%) | 54/80 = 68% (chance 9%) | 56/80 = 70% (chance 10%), 429 candidates | 46%–76% |
| Same, placed at the footprint's centroid (before the 14th scoring) | 33/80 = 41% (chance 2%) | 51/80 = 64% (chance 5%) | 55/80 = 69% (chance 9%) | 57/80 = 71% (chance 10%), 429 candidates | 46%–81% |
| Same, DTM without the sparse-ground fill (`--no-sparse-fill`; 10th scoring) | 34/80 = 42% (chance 2%) | 51/80 = 64% (chance 5%) | 57/80 = 71% (chance 10%) | 57/80 = 71% (chance 9%), 395 candidates | 46%–81% |
| Without the ridge fit (`--mound-linear-fit 0`) | 33/80 = 41% (chance 2%) | 51/80 = 64% (chance 5%) | 55/80 = 69% (chance 9%) | 57/80 = 71% (chance 9%), 400 candidates | 46%–81% |
| Ranked by height (`--rank-by-height`, the default before 0.4) | 31/80 = 39% (chance 2%) | 51/80 = 64% (chance 5%) | 56/80 = 70% (chance 10%) | 57/80 = 71% (chance 10%), 429 candidates | 49%–79% |
| Summits only (`--mound-dome-fit 0 --mound-linear-fit 0`) | 33/80 = 41% (chance 2%) | 45/80 = 56% (chance 5%) | 57/80 = 71% (chance 9%) | 54/80 = 68% (chance 8%), 346 candidates | 40%–72% |
| LRM (original) | 8/80 = 10% (chance 1%) | 10/80 = 12% (chance 2%) | 10/80 = 12% (chance 3%) | 11/80 = 14% (chance 3%), 136 candidates | 2%–24% |

**Tuning sites:** 13 sites, 97 mapped mounds, 9.1 km².

| Detector | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output | 95% CI at 25 / km² |
|---|---|---|---|---|---|
| Prominence + dome + ridge fit (default; the likeness was fitted on these sites) | 55/97 = 57% (chance 3%) | 71/97 = 73% (chance 6%) | 74/97 = 76% (chance 11%) | 63/97 = 65% (chance 11%), 386 candidates | 62%–87% |
| Same, logistic likeness | 43/97 = 44% (chance 3%) | 59/97 = 61% (chance 6%) | 67/97 = 69% (chance 12%) | 63/97 = 65% (chance 11%), 386 candidates | 48%–76% |
| Same, without the likeness ranking | 41/97 = 42% (chance 3%) | 59/97 = 61% (chance 6%) | 67/97 = 69% (chance 11%) | 63/97 = 65% (chance 11%), 386 candidates | 48%–76% |
| Same, steep-faced tops not ranked lower | 39/97 = 40% (chance 3%) | 59/97 = 61% (chance 6%) | 67/97 = 69% (chance 11%) | 63/97 = 65% (chance 11%), 386 candidates | 48%–76% |
| Same, placed at the footprint's centroid | 40/97 = 41% (chance 3%) | 58/97 = 60% (chance 6%) | 66/97 = 68% (chance 11%) | 62/97 = 64% (chance 11%), 386 candidates | 45%–74% |
| Same, DTM without the sparse-ground fill (`--no-sparse-fill`) | 40/97 = 41% (chance 3%) | 58/97 = 60% (chance 6%) | 67/97 = 69% (chance 11%) | 62/97 = 64% (chance 11%), 380 candidates | 45%–74% |
| Without the ridge fit (`--mound-linear-fit 0`) | 40/97 = 41% (chance 3%) | 58/97 = 60% (chance 6%) | 67/97 = 69% (chance 11%) | 61/97 = 63% (chance 10%), 370 candidates | 45%–74% |
| Ranked by height (`--rank-by-height`) | 39/97 = 40% (chance 3%) | 58/97 = 60% (chance 6%) | 65/97 = 67% (chance 11%) | 62/97 = 64% (chance 11%), 389 candidates | 45%–74% |
| Summits only (`--mound-dome-fit 0 --mound-linear-fit 0`) | 41/97 = 42% (chance 3%) | 56/97 = 58% (chance 6%) | 63/97 = 65% (chance 11%) | 57/97 = 59% (chance 10%), 325 candidates | 41%–72% |
| LRM (original) | 15/97 = 15% (chance 2%) | 22/97 = 23% (chance 3%) | 22/97 = 23% (chance 3%) | 22/97 = 23% (chance 3%), 103 candidates | 10%–31% |

At its default output the detector reports about 45 candidates per km². Roughly one in seven of them is a mapped mound. The rest are mostly natural knolls, levee and road-embankment ends, spoil piles, house pads, and real mounds that are not mapped.

Under the footprint rule (a mound inside a candidate's outline grown by 10 m also counts) the default finds 40 / 55 / 62 of 80 test mounds at 10 / 25 / 50 candidates per km² (chance 3 / 7 / 11%), and 62 / 74 / 77 of 97 tuning mounds (chance 4 / 9 / 14%).

On mapped mounds the dome fit changes little: most were mapped on level ground, where prominence already works. On the test sites it gains 6 mounds at 25 candidates/km² and 3 at the default output; on the tuning sites it loses 2 at 10 per km² and gains 2–4 at the others. Its value shows on slopes, below.

![Moundville detections](../assets/moundville_detections.png)

**Per site:** mounds found among the top 25 candidates per km², and at the default output (with that output's candidate count).

| Site | Split | Mapped mounds | Prominence @25/km² | LRM @25/km² | Prominence default (candidates) |
|---|---|---|---|---|---|
| Cahokia Mounds, Collinsville IL | tune | 30 | 17 | 9 | 17 (143) |
| Moundville, Hale County AL | test | 15 | 9 | 6 | 11 (61) |
| Eagle Township mound group, Richland County WI | tune | 12 | 8 | 4 | 8 (5) |
| Casper Bluff, Jo Daviess County IL | test | 11 | 4 | 1 | 4 (64) |
| Albany Mounds, Whiteside County IL | tune | 8 | 3 | 0 | 3 (36) |
| Kolomoki Mounds, Early County GA | test | 8 | 5 | 0 | 5 (31) |
| High Cliff State Park, Calumet County WI | tune | 7 | 1 | 0 | 4 (18) |
| Vilas Park, Madison WI | test | 7 | 6 | 0 | 7 (21) |
| Kincaid Mounds, Massac County IL | tune | 7 | 5 | 1 | 6 (32) |
| Pinson Mounds (central), Madison County TN | test | 6 | 3 | 0 | 4 (62) |
| Indian Mounds Park, Saint Paul MN | tune | 6 | 6 | 0 | 6 (12) |
| Mendota mound group, Madison WI | test | 6 | 2 | 0 | 2 (13) |
| Angel Mounds, Vanderburgh County IN | tune | 6 | 6 | 3 | 6 (39) |
| Crystal River, Citrus County FL | test | 4 | 2 | 2 | 3 (15) |
| Grand Mound, Koochiching County MN | tune | 5 | 3 | 1 | 3 (12) |
| Ocmulgee Mounds, Macon GA | test | 5 | 4 | 0 | 4 (70) |
| Batesville Mounds, Panola County MS | tune | 4 | 4 | 2 | 4 (25) |
| Mound group near Ashland, Boyd County KY | test | 4 | 4 | 0 | 4 (9) |
| Aztalan State Park, Jefferson County WI | test | 3 | 3 | 1 | 3 (27) |
| Yahara mound group, Madison WI | tune | 3 | 1 | 0 | 0 (2) |
| Dudgeon-Monroe mound group, Madison WI | test | 3 | 1 | 0 | 1 (19) |
| Pinson Mounds (Mounds 28–30), Madison County TN | tune | 3 | 3 | 2 | 3 (26) |
| Wickliffe Mounds, Ballard County KY | test | 3 | 2 | 0 | 3 (9) |
| Effigy Mounds NM (Great Bear group), Allamakee County IA | tune | 3 | 0 | 0 | 1 (28) |
| Marietta Earthworks, Washington County OH | test | 2 | 2 | 0 | 2 (14) |
| Effigy Mounds NM (north), Allamakee County IA | tune | 3 | 2 | 0 | 2 (8) |
| Etowah Mounds, Bartow County GA | test | 3 | 3 | 0 | 3 (14) |

### Fresh held-out sites

The test sites have been scored eleven times, so a little of the detector's design may fit them by accident. After release 0.4.0 the benchmark gained a third split that nothing had been tuned or checked on. [`build_us_mounds_truth.py --add-to`](../benchmarks/build_us_mounds_truth.py) took every mound in the same OpenStreetMap query that was not already in the benchmark, grouped them as before but kept groups of any size, and kept those with 3DEP coverage: 87 sites, 100 mounds. Site names were assigned automatically, and nothing about these sites was looked at before this scoring. One site has no ground points in 3DEP, and two mounds lie on nodata or within 30 m of the box edge, which leaves 86 sites and 97 mounds.

Most of these are single named mounds (Grave Creek, Miamisburg, Seip, Criel, Nanih Waiya, Emerald, Man Mound), so they are larger and better known on average than the mounds in groups. The boxes are small (14.9 km² in all), so the budgets are a few candidates per site.

| Detector (release 0.4.0) | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output | 95% CI at 25 / km² |
|---|---|---|---|---|---|
| prominence (default) | 64/97 = 66% (chance 3%) | 71/97 = 73% (chance 6%) | 76/97 = 78% (chance 10%) | 75/97 = 77% (chance 10%), 723 candidates | 64%–83% |
| lrm | 8/97 = 8% (chance 2%) | 11/97 = 11% (chance 3%) | 13/97 = 13% (chance 3%) | 13/97 = 13% (chance 3%), 221 candidates | 5%–18% |

With the footprint rule, the top 10 / 25 / 50 candidates per km² find 70 / 77 / 80% (chance 4 / 7 / 12%). Of the top candidates at 56 sites with OpenStreetMap data, 1 / 3 / 7% sit on a mapped road, railway or building, against 10–11% for random placement.

These rates are close to the test sites' (41 / 64 / 71% at 10 / 25 / 50 per km², 71% at the default output), a little higher at 10 per km², as expected for larger mounds in small boxes. Of the 22 mounds the default output misses, seven are effigies or other figure mounds (Bird, Water Spirit, Bird Man, Man Mound, Rattlesnake, Panther Effigy and Cross Mound), an eighth is the Panther Intaglio, which is dug into the ground rather than heaped up, and a ninth is at a site with one panther effigy and one conical mound; one is Emerald Mound, a platform about 235 m long whose marker sits far from its summit. Effigies are the largest class of misses here as on the tuning sites.

### Where it fails

- **Linear and effigy mounds on slopes.** The dome template is round, so mounds longer than about 25 m on slopes are still mostly missed (see below). Use the terrain views (`views/openness_negative.tif`) to read such areas by eye.
- **Mismatched markers at Effigy Mounds.** The default output at the Great Bear group grew from 9 to 27 candidates with the dome fit, most of them the conical mounds along the ridge crests, which OpenStreetMap does not mark. Of its three markers, Great Bear Mound is 13 m from the bear effigy's body, which only the ridge fit finds (as a linear candidate, 0.65 m high, 39 m long); the other two sit on no mound visible in the LiDAR. The benchmark scores 1 of 3 at the default output, and the effigy ranks below the top 25 per km².
- **Low, broad mounds.** Many Cahokia mounds have been plowed down to swells under 0.3 m high and 50 m across.
- **Rough wooded ground.** At High Cliff, the effigy mounds are barely distinguishable from tree-throw pits and mounds.
- **Markers beside large mounds.** OpenStreetMap places some markers off large mounds (Angel Mounds' Mound A, two platform mounds at Cahokia) or puts several on one long mound (Eagle Township). A candidate on the mound then counts as a false positive and the marker as a miss. Of the 39 tuning-site mounds missed at 25 per km², 25 have no candidate at all: about 8 have under 0.5 m of relief within 10 m of the marker (plowed flat or mislocated), and most of the rest are effigy mounds.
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
| Elongated (capsule) dome templates for linear mounds on slopes | no gain | Linear mounds longer than the fit window look like ridges to the quadratic; 6× slower. A level ridge piece with no ends in the window, checked for ends afterwards, works ([Linear mounds on slopes](#linear-mounds-on-slopes)). |
| Drop elongated or very large footprints | −4 to −5 points | Linear and platform mounds are real. |
| Less smoothing (0 or 0.5 m instead of 1 m) | −2 to −3 points | More noise summits, and up to 6× slower. |
| Re-rank each site from labels on its top 20 candidates (logistic regression on 10 measured features, simulated reviewer using the mapped mounds) | −2 to −3 mounds in the next 20–40 candidates | Unmapped mounds become wrong labels; at most sites every mapped mound is already in the top 20. Worth revisiting with a reviewer's own labels. |
| Larger dome radii (adding 15, or 15 and 20 m) for broad low mounds such as two at Albany, about 40 m across | 58% either way; default output 62 → 60 of 97 with 15 and 20 m | A wider fit window needs more room inside the data, so less ground is covered, and planted round mounds at the default output fall from 203 to 188–192. |
| Grid the DTM with the mean or inverse-distance average of ground points instead of their minimum | 55% (both) | More candidates pass on the smoother surface (501–517 instead of 380 at the default output, which finds 64 instead of 62 of 97); the top of the list gets worse. The pits on Albany's rough mound top are in the ground points themselves, so no gridding removes them. |
| Fill gaps in the data with a smooth (harmonic) surface instead of the nearest value, so a gap cannot make a summit or a plateau (tried on the Dutch tuning sites, where AHN leaves gaps under buildings, water and dense trees, and where false positives sit near gaps a little more often than barrows do) | Dutch tuning sites: same recall at every budget; 1,478 instead of 1,473 candidates | No measurable effect: summits are already kept 2 cells away from gaps, and false positives near gaps are real small relief, not fill artifacts. |
| Treat gaps up to 50 m² as data inside the detector, for every DTM | 58 → 55 (US); planted round mounds on slopes 58 → 47 of 190 | On DTMs gridded from points, the remaining small gaps are sheds, garages and pond edges; candidates appear at their edges. Applied to raster input only instead ([Small gaps in raster DTMs](#small-gaps-in-raster-dtms)). |
| Fit domes also on the DTM with pits up to 6 m across filled (greyscale closing), keeping the better fit per cell, for robbed cairns and looted mounds (a ring around a hollow) | US 58 (same), 65 instead of 66 at 50 per km², 399 instead of 386 candidates; Scottish tuning 136 instead of 135 of 200; Dutch tuning 90 instead of 87 of 98; planted round mounds on slopes 54 instead of 58 of 190 | Mixed, and it costs small planted mounds on slopes: closing also fills the concave foot of a mound on a slope. The Scottish misses it was meant for are mostly low cairns found but ranked below taller natural knolls, which a better fit does not change. Fitting the closed DTM alone lowered dome heights on slopes. |
| Rank by height × √((0.05 + regularity) / 1.05): a gentler form of `--rank-by-shape`, chosen on the tuning sites of the US, Dutch and Scottish benchmarks together, using an offline harness that re-ranks each site's candidates. With the retention measure as well (√(regularity × retention)) the tuning sites gained more, but small planted round mounds on slopes lost 9 of 190 at 25 per km², because small mounds keep less of their relief when smoothed | Tuning, at 10 / 25 / 50 per km² over the three benchmarks: 218 / 280 / 314 → 216 / 287 / 317 of 395. Test (US 13th, Dutch 4th, Scottish 2nd scoring): 190 / 247 / 271 → 186 / 247 / 274 of 345 (US 33/51/55 → 31/50/56; Dutch 50/63/70 → 51/65/71; Scottish 107/133/146 → 104/132/147). Planted mounds, test sites: round 134 → 146 and linear 33 → 39 of the top 25 per km² | The gain on the tuning sites did not carry over to the test sites, as with `--rank-by-shape` before. Footprint shape does not separate mounds from knolls reliably enough to reorder the list. Also tried on the same harness with no gain: dividing height by the typical height of candidates within 100–200 m (local context), and by footprint size. |
| Measure a summit without snapping when the snapped one has no prominence. A summit defers to the highest cell within 10 m; on a slope that cell is often plain hillside above a low barrow, so the barrow's summit escapes at once and is lost. Of the 68 Welsh tuning monuments with no candidate within their radius, most are low barrows (median 0.57 m above a plane fitted 18–30 m out) lost this way, whose dome fit also falls short (2.5–4.3 instead of 6) | Tuning, 10 / 25 / 50 per km²: US 39 / 59 / 67 → 39 / 54 / 63 of 97; Dutch 70 / 87 / 92 → 69 / 86 / 92; Scottish 112 / 139 / 159 → 112 / 140 / 160; Welsh 153 / 201 / 229 → 152 / 200 / 233 (default 230 → 233, with 3,809 instead of 3,374 candidates). Planted linear mounds on 3–12% slopes, default output: 80 → 63 of 111 | The recovered summits are mostly small noise bumps on slopes. They outrank real mounds and sit within 8 m of linear crests, which then no longer become candidates. A barrow on a slope has little prominence even when found; the dome fit is what should find it. |
| Accept domes at a lower fit (height ≥ 5 or 4 × the fit's residual roughness instead of 6), for those low barrows on rough or sloping ground | Tuning, 25 per km², fit 6 / 5 / 4: US 59 / 53 / 52 of 97; Dutch 87 / 87 / 87; Scottish 139 / 141 / 125; Welsh 201 / 187 / 172 (default output 230 / 243 / 260, with 3,374 / 4,965 / 10,136 candidates) | Many more candidates, nearly all natural: at fit 4 half of the 68 missed Welsh monuments (33) gain a dome, at the cost of about 200 new dome peaks per km². The ranked list gets worse everywhere. |
| Accept domes at a lower fit again, now that a learned likeness orders the list (fit 5 and 4 with the logistic likeness; fit 4 and 3 with trees refitted on the larger candidate pool, leaving one benchmark out). Norwegian misses were the reason: of 258 registered mounds on the tuning sites with no candidate within their radius, about 113 are plainly visible round mounds 0.5–1.5 m high at the foot of rising ground, whose summit has about 0.2 m of prominence and whose dome fit reaches about 4; looted mounds with a central pit (a ring) are only 3 | Logistic likeness, tuning, 25 per km², fit 6 / 5 / 4: US 59 / 58 / 53 of 97; Norwegian 159 / 148 / 135 of 597; Welsh default output 230 / 243 / 260 with 3,374 / 4,965 / 10,136 candidates. Trees, leaving one benchmark out, sum of the five at 10 / 25 / 50 per km²: fit 6 538 / 682 / 804, fit 4 538 / 688 / 797, fit 3 496 / 619 / 741, while the mounds with any candidate rise from 986 to 1,096 (fit 4) and 1,190 (fit 3) | More mounds get a candidate, but a model cannot tell them from the natural bumps that come with them: the ranked list gets no better at fit 4 and worse at fit 3. |
| Extra candidates at peaks of local relief (DTM less the DTM smoothed at 8 m, at least 0.3 m, 8 m from any other candidate), for the same Norwegian misses, ranked by trees refitted on the pooled candidates | Leaving one benchmark out, sum at 10 / 25 / 50 per km²: 537 / 690 / 809 → 486 / 622 / 736 with all of them (866 instead of 222 candidates per km²; mounds with any candidate 986 → 1,176); with only closed, dome-like ones (dome fit ≥ 4.5, falling 0.4 m on every side, flanks under 0.4) 533 / 692 / 812 at 244 per km² | As above: the found mounds drown among natural bumps of the same size and shape. |
| A small neural network on 25 m and 33 m terrain patches around each candidate (scikit-learn, dihedral augmentation), alone or combined with the trees | Leaving one benchmark out, sum at 10 / 25 / 50 per km²: 532–545 / 681–687 / 784–794 alone, 540–545 / 697–708 / 803–813 combined, against 535–545 / 682–698 / 804–818 for the trees (runs vary by about 7) | No better than the trees on terrain descriptors, which need only numpy at run time. Every learner tried reaches the same level, which suggests that labels (unregistered mounds count as not mounds) and the candidates, not the model, set the limit. |
| Fit a dome with a central pit (a second cos² term half the dome's radius, free in depth) as a further candidate source, for ringed and robbed mounds. Of the Welsh tuning monuments with no candidate within their radius, about a quarter of a sample of 24 that stand clear of the ground in hillshades have a central hollow, and many sit on slopes, so they have no summit and the plain dome fits poorly | New candidates where the pit is at least 0.15 m deep and 0.3 of the dome's height, 8 m from any other candidate, over the Welsh, Scottish and Norwegian tuning sites (1,117 mounds, 15,552 candidates in the default output): fit ≥ 6 finds 51 more mounds with 8,750 more candidates; fit 7, 31 with 2,385; fit 8, 16 with 556; fit 9, 7 with 119. US tuning sites: none found at fit 6 or 8 | Only 2–5% of the candidates it adds at fit 7–8 lie within a mound's radius, against 4.7 mounds found per 100 candidates of the default output, so it widens the list rather than picking out ringed mounds. The default output already finds 894 of 1,312 tuning mounds; 16 more for 3.6% more candidates is not worth a second full set of dome fits. |
| Drop candidates with a low likeness from the default output (the list a reviewer would go through in full), each benchmark scored with the model fitted on the other four | Default output, tuning sites, 894 of 1,312 mounds in 17,907 candidates: likeness ≥ 0.005, 894 in 16,833; ≥ 0.01, 891 in 15,948; ≥ 0.02, 878 in 14,412; ≥ 0.05, 820 in 10,160. The Norwegian list, the longest, shrinks least (9,160 → 8,445 at 0.01) | A few per cent fewer candidates for each mound lost, and the ranking already puts these candidates last. The likeness is lowest for the small mounds and house mounds the registers hold few of, so a floor would drop those first. |
| Fit the likeness also on a second, disjoint 1-in-30 sample of Norwegian register groups (267 sites, 1,133 visible mounds, the next hash bucket; no box overlaps a tuning or test site), counted within the Norwegian benchmark's weight. Fitted with Norway left out, the Norwegian tuning sites rank far better with their own country's data (124 / 200 / 263 of 597 in-sample against 103 / 167 / 233 without), which suggested more Norwegian data would help | Norwegian tuning sites, fitted on the other four and the new sample only: 103 / 167 / 233 → 107 / 185 / 233. The other four, fitted without each: 437 / 515 / 564 → 437 / 518 / 563. Planted, tuning sites, top 25 per km²: round 126 → 127, linear 52 → 49; French tuning 8 / 12 / 12 → 8 / 11 / 14. Test (US 20th, Dutch 11th, Scottish 9th, Welsh 7th, Norwegian 6th and French 8th scoring), 10 / 25 / 50 per km²: Norwegian 84 / 116 / 159 → 81 / 117 / 162 of 446; US 36 / 54 / 59 → 35 / 51 / 59 of 80; Dutch 63 / 70 / 73 → 64 / 69 / 73; Scottish 131 / 147 / 159 → 130 / 150 / 159; Welsh 208 / 232 / 241 → 212 / 233 / 240; French 14 / 15 / 17 → 14 / 16 / 17; the five mapped benchmarks 522 / 619 / 691 → 522 / 620 / 693; planted round 196 → 201, linear 100 → 95; US top 25 per km² on roads and buildings 12 → 14 of 229 | No gain on the test sites. The tuning check measured going from no Norwegian data to one sample; the shipped model already had one (the tuning sites), and a second added nothing measurable. |
| A learned candidate source that needs no summit or dome fit: gradient-boosted trees on 32 per-pixel terrain features (curvature eigenvalues, slope and difference-of-Gaussians relief at 1–8 m, relief against the DTM smoothed at 16 m, dome fits at radii 3–11 m, roughness), trained on pixels within 3 m of registered mounds against random pixels and local relief peaks elsewhere, leaving one benchmark out; peaks of its smoothed probability more than 8 m from any default candidate become new candidates, strongest first | Of the tuning mounds with no default candidate (US 34, Scottish 38, Welsh 90, Norwegian 256), new candidates at 5 per km² find 1, 7, 23 and 5 (46, 213, 335 and 333 new candidates); at 10 per km², 2, 11, 27 and 13 | The new candidates lie on a mound no more often than the default output's; in Norway, much less often. With the ring fit and lower dome fits (above), this is the third candidate source that finds the missed mounds only at the default output's own precision: on 1 m terrain, those mounds are not separable from their ground by local shape. |
| Rank by height^a × likeness with a below 1 (the trees already read height), letting well-shaped low candidates rise | Leaving one benchmark out, sum at 10 / 25 / 50 per km² of 1,312: a = 1, 540 / 682 / 797; 0.75, 539 / 688 / 799; 0.5, 539 / 687 / 798; 0.25, 532 / 691 / 791; 0 (likeness alone), 504 / 676 / 785 | Within noise down to 0.5, worse below. |

### Ranking by footprint regularity

At the default output about one candidate in six is a mapped mound. Many of the false positives are natural knolls with lobed or lopsided footprints, so ranking by height × footprint regularity was tried, to put likely mounds first. It changes the order only, not which candidates are reported.

Six rankings were compared on the tuning sites, on mapped mounds and on the planted mounds of the slope benchmark (top 25 candidates per km², summits + dome fit, all slope classes):

| Ranking (tuning sites) | Mapped, 10 / 25 / 50 per km² (of 97) | Planted round (of 276) | Planted linear (of 249) |
|---|---|---|---|
| Height (then the default) | 39 / 58 / 65 | 93 | 26 |
| Height × compactness × solidity × centring | 48 / 61 / 67 | 130 | 4 |
| Height × solidity² × centring | 47 / 61 / 67 | 120 | 10 |
| Height × solidity² | 43 / 59 / 68 | 100 | 25 |
| Height × solidity² × centring in both axes | 41 / 61 / 67 | 112 | 21 |
| **Height × solidity² × centring across the long axis** | **45 / 59 / 67** | **102** | **29** |

Planted linear mounds in this table were matched only near their centre (see [Mounds on slopes](#mounds-on-slopes)); the comparison between rankings still holds, the absolute counts are low. Compactness, and centring along the long axis, push linear mounds almost out of the list: a linear mound is not round, and its highest point can be anywhere along its crest. The last ranking was the only one better than height on all three counts, so it was chosen and the test sites were scored once:

| Ranking (test sites) | Mapped, 10 / 25 / 50 per km² (of 80) | Planted round (of 364) | Planted linear (of 342) |
|---|---|---|---|
| Height (then the default) | 32 / 51 / 57 | 138 | 25 |
| Height × solidity² × centring across the long axis | 30 / 50 / 55 | 156 | 27 |

On the mapped mounds of the test sites it is slightly worse, within noise. The planted mounds are smooth and regular by construction, which favours this ranking, so their gain is weak evidence. It is kept as `--rank-by-shape`, and every candidate's `regularity` is exported so it can be sorted or filtered on.

### Rough ground and tree throws

In rough ground (karst, low vegetation left in the ground class, tree throws) many candidates are 0.3–0.5 m bumps a few metres across, among many similar ones. They change with the DTM's interpolation (see [the Maya transect](#why-there-is-no-maya-benchmark)). Two things were tried on the tuning sites:
- A height floor relative to the local bump amplitude. It cut 17% of candidates and lost one mapped mound, and it removed none of the bumps on the Maya transect, which are outliers among smaller noise.
- **Retention:** the share of a candidate's local relief (DTM minus the DTM smoothed at 8 m) that its top keeps when the DTM is smoothed at 2.5 m. A bump under about 4 m across at half height keeps little; a mound 10 m across keeps most.

| `--mound-min-retention` | Mapped mounds, default output (tuning) | Planted round mounds lost (tuning, of 203 found) | Planted linear lost (of 77 found; matched near their centre) | Maya transect candidates kept: own DTM (of 58) / published DEM (of 60) |
|---|---|---|---|---|
| 0 (default) | 61/97, 361 candidates | 0 | 0 | 58 / 60 |
| 0.2 | 61/97, 349 | 14 | 0 | 41 / 53 |
| 0.3 | 61/97, 344 | 22 | 0 | 29 / 46 |
| 0.4 | 61/97, 337 | 46 | 0 | 22 / 34 |

The mapped US mounds are large enough that none is lost, so that benchmark cannot see the cost. The planted mounds can: they include round mounds 8 m across, and most of those lost are small mounds on slopes of 7% or more. Variants measured over a few cells instead of one, or against 1.5 m smoothing, gave the same trade. Retention removes noise and small real mounds together, so it is an option for rough ground, not the default. Every candidate's `retention` is exported.

### Roads, levees and embankments

Among the top-ranked candidates on the tuning sites that are not mapped mounds, many are clearly mounds that OpenStreetMap lacks (it maps about 30 of Cahokia's mounds), some are clutter in built-up areas, and some are humps on long ridges: road and rail embankments, levees, field banks. A built ridge runs on past the candidate on two opposite sides; a mound ends, and between mounds in a row the ground dips. Each candidate now records `through_ridge`: for every direction, the lowest local relief on the way from inside its footprint to 15 m beyond it (allowing the crest to bend 6°), paired with the opposite direction, as a share of the candidate's own local relief. Near 0 the candidate ends; near 1 it is part of a longer ridge.

To measure junk directly, `us_mounds.py` also counts top candidates on a mapped road, railway, embankment or building (OpenStreetMap, roads and rails buffered 6 m, buildings 2 m; footpaths and tracks excluded because park trails run beside mounds). No mapped mound lies on these. Tuning sites with OSM data (10 of 13):

| Ranking (tuning sites) | Mapped, 10 / 25 / 50 per km² (of 97) | On roads, rails or buildings, 10 / 25 / 50 per km² |
|---|---|---|
| Height (the default before 0.4) | 39 / 58 / 65 | 2/78, 4/193, 8/383 (random 6%) |
| Height × exp(−max(0, through_ridge − 0.3) / 0.5) | 40 / 58 / 67 | 2/78, 3/193, 4/383 |

Only 2–3% of top candidates sit on mapped infrastructure, less than random placement (6%): roads are crowned, not humped, and rarely form summits. Down-ranking candidates on longer ridges halves that and finds one or two more mapped mounds, with no loss at any budget. Stronger penalties (scales 0.1–0.25, or from 0.2) lost two or three mapped mounds at 25 per km², because mound groups on ridge crests read as ridges.

On the planted mounds of the tuning sites (top 25 per km², all slope classes) the ridge ranking finds 96 of 276 round mounds against 93 by height. It was chosen when linear mounds were still matched only near their centre, where it found 26 of 249 linear mounds, the same as by height. Matched anywhere along the crest, as they are now, it finds 33 against 34: on level ground it gains two, on 3–12% slopes it loses three, probably where a candidate on part of a long crest sees the crest run on past its footprint. It was made the default and the test sites were scored (8th and 9th scorings; linear mounds matched along the crest):

| Ranking (test sites) | Mapped, 10 / 25 / 50 per km² (of 80) | Same, footprint rule | On roads, rails or buildings, 10 / 25 / 50 per km² (13 sites) | Planted round (of 364) | Planted linear (of 342) |
|---|---|---|---|---|---|
| Height (the default before 0.4) | 32 / 51 / 57 | 37 / 52 / 58 | 7/88, 15/223, 30/448 (random 15%) | 138 | 35 |
| **Height × exp(−max(0, through_ridge − 0.3) / 0.5)** | **34 / 51 / 57** | **39 / 52 / 58** | **6/88, 14/223, 23/448** | **138** | **34** |

At 10 candidates per km² it finds two more mapped mounds and puts fewer candidates on roads at every budget. Two test sites changed at 25 per km²: Moundville gains Mound S, and Casper Bluff loses one point-marked mound on its narrow bluff crest, where the crest runs on through the mound (through_ridge 0.61). That is the expected cost, as with the planted linear mounds on slopes: a mound built on a ridge crest, or part of a long mound, can look like a hump on a ridge. Candidates are only reordered, never dropped; `--rank-by-height` restores the previous order. `through_ridge` is exported for every candidate, and the app's map flags values over 0.5.

## Dutch barrows

`benchmarks/nl_barrows.py` checks the detector in another country, on other LiDAR, against an official register instead of OpenStreetMap.

- **Answer key:** every national archaeological monument (rijksmonument) whose register description is a single barrow ("Terrein waarin een grafheuvel", "Grafheuvel met 10 meterzone"), read from the Cultural Heritage Agency's open linked data (CC0): 175 barrows. A monument's polygon is the protected ground, usually the barrow and a zone around it (median 1,060 m²), so each barrow is scored at the polygon's centre with the rule for mapped outlines: found if a candidate lies within the polygon's equivalent radius plus 10 m. Monuments with several barrows ("Terrein waarin 3 grafheuvels") are not scored, because the register does not place each barrow.
- **Sites:** the barrows grouped as the US sites are (within 800 m of each other), each group's box padded by 200 m, alternately assigned to tuning and test: 110 sites.
- **Terrain:** AHN's 0.5 m DTM from PDOK (CC0), averaged to 1 m by MayaScan's raster input. AHN grids ground points without interpolating them, so it is close to the DTM MayaScan builds from points.
- Budgets, chance and the footprint rule are the US benchmark's.

Protected barrows are mostly on heath and in woodland and many were restored, so they are better preserved on average than barrows in farmland, and they are 0.5–2 m high on flat sandy ground: the case the detector handles best. Barrows that are not national monuments are not in the key, so real barrows count as false positives, and precision is not measured.

Release 0.4.0, as tagged, scored once on both halves before any change was made for them:

| Dutch barrows (release 0.4.0) | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output |
|---|---|---|---|---|
| Tuning sites (55 sites, 97 barrows, 20.5 km²) | 59/97 = 61% (chance 4%) | 84/97 = 87% (chance 8%) | 87/97 = 90% (chance 14%) | 91/97 = 94% (chance 19%), 1,473 candidates |
| Test sites (55 sites, 76 barrows, 13.5 km²) | 47/76 = 62% (chance 3%) | 58/76 = 76% (chance 6%) | 69/76 = 91% (chance 11%) | 72/76 = 95% (chance 17%), 1,164 candidates |
| Tuning sites, steep domes dropped | 59/97 = 61% (chance 4%) | 83/97 = 86% (chance 8%) | 87/97 = 90% (chance 14%) | 91/97 = 94% (chance 19%), 1,472 candidates |
| Test sites, steep domes dropped | 47/76 = 62% (chance 3%) | 59/76 = 78% (chance 6%) | 69/76 = 91% (chance 11%) | 72/76 = 95% (chance 17%), 1,162 candidates |
| Tuning sites, small gaps filled | 70/98 = 71% (chance 4%) | 87/98 = 89% (chance 8%) | 92/98 = 94% (chance 14%) | 97/98 = 99% (chance 23%), 1,969 candidates |
| Tuning sites, placed at the highest point | 70/98 = 71% (chance 4%) | 87/98 = 89% (chance 8%) | 92/98 = 94% (chance 14%) | 98/98 = 100% (chance 23%), 1,969 candidates |
| Test sites, small gaps filled; the same placed at the highest point | 50/77 = 65% (chance 3%) | 63/77 = 82% (chance 6%) | 70/77 = 91% (chance 11%) | 74/77 = 96% (chance 21%), 1,486 candidates |
| Test sites, steep-faced tops ranked lower | 51/77 = 66% (chance 3%) | 64/77 = 83% (chance 6%) | 70/77 = 91% (chance 11%) | 74/77 = 96% (chance 21%), 1,486 candidates |
| Test sites, with Maya-like shapes (current; [details](#maya-like-structures-planted)) | 63/77 = 82% (chance 3%) | 70/77 = 91% (chance 6%) | 73/77 = 95% (chance 11%) | 74/77 = 96% (chance 21%), 1,486 candidates |
| Test sites, learned likeness ([details](#learned-likeness)) | 67/77 = 87% (chance 3%) | 69/77 = 90% (chance 6%) | 73/77 = 95% (chance 11%) | 74/77 = 96% (chance 21%), 1,486 candidates |
| Test sites, logistic likeness ([details](#likeness-of-being-a-mound)) | 60/77 = 78% (chance 3%) | 69/77 = 90% (chance 6%) | 73/77 = 95% (chance 11%) | 74/77 = 96% (chance 21%), 1,486 candidates |
| Original LRM detector, test sites, small gaps filled | 36/77 = 47% (chance 3%) | 49/77 = 64% (chance 5%) | 53/77 = 69% (chance 7%) | 55/77 = 71% (chance 7%), 458 candidates |
| Original LRM detector, test sites | 36/76 = 47% (chance 2%) | 47/76 = 62% (chance 5%) | 51/76 = 67% (chance 6%) | 53/76 = 70% (chance 7%), 452 candidates |

The footprint rule gives the same counts. Recall is higher than on the US sites, where many mapped mounds are plowed down or marked off their summits. The default output is dense here (94–108 candidates per km², against about 47 on the US test sites): heath and dune ground carries many low natural knolls, so in such terrain the ranked list matters more than the default cut. The test sites have been scored three times: with 0.4.0 (two sites first failed to download and were fetched in pieces; both are tuning sites), after steep domes were dropped ([details](#steep-domes)), after small gaps in raster DTMs were filled ([details](#small-gaps-in-raster-dtms)), once for a ranking that was not adopted ([What did not work](#what-did-not-work)), and once after candidates were placed at their highest point, which changed nothing there ([details](#candidates-placed-at-their-highest-point)). Filling gaps put one more barrow centre on data on each half, hence 98 and 77 barrows.

**A lower bound on precision.** Real barrows outside the answer key count as false positives, so precision cannot be measured directly. Many of the top false positives on the tuning sites look like barrows in their cutouts, and many sit on monuments with several barrows, which the key leaves out. The benchmark therefore also counts the top candidates that lie within 10 m of any monument whose register description names a barrow, several-barrow monuments included (424 polygons). This share is a floor: barrows that are not national monuments, and pits, knolls and other features, still count against it. Random candidates would land on such ground 3% of the time. Release 0.4.0 and the current detector:

| Top candidates on a barrow monument (tuning sites unless noted) | Top 10 / km² | Top 25 / km² | Top 50 / km² |
|---|---|---|---|
| Prominence (default) | 84/214 = 39% (random 3%) | 132/515 = 26% (random 3%) | 164/1026 = 16% (random 3%) |
| Original LRM detector | 39/209 = 19% (random 3%) | 81/425 = 19% (random 4%) | 98/575 = 17% (random 4%) |
| Prominence, steep domes dropped | 84/214 = 39% (random 3%) | 131/515 = 25% (random 3%) | 163/1026 = 16% (random 3%) |
| Same, test sites | 55/144 = 38% (random 3%) | 82/343 = 24% (random 3%) | 104/678 = 15% (random 3%) |
| Prominence, small gaps filled | 93/223 = 42% (random 3%) | 140/525 = 27% (random 3%) | 174/1047 = 17% (random 3%) |
| Prominence, placed at the highest point | 94/223 = 42% (random 3%) | 144/525 = 27% (random 3%) | 180/1047 = 17% (random 3%) |
| Same, test sites (unchanged by the placement) | 57/151 = 38% (random 3%) | 82/345 = 24% (random 3%) | 103/690 = 15% (random 3%) |

At 10 candidates per km², at least 2 in 5 of the default detector's candidates are on a protected barrow, 13 times the random rate. The share falls as the budget grows because each site holds only a few registered barrows.

### Small gaps in raster DTMs

AHN, like many published DTMs, leaves a cell empty where it has no ground point: under buildings and water, and in small patches under trees, posts and benches. Barrows often carry trees. More than half of the Dutch tuning barrows (57 of 98) had a gap within 12 m, which kept dome and ridge candidates off them, and summits within 2 cells of a gap were dropped. A 3 m barrow with a tree on its top was not a candidate at all.

MayaScan's own gridding already fills cells that sparse ground leaves empty ([Sparse point clouds](#sparse-point-clouds)). A supplied raster has had no such fill, so since this change, gaps of up to 50 m² inside a raster's data take the nearest value when the raster is read. Larger gaps (buildings, water) and gaps reaching the edge of a tile stay empty, so a tiled survey still matches one run. DTMs that MayaScan grids from points do not pass through this step, so the US and planted-mound benchmarks are unchanged by construction; the US tuning sites were rerun and are identical.

| Dutch barrows | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output | On a barrow monument, top 10 / km² |
|---|---|---|---|---|---|
| Tuning, before | 59/97 (chance 4%) | 83/97 (8%) | 87/97 (14%) | 91/97, 1,472 candidates | 84/214 = 39% (random 3%) |
| Tuning, after | 70/98 (4%) | 87/98 (8%) | 92/98 (14%) | 97/98, 1,969 candidates | 93/223 = 42% (random 3%) |
| Test, before | 47/76 (3%) | 59/76 (6%) | 69/76 (11%) | 72/76, 1,162 candidates | 55/144 = 38% (random 3%) |
| Test, after (3rd scoring) | 50/77 (3%) | 63/77 (6%) | 70/77 (11%) | 74/77, 1,486 candidates | 57/151 = 38% (random 3%) |

The default output grows by about a third because more ground is now open to candidates; the ranked list improves at every budget.

The first version applied the same rule inside the detector, to every DTM. On DTMs gridded from points, the gaps that survive the sparse-ground fill are sheds, garages and pond edges in dense ground, and candidates appeared at their edges: the US tuning sites lost 3 mounds at 25 per km² (58 → 55 of 97) and planted round mounds on slopes fell from 58 to 47 of 190 at 25 per km². Filling at raster input keeps the gain where it belongs.

### Steep domes

A dome fitted to a 2 m spike 3 m across can fit as well as one fitted to a mound, but earth does not stand at the 50° that implies. Such fits come from boulders, stumps, posts and the edges of gaps in the data. Since this change, a dome higher than half its radius (flanks steeper than about 38°) is not a candidate. A steep real mound, 1.2 m high and 4 m in radius, still is. Summits are unaffected.

| Benchmark (default ranking) | Before | After |
|---|---|---|
| US tuning sites | 58/97 at 25 / km², 62/97 at the default output, 389 candidates | same recall, 386 candidates |
| US test sites (12th scoring) | 51/80, 57/80, 429 candidates | identical |
| Planted round mounds on 3–35% slopes, tuning sites, top 25 / km² | 54 of 190 | 58 of 190 |
| Planted mounds, test sites | | identical |
| Dutch tuning sites, top 25 / km² | 84/97 | 83/97 |
| Dutch test sites, top 25 / km² | 58/76 | 59/76 |

The Dutch tuning barrow that drops out was counted by luck: a 2.2 m spike 4 m in radius, 34 m from the centre of a large protected area (2,260 m²) and still within the counting radius. The barrow itself ranks just past its site's budget.

## Scottish cairns and barrows

`benchmarks/scot_cairns.py` is a third check, on upland and moorland ground unlike the US and Dutch sites, with open data only:

- **Answer key:** scheduled monuments (Historic Environment Scotland, Open Government Licence) whose title names one cairn or barrow as the whole monument: "Glack, cairn 245m WNW of", "Hillhead, long cairn 320m SW of …", "Skelpick Lodge, chambered cairn 400m ENE of". Ring cairns and square barrows (rings and ditches, often seen only as cropmarks), cemeteries, plural cairns and titles that name other features ("fort & cairn") are left out: 918 monuments. Each is scored at its polygon's centroid with the rule for outlines: found if a candidate lies within the polygon's equivalent radius plus 10 m.
- **Sites:** grouped as in the other benchmarks (within 800 m), boxes padded by 200 m, alternately tuning and test. 557 sites have a LiDAR tile by name; many tiles hold only part of their grid square, and some boxes hold water or no ground, so 165 tuning and 158 test sites have data.
- **Terrain:** the Scottish Remote Sensing Portal's DTMs (public AWS bucket, Open Government Licence), newest survey first (the national programme, then phases 6 to 1, then local surveys), 0.25–1 m, read only around each site and averaged to 1 m by MayaScan's raster input, small gaps filled ([Small gaps in raster DTMs](#small-gaps-in-raster-dtms)).
- **Precision floor:** top candidates within 10 m of any scheduled monument whose title names a cairn, barrow, tumulus, mound or motte (1,922 monuments, each taken as a disc of its polygon's area; the monument file's centroid and area are read, not its outline). Cairns that are not scheduled, clearance cairns, knolls and outcrops still count against it.

Many scheduled cairns are robbed, spread or overgrown, and many stand on slopes and in rough moorland: a harder case than Dutch heath. Both halves were scored once with the detector as it stood when the benchmark was added (steep domes dropped, small raster gaps filled), before any change was made for them. The test half was scored a second time for a ranking that was not adopted ([What did not work](#what-did-not-work)), and a third time after candidates were placed at their highest point ([details](#candidates-placed-at-their-highest-point)):

| Scottish cairns and barrows | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output |
|---|---|---|---|---|
| Tuning sites (165 sites, 200 monuments, 37.0 km²) | 108/200 = 54% (chance 3%) | 135/200 = 68% (chance 6%) | 156/200 = 78% (chance 11%) | 159/200 = 80% (chance 15%), 3,016 candidates |
| Test sites (158 sites, 188 monuments, 34.1 km²) | 107/188 = 57% (chance 3%) | 133/188 = 71% (chance 7%) | 146/188 = 78% (chance 11%) | 149/188 = 79% (chance 17%), 2,632 candidates |
| Tuning sites, placed at the highest point | 112/200 = 56% (chance 3%) | 139/200 = 70% (chance 6%) | 159/200 = 80% (chance 11%) | 162/200 = 81% (chance 15%), 3,016 candidates |
| Test sites, placed at the highest point | 114/188 = 61% (chance 3%) | 142/188 = 76% (chance 7%) | 156/188 = 83% (chance 11%) | 159/188 = 85% (chance 17%), 2,632 candidates |
| Test sites, steep-faced tops ranked lower | 117/188 = 62% (chance 3%) | 145/188 = 77% (chance 7%) | 157/188 = 84% (chance 11%) | 159/188 = 85% (chance 17%), 2,632 candidates |
| Test sites, with Maya-like shapes (current; [details](#maya-like-structures-planted)) | 131/188 = 70% (chance 3%) | 147/188 = 78% (chance 7%) | 159/188 = 85% (chance 11%) | 159/188 = 85% (chance 17%), 2,632 candidates |
| Test sites, learned likeness ([details](#learned-likeness)) | 132/188 = 70% (chance 3%) | 143/188 = 76% (chance 7%) | 159/188 = 85% (chance 11%) | 159/188 = 85% (chance 17%), 2,632 candidates |
| Test sites, logistic likeness | 116/188 = 62% (chance 3%) | 143/188 = 76% (chance 7%) | 159/188 = 85% (chance 12%) | 159/188 = 85% (chance 17%), 2,632 candidates |
| Original LRM detector, test sites | 54/188 = 29% (chance 3%) | 76/188 = 40% (chance 5%) | 90/188 = 48% (chance 7%) | 91/188 = 48% (chance 8%), 1,076 candidates |

Under the footprint rule the test sites give 121 / 147 / 159 of 188 (chance 5 / 8 / 13%), and 120 / 147 / 159 with candidates at their highest point.

| Top candidates on a mound monument | Top 10 / km² | Top 25 / km² | Top 50 / km² |
|---|---|---|---|
| Tuning sites | 114/415 = 27% (random 2%) | 163/902 = 18% (random 2%) | 207/1702 = 12% (random 2%) |
| Test sites | 117/389 = 30% (random 2%) | 156/834 = 19% (random 2%) | 191/1568 = 12% (random 2%) |
| Tuning sites, placed at the highest point | 118/415 = 28% (random 2%) | 168/902 = 19% (random 2%) | 213/1702 = 13% (random 2%) |
| Test sites, placed at the highest point | 124/389 = 32% (random 2%) | 164/834 = 20% (random 2%) | 199/1568 = 13% (random 2%) |
| Test sites, with Maya-like shapes (current) | 141/389 = 36% (random 2%) | 170/834 = 20% (random 2%) | 209/1568 = 13% (random 2%) |
| Test sites, learned likeness | 144/389 = 37% (random 2%) | 166/834 = 20% (random 2%) | 213/1568 = 14% (random 2%) |
| Original LRM detector, test sites | 58/344 = 17% (random 2%) | 87/660 = 13% (random 2%) | 110/963 = 11% (random 2%) |

The misses on the tuning sites (65 at 25 per km²) are mostly cairns that are found but ranked lower (30–70 per km²): low spread cairns, cairns on slopes, and robbed cairns whose centre was dug out, leaving a ring of stones around a hollow, which the dome does not fit. About a third have no candidate: cairns under forestry ploughing or on broken ground, and a few whose polygon centre lies off the cairn. A template for robbed cairns (a ring around a hollow) was considered and not built: measured against a plane fitted 18–30 m out, only 5 of the 65 missed cairns have a ring profile (centre over 0.15 m below a rim at least 0.2 m high), and 6 of the 135 found ones. The missed cairns stand a median 1 m above that plane at their centre; the detector measures them at a median 0.67 m (2.06 m for those found), and natural knolls of that height outrank them.

## Welsh barrows and cairns

`benchmarks/wales_barrows.py` is a fourth check, on the upland and lowland ground of Wales, with open data only:

- **Answer key:** Cadw's scheduled monuments (Designated Historic Asset GIS Data, The Welsh Historic Environment Service (Cadw), received December 2026, Open Government Licence v3.0) whose site type is a round mound (round barrow, round cairn, platform or kerb cairn, cairn, barrow, chambered round cairn or barrow) and whose name names one: "Parc Castell Round Barrow", "Round Barrow 100m E of Thornbush". Ring cairns, long cairns, cemeteries and plural names ("Mynydd Castlebythe Round Barrows", "Two Cairns on Traeth Mawr") are left out: 643 monuments. Each is scored at its polygon's centroid with the rule for outlines: found if a candidate lies within the polygon's equivalent radius plus 10 m.
- **Sites:** grouped as in the other benchmarks (within 800 m), boxes padded by 200 m, alternately tuning and test: 540 sites, all with data.
- **Terrain:** the Welsh Government's 2020–2023 LiDAR DTM (1 m, Open Government Licence), downloaded by MayaScan's own `--bbox` code.
- **Precision floor:** top candidates within 10 m of any scheduled monument whose site type is a barrow, cairn, mound or motte of any kind (ring cairns, cemeteries and mottes included), against the share of the ground those polygons cover.

Both halves were scored once with the detector as it stood when the benchmark was added (December 2026), before any change was made for it, and again after candidates were placed at their highest point, a change chosen on the tuning half ([details](#candidates-placed-at-their-highest-point)):

| Welsh barrows and cairns | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output |
|---|---|---|---|---|
| Tuning sites (270 sites, 320 monuments, 58.4 km²) | 137/320 = 43% (chance 2%) | 186/320 = 58% (chance 4%) | 216/320 = 68% (chance 8%) | 217/320 = 68% (chance 9%), 3,374 candidates |
| Test sites (270 sites, 323 monuments, 63.6 km²) | 163/323 = 50% (chance 2%) | 189/323 = 59% (chance 4%) | 208/323 = 64% (chance 8%) | 213/323 = 66% (chance 10%), 3,713 candidates |
| Tuning sites, placed at the highest point | 153/320 = 48% (chance 2%) | 201/320 = 63% (chance 4%) | 229/320 = 72% (chance 8%) | 230/320 = 72% (chance 9%), 3,374 candidates |
| Test sites, placed at the highest point | 192/323 = 59% (chance 2%) | 219/323 = 68% (chance 4%) | 236/323 = 73% (chance 8%) | 242/323 = 75% (chance 10%), 3,713 candidates |
| Test sites, steep-faced tops ranked lower | 195/323 = 60% (chance 2%) | 219/323 = 68% (chance 4%) | 238/323 = 74% (chance 8%) | 242/323 = 75% (chance 10%), 3,713 candidates |
| Test sites, with Maya-like shapes (current; [details](#maya-like-structures-planted)) | 208/323 = 64% (chance 2%) | 232/323 = 72% (chance 4%) | 241/323 = 75% (chance 8%) | 242/323 = 75% (chance 10%), 3,713 candidates |
| Test sites, learned likeness ([details](#learned-likeness)) | 208/323 = 64% (chance 2%) | 234/323 = 72% (chance 4%) | 243/323 = 75% (chance 8%) | 242/323 = 75% (chance 10%), 3,713 candidates |
| Test sites, logistic likeness | 206/323 = 64% (chance 2%) | 231/323 = 72% (chance 4%) | 243/323 = 75% (chance 8%) | 242/323 = 75% (chance 10%), 3,713 candidates |
| Original LRM detector, test sites | 102/323 = 32% (chance 2%) | 132/323 = 41% (chance 3%) | 145/323 = 45% (chance 4%) | 145/323 = 45% (chance 5%), 1,656 candidates |

Under the footprint rule the tuning sites give 168 / 214 / 239 of 320 (chance 4 / 6 / 10%) and the test sites 206 / 229 / 245 of 323 (the same with candidates at their highest point): before that change, many more than under the point rule.

| Top candidates on a mound monument | Top 10 / km² | Top 25 / km² | Top 50 / km² |
|---|---|---|---|
| Tuning sites | 148/672 = 22% (random 1%) | 206/1432 = 14% (random 1%) | 250/2614 = 10% (random 1%) |
| Test sites | 166/714 = 23% (random 1%) | 202/1506 = 13% (random 1%) | 240/2815 = 9% (random 1%) |
| Tuning sites, placed at the highest point | 166/672 = 25% (random 1%) | 223/1432 = 16% (random 1%) | 272/2614 = 10% (random 1%) |
| Test sites, placed at the highest point | 194/714 = 27% (random 1%) | 231/1506 = 15% (random 1%) | 271/2815 = 10% (random 1%) |
| Test sites, steep-faced tops ranked lower | 198/714 = 28% (random 1%) | 230/1506 = 15% (random 1%) | 271/2815 = 10% (random 1%) |
| Test sites, with Maya-like shapes (current) | 214/714 = 30% (random 1%) | 248/1506 = 16% (random 1%) | 284/2815 = 10% (random 1%) |
| Test sites, learned likeness | 214/714 = 30% (random 1%) | 254/1506 = 17% (random 1%) | 288/2815 = 10% (random 1%) |
| Test sites, logistic likeness | 211/714 = 30% (random 1%) | 245/1506 = 16% (random 1%) | 279/2815 = 10% (random 1%) |

Of the 134 tuning-site monuments missed at 25 per km², 57 have a candidate ranked lower and 77 have none within their radius. The cutouts of the second kind showed many clear round mounds on hilltops: the cairn is the summit of its hill, so the candidate is the hill (prominence 9 m, ranked first), placed at the centroid of the hill's footprint, 20–30 m from the cairn. Measured against a plane fitted 18–30 m out, the missed monuments stand a median 1.05 m above it within 8 m of their centre (found ones: 2.04 m); 13 of 134 show less than 0.2 m. Placing candidates at their highest point found 15 more of them at 25 per km² ([next section](#candidates-placed-at-their-highest-point)).

## Candidates placed at their highest point

A candidate used to be reported at the centroid of its footprint, the closed area its summit stands above. On a mound the two coincide. On a hill or ridge end carrying a cairn or barrow, the footprint is the hill's: its centroid lies down the slope, 20–30 m from the cairn, while the hill's highest point is the cairn. That was the largest single cause of misses on the Welsh tuning sites ([above](#welsh-barrows-and-cairns)). Since this change each candidate is reported at its summit pixel (for candidates from the dome and ridge fits, the centre of the fit). Ranking, footprints and the candidate list are unchanged; only positions move. `peak_offset_ratio`, the summit's distance from the centroid over the footprint's size, is still exported.

It was chosen on the tuning sites of all benchmarks. The test sites were then scored (US 14th, Dutch 5th, Scottish 3rd, Welsh 2nd and French 2nd scoring):

| Benchmark (default output's candidates) | Top 10 / 25 / 50 per km², centroid | Same, highest point | Default output, centroid → highest point |
|---|---|---|---|
| US tuning (386) | 40 / 58 / 66 of 97 | 39 / 59 / 67 | 62 → 63 |
| US test (429) | 33 / 51 / 55 of 80 | 30 / 49 / 54 | 57 → 56 |
| US test, footprint rule | 38 / 52 / 56 of 80 | 39 / 53 / 57 | — |
| Dutch tuning (1,969) | 70 / 87 / 92 of 98 | 70 / 87 / 92 | 97 → 98 |
| Dutch test (1,486) | 50 / 63 / 70 of 77 | 50 / 63 / 70 | 74 → 74 |
| Scottish tuning (3,016) | 108 / 135 / 156 of 200 | 112 / 139 / 159 | 159 → 162 |
| Scottish test (2,632) | 107 / 133 / 146 of 188 | 114 / 142 / 156 | 149 → 159 |
| Welsh tuning (3,374) | 137 / 186 / 216 of 320 | 153 / 201 / 229 | 217 → 230 |
| Welsh test (3,713) | 163 / 189 / 208 of 323 | 192 / 219 / 236 | 213 → 242 |
| French tuning (685) | 9 / 12 / 12 of 23 | 9 / 13 / 13 | 15 → 16 |
| French test (515) | 15 / 15 / 16 of 24 | 14 / 14 / 16 | 17 → 16 |

Chance at each budget is unchanged (it depends only on the budget and the ground). Planted mounds on slopes: identical at every slope and budget (they are scored on footprints and crests). The precision floors rose a little: Scottish test 30 / 19 / 12% → 32 / 20 / 13%, Welsh test 23 / 13 / 9% → 27 / 15 / 10% at 10 / 25 / 50 per km².

The US test sites lost 2 mapped mounds at 25 per km² under the point rule and gained one under the footprint rule. The mounds whose status changed, centroid against highest point (any budget):

- Lost: Moundville's Mound A and Mound R, large platform mounds whose OpenStreetMap markers sit near the middle of the platform, where the footprint's centroid also lies; the highest pixel of a flat top can lie anywhere on it, here over 25 m from the marker; a point-marked mound and the Bird Effigy Mound at Vilas Park, whose highest point lies over 25 m from its marker. Cahokia's Mound 60 and two point markers, Eagle Township's point marker (tuning sites).
- Gained: Kolomoki's Mound C (test), Angel Mounds' Mound A, a Cahokia point marker and one at Albany (tuning).

All the losses are candidates still on the mound, moved off a marker at its centre; the footprint rule counts them. The gains in Wales and Scotland are cairns and barrows that the old position left 20–30 m away on the hill's flank. A user reviewing a candidate sees the same feature either way, but a position on the summit is the one a field visit needs. Adopted.

## Steep-faced knolls

Many of the tallest false positives on rocky ground are bedrock knolls, boulders, quarry faces and cut edges: they stand 1–4 m, taller than most barrows and cairns, so ranking by height puts them first. Their sides are steeper than any earth or stone mound stands, even on a hillside. Each candidate now records `flank_slope`: the steepest slope of the smoothed DTM within 8 m of its top, less the slope of a plane fitted to the ground 18–30 m away (so a mound on a 30% hillside is not penalised for the hill). Barrows and cairns measure about 0.1–0.3. The score is multiplied by max(0.3, exp(−max(0, flank_slope − 0.4) / 0.25)): flanks up to 0.4 steeper than their ground are left alone, steeper ones lose score, but never more than 70% of it. `--rank-by-height` turns it off. Candidates are reordered, never dropped.

The threshold and scale were chosen on the tuning sites of the US, Dutch, Scottish, Welsh and Norwegian benchmarks, with an offline harness that re-ranks each site's candidates, and then checked with the benchmarks themselves. Tuning sites, top 10 / 25 / 50 candidates per km², before and after (without and with the floor described below):

| Benchmark (tuning sites) | Before | After, no floor | After, with the floor |
|---|---|---|---|
| US (97 mounds) | 39 / 59 / 67 | 41 / 59 / 67 | 41 / 59 / 67 |
| Dutch (98 barrows) | 70 / 87 / 92 | 76 / 88 / 93 | 76 / 88 / 93 |
| Scottish (200) | 112 / 139 / 159 | 115 / 143 / 160 | 118 / 145 / 161 |
| Welsh (320) | 153 / 201 / 229 | 161 / 202 / 230 | 160 / 202 / 230 |
| Norwegian (597) | 65 / 129 / 210 | 83 / 148 / 205 | 83 / 149 / 207 |

Default outputs were unchanged (only the order changes). Planted mounds on slopes (tuning sites, top 25 per km², with or without the floor) lost one round mound of 277; linear mounds were unchanged.

**The floor.** The test sites were then scored with this version (US 15th, Dutch 6th, Scottish 4th and French 3rd scoring): US 31 / 50 / 56 of 80, Dutch 51 / 64 / 70 of 77, Scottish 117 / 145 / 157 of 188, all gains; but the French tumuli fell, 9 / 13 / 13 → 7 / 12 / 12 of 23 on the tuning sites and 14 / 14 / 16 → 11 / 14 / 15 of 24 on the test sites. Two were tumuli 4.3 and 5.5 m high with near-vertical built faces (flank slope 1.45 and 0.90), each the top candidate at its site, pushed to 34th and 11th. A tall monument with a revetment or a restored stone face is real and should stay near the top, so the demotion was given a floor of 30% of the height (the harness on the tuning sites: as good or better than without it at every budget, 478 / 643 / 758 against 476 / 640 / 755 of 1,312 over the five benchmarks). The scorings below are with the floor (US 16th, Dutch 7th, Scottish 5th, Welsh 3rd, Norwegian 2nd and French 4th scoring); the unfloored Welsh and Norwegian test runs were stopped part-way, with no totals read.

| Benchmark (default output's candidates) | Top 10 / 25 / 50 per km², before | After | Default output |
|---|---|---|---|
| US test (429) | 30 / 49 / 54 of 80 | 31 / 50 / 56 | 56 → 56 |
| US test, footprint rule | 39 / 53 / 57 of 80 | 39 / 54 / 59 | — |
| Dutch test (1,486) | 50 / 63 / 70 of 77 | 51 / 64 / 70 | 74 → 74 |
| Scottish test (2,632) | 114 / 142 / 156 of 188 | 117 / 145 / 157 | 159 → 159 |
| Welsh test (3,713) | 192 / 219 / 236 of 323 | 195 / 219 / 238 | 242 → 242 |
| Norwegian test (9,203) | 56 / 86 / 122 of 446 | 66 / 104 / 133 | 234 → 234 |
| Norwegian test, footprint rule | 90 / 121 / 161 of 446 | 100 / 139 / 172 | — |
| French tuning (685) | 9 / 13 / 13 of 23 | 8 / 13 / 13 | 16 → 16 |
| French test (515) | 14 / 14 / 16 of 24 | 12 / 15 / 16 | 16 → 16 |

Chance is unchanged (it depends only on the budget and the ground). The US test sites' top candidates on mapped roads, railways and buildings: 7 / 14 / 23 at 10 / 25 / 50 per km² (random 15%). Precision floors, test sites: Dutch 41 / 26 / 15%, Scottish 33 / 20 / 13%, Welsh 28 / 15 / 10%, Norwegian 11 / 8 / 5% (random 3%, 2%, 1% and 1%). Planted mounds, test sites, top 25 per km² with the full detector: round 134 → 137 of 365 and linear 33 → 37 of 341; default output identical.

Norwegian test mounds by recorded height, top 25 per km², before → after: under 0.5 m 4 → 6 of 53; 0.5–1 m 10 → 17 of 95; 1–2 m 29 → 31 of 103; 2 m and over 12 → 12 of 22; not recorded 31 → 38 of 173. The gain is in low mounds, which the knolls used to outrank.

Adopted. Every benchmark gained except the French spot-check, whose sample is small (24 test tumuli; −2 at 10 per km², +1 at 25). Norway gained most, but remains the hardest benchmark: 23% at 25 candidates per km².

## Likeness of being a mound

*Since replaced by [a learned likeness](#learned-likeness); this section records how the first version was chosen and measured.*

Ranking by height puts the tallest rises first, and on rocky or rolling ground most of them are natural: on the Norwegian tuning sites the top candidates have a median footprint of 150 m² and stand about 2 m, while the registered mounds that are detected but ranked too low are 0.5 m high and 18 m² across. Height alone cannot put a 0.5 m mound above a 2 m knoll. The detector already measures several things that tell them apart, so the score is now multiplied by a **likeness** of being a mound (0–1): a logistic regression on nine of the candidate's measurements (`mounds.likeness_terms`):

| Term | Coefficient | Reading |
|---|---|---|
| log height (m) | +0.78 | taller is likelier, but less than in proportion |
| log footprint area (m²), and its square | −0.17, +0.016 | least likely near 230 m²; smaller and much larger footprints are likelier |
| shape fit: the better of the dome and straight-ridge fits at the top, / 10 | +1.48 | a clean mound shape |
| retention: relief kept when smoothed at 2.5 m | +2.31 | noise bumps, tree throws and narrow spikes keep little |
| flank slope | −2.50 | steep faces are rock and cut edges |
| footprint regularity | +0.62 | convex, with the top on its midline |
| ground roughness 18–30 m out (log) | −0.02 | (no effect) |
| through-ridge (log) | +0.14 | (small; the ridge demotion already applies) |

It was fitted by `benchmarks/fit_likeness.py` on every candidate at the tuning sites of the US, Dutch, Scottish, Welsh and Norwegian benchmarks (about 42,000 candidates, 1,410 of them on a mapped or registered mound), each benchmark weighted equally. Unmapped and unregistered mounds are labelled as not mounds, so the likeness is low for most candidates and is not a calibrated probability; it only orders them. The test sites were not read.

**Does it carry over?** Fitted on four benchmarks and used to rank the fifth (tuning sites, top 10 / 25 / 50 candidates per km²):

| Held-out benchmark | Without likeness | With likeness fitted on the other four |
|---|---|---|
| US (97 mounds) | 41 / 59 / 67 | 43 / 55 / 67 |
| Dutch (98) | 76 / 88 / 93 | 80 / 92 / 95 |
| Scottish (200) | 118 / 145 / 161 | 122 / 147 / 163 |
| Welsh (320) | 160 / 202 / 230 | 182 / 215 / 237 |
| Norwegian (597) | 83 / 149 / 207 | 85 / 160 / 225 |

On every benchmark but one, at every budget, a model that never saw it ranks it better. The US count at 25 per km² is the exception: it moves between 54 and 60 across nearly identical variants of the model, because a few candidates sit at the edge of that budget, one of them covering four markers on one linear mound at Eagle Township.

With the model fitted on all five, on the tuning sites (top 10 / 25 / 50 per km²; default outputs unchanged, since only the order changes):

| Benchmark | Before | After |
|---|---|---|
| US (97) | 41 / 59 / 67 | 43 / 59 / 67 |
| Dutch (98) | 76 / 88 / 93 | 80 / 92 / 95 |
| Scottish (200) | 118 / 145 / 161 | 123 / 147 / 164 |
| Welsh (320) | 160 / 202 / 230 | 184 / 216 / 237 |
| Norwegian (597) | 83 / 149 / 207 | 88 / 159 / 232 |
| French tumuli (23; not used in the fit) | 8 / 13 / 13 | 8 / 11 / 12 |
| Planted round mounds on slopes (277), top 25 per km² | 97 | 114 |
| Planted linear mounds on slopes (250), top 25 per km² | 36 | 31 |

The first version used the dome fit alone as its shape term. It lost 10 of 36 planted linear mounds at 25 per km², mostly on level ground, where they are found as summits that no dome fits; a straight ridge fits them, so the shape term became the better of the two fits and the model was refitted. Planted linear mounds still lose 5 of 36 at 25 per km² (none at the default output), against 17 more round mounds. The two French tumuli lost on the tuning sites are candidates with an irregular footprint or little retention near a register point of unknown precision.

Adopted, and the test sites were scored once (US 17th, Dutch 8th, Scottish 6th, Welsh 4th, Norwegian 3rd and French 5th scoring), top 10 / 25 / 50 candidates per km²:

| Benchmark (default output's candidates) | Before | After | Default output |
|---|---|---|---|
| US test (429) | 31 / 50 / 56 of 80 | 33 / 50 / 59 | 56 → 56 |
| US test, footprint rule | 39 / 54 / 59 of 80 | 41 / 53 / 62 | — |
| Dutch test (1,486) | 51 / 64 / 70 of 77 | 60 / 69 / 73 | 74 → 74 |
| Scottish test (2,632) | 117 / 145 / 157 of 188 | 116 / 143 / 159 | 159 → 159 |
| Welsh test (3,713) | 195 / 219 / 238 of 323 | 206 / 231 / 243 | 242 → 242 |
| Norwegian test (9,203) | 66 / 104 / 133 of 446 | 75 / 110 / 137 | 234 → 234 |
| French test (515) | 12 / 15 / 16 of 24 | 12 / 13 / 16 | 16 → 16 |
| Planted round mounds, test sites, top 25 per km² | 137 of 365 | 175 | identical |
| Planted linear mounds, test sites, top 25 per km² | 37 of 341 | 48 | identical |

Chance is unchanged. Over the five mapped benchmarks the top 25 candidates per km² find 603 instead of 582 of 1,114 mounds, and the planted mounds of both kinds gain on the test sites. The Scottish test sites lose one or two at 10 and 25 per km², the French spot-check two at 25, and the top 25 per km² at the US test sites put five more candidates on mapped roads and buildings (19 instead of 14 of 229; random 15%). By recorded height on the Norwegian test sites (top 25 per km²): under 0.5 m 6 → 5 of 53; 0.5–1 m 17 → 21 of 95; 1–2 m 31 → 33 of 103; 2 m and over 12 → 14 of 22; not recorded 38 → 37 of 173.

Precision floors, test sites, at 10 / 25 / 50 per km²: Dutch 41 / 26 / 15% → 50 / 28 / 17%; Scottish 33 / 20 / 13% → 33 / 20 / 13%; Welsh 28 / 15 / 10% → 30 / 16 / 10%; Norwegian 11 / 8 / 5% → 12 / 8 / 5%. `likeness` is exported for every candidate; `--rank-by-height` ranks without it.

## Learned likeness

The logistic likeness above reads nine numbers. Two experiments showed what more could be had. Gradient-boosted trees on the same nine numbers gained little (the limit was what the model saw, not the model). Describing the terrain around each top as well gained more: how far the ground has fallen below the top in each 1 m ring out to 20 m, how evenly it falls in eight directions, how uneven the rings are, and the slope and roughness of the ground around, all about a plane fitted 20–30 m out (`likeness.context_features`; [METHODS.md](METHODS.md#scoring) lists them). A small neural network on 25 m and 33 m terrain patches around each top did no better than the trees on these descriptors, and a combination of the two no better than either, so the trees were kept: they need only numpy at run time.

Fitted on the tuning sites of four benchmarks and used to rank the fifth (top 10 / 25 / 50 candidates per km², tuning sites):

| Held-out benchmark | Without likeness | Logistic likeness | Trees on registers only | Trees with planted mounds (adopted) |
|---|---|---|---|---|
| US (97 mounds) | 41 / 59 / 67 | 43 / 55 / 67 | 44 / 60 / 68 | 43 / 58 / 68 |
| Dutch (98) | 76 / 88 / 93 | 80 / 92 / 95 | 81 / 91 / 96 | 86 / 91 / 96 |
| Scottish (200) | 118 / 145 / 161 | 122 / 147 / 163 | 130 / 148 / 164 | 126 / 149 / 164 |
| Welsh (320) | 160 / 202 / 230 | 182 / 215 / 237 | 187 / 224 / 238 | 182 / 212 / 237 |
| Norwegian (597) | 83 / 149 / 207 | 85 / 160 / 225 | 93 / 178 / 246 | 104 / 176 / 238 |
| Sum (1,312) | 478 / 643 / 758 | 512 / 669 / 787 | 535 / 701 / 812 | 541 / 686 / 803 |
| Planted round mounds, top 25 per km² (277, US tuning sites) | 97 | 114 | 89 | 126 |
| Planted linear mounds, top 25 per km² (250) | 36 | 31 | 36 | 51 |

**Trees on the registers alone cost small mounds.** They put planted round mounds 0.4–1.2 m high and 8–16 m across lower than the logistic model did (89 instead of 114 of 277), with a likeness of 0.01–0.05 for clean domes on level ground. The main reason is retention: smoothed at 2.5 m, these small mounds keep about half their relief, the registered mounds 0.7, and on register ground most small round bumps are vegetation, rocks or noise. Dropping footprint area and measuring the profile relative to the candidate's height did not help (86–89). Small mounds matter (Maya house mounds are this size), so mounds of the planted benchmark were planted into the tuning DTMs of the Dutch, Scottish, Welsh and Norwegian benchmarks (about 10,000; none on US sites, where the planted benchmark measures the result), and the candidate found on each was added to the training data as a mound, all of them together weighing 0.1 of one benchmark (0.05, 0.1, 0.15, 0.25, 0.5 and 1 were compared; more weight costs the registers, less helps small mounds less). The planted mounds are the same shape as those the benchmark plants, so the planted rows above and below measure partly what was trained: they show that small, clean mounds are no longer pushed down, not how much real small mounds gain.

On the tuning sites with the adopted model, nothing that it was not fitted on got worse: French tumuli (not used in the fit) 8 / 11 / 12 → 8 / 11 / 14 of 23; planted mounds 114 → 124 round and 31 → 53 linear; top candidates on a scheduled monument (precision floor, 10 / 25 / 50 per km²) Scottish 31 / 20 / 13% → 38 / 22 / 14%, Welsh 29 / 17 / 11% → 35 / 19 / 12%; top candidates on US roads and buildings 1 / 2 / 7 → 0 / 2 / 11 (random 5–6%). The default output is unchanged everywhere, since only the order changes.

Adopted, and the test sites were scored once (US 18th, Dutch 9th, Scottish 7th, Welsh 5th, Norwegian 4th and French 6th scoring), top 10 / 25 / 50 candidates per km²:

| Benchmark (default output's candidates) | Logistic likeness | Learned likeness | Chance |
|---|---|---|---|
| US test (429) | 33 / 50 / 59 of 80 | 37 / 52 / 59 | 2 / 5 / 10% |
| US test, footprint rule | 41 / 53 / 62 of 80 | 40 / 55 / 62 | 3 / 7 / 11% |
| Dutch test (1,486) | 60 / 69 / 73 of 77 | 67 / 69 / 73 | 3 / 6 / 11% |
| Scottish test (2,632) | 116 / 143 / 159 of 188 | 132 / 143 / 159 | 3 / 7 / 11% |
| Welsh test (3,713) | 206 / 231 / 243 of 323 | 208 / 234 / 243 | 2 / 4 / 8% |
| Norwegian test (9,203) | 75 / 110 / 137 of 446 | 85 / 119 / 158 | 1 / 2 / 4% |
| French test (515) | 12 / 13 / 16 of 24 | 14 / 15 / 16 | 2 / 5 / 8% |
| Planted round mounds, test sites, top 25 per km² | 175 of 365 | 197 | — |
| Planted linear mounds, test sites, top 25 per km² | 48 of 341 | 93 | — |

Over the five mapped benchmarks the top candidates find 529 / 617 / 692 instead of 490 / 603 / 671 of 1,114 mounds at 10 / 25 / 50 per km², and no benchmark loses at any budget (the US footprint rule loses one at 10 per km²). The top 25 per km² at the US test sites put fewer candidates on mapped roads and buildings: 12 instead of 19 of 229 (random 15%). By recorded height on the Norwegian test sites (top 25 per km²): under 0.5 m 5 → 3 of 53; 0.5–1 m 21 → 26 of 95; 1–2 m 33 → 38 of 103; 2 m and over 14 → 14 of 22; not recorded 37 → 38 of 173.

## Re-ranking from a reviewer's verdicts

A reviewer's verdicts say what mounds look like on their own ground, which no model fitted elsewhere knows. Once a reviewer has called three candidates mounds and three not mounds, the Review tab can re-rank the rest (`review.adapted_scores`): a logistic regression on the reviewed candidates, over the likeness model's log-odds and the 49 features it read, standardized on them and strongly regularized (C = 0.1), corrects the likeness for that run.

`benchmarks/adapt_reviewer.py` simulates it. Each benchmark stands in for a new region: its tuning sites are ranked with the likeness model fitted on the other four, a simulated reviewer judges the top candidates at every site (calling a candidate a mound when it lies on a mapped or registered mound), the correction is fitted on those calls, and the rest are re-ranked. Mounds found among the top 25 / 50 candidates per km²:

| Benchmark (mounds) | Likeness model | Reviewer judged the top 3 per km² | Top 10 per km² |
|---|---|---|---|
| US (97) | 58 / 68 | 58 / 67 | 59 / 66 |
| Dutch (98) | 91 / 96 | 93 / 96 | 94 / 97 |
| Scottish (200) | 149 / 164 | 155 / 165 | 154 / 166 |
| Welsh (319) | 212 / 237 | 228 / 243 | 232 / 243 |
| Norwegian (597) | 176 / 238 | 184 / 247 | 176 / 238 |
| All (1,311) | 686 / 803 | 718 / 818 | 715 / 810 |

With 5 and 20 per km² judged, the top 25 per km² find 706 and 712 (50 per km²: 803 both), and the US sites lose up to 5 of 68 at 50 per km² (C = 0.01 was weaker and cost the Norwegian sites up to 16). The gain is largest where the registered mounds share a look the model fitted elsewhere does not weigh enough (the Welsh cairns), and nothing where they do not stand out from the ground (Norway, top 10 judged). A real reviewer would also call unregistered mounds mounds, which these benchmarks count as false, so the simulation understates what the correction gives on a reviewer's own terms. It changes nothing until a reviewer asks for it, and the precision counts in the Review tab always use the original ranking.

Verdicts do not carry over from one part of a region to another. With the sites of each benchmark split in two, the correction fitted on the top 10 candidates per km² of one half re-ranked the other half, which had no verdicts, and then the halves were swapped: the top 25 / 50 per km² found 678 / 782 instead of 682 / 797 (with 3 per km² judged, 678 / 792). The Welsh sites gained (217 / 236 → 230 / 243), the US sites lost most (59 / 68 → 42 / 57), with six or seven sites per half. So the app and `--adapt` re-rank a run only from that run's own verdicts.

## French tumuli (spot-check)

`benchmarks/fr_tumuli.py` checks that detection carries over to France's open LiDAR (IGN LiDAR HD, which `--bbox` downloads in France). It is a spot-check, not a benchmark like the Dutch and Scottish ones, because its answer key is weaker:

- **Answer key:** historic monuments in the Mérimée register (Ministère de la Culture, Licence Ouverte 2.0) designated a tumulus whose title names one tumulus ("Tumulus de Kerlabour", "Tertre tumulaire de Kerleven"), with dolmens, groups ("Sept tumuli d'Ibarnaba") and titles naming other features ("Tertre tumulaire et menhir") left out: 70 tumuli. The register gives one point per monument, of unstated precision, and some protected tumuli have been ploughed level. A tumulus is found if a candidate lies within 25 m of its point (the US rule for points).
- **Sites:** grouped as in the other benchmarks (within 800 m), boxes padded by 200 m, alternately tuning and test: 62 sites, of which 40 have LiDAR HD so far (most of the missing ones are in Brittany).
- **Terrain:** IGN LiDAR HD 0.5 m DTM, downloaded by MayaScan's own `--bbox` code and averaged to 1 m.

Both halves were scored once with the detector as it stood when the check was added (December 2026), before any change was made for it. A second scoring, after candidates were placed at their highest point, gave 9 / 13 / 13 and 16 of 23 on the tuning sites and 14 / 14 / 16 and 16 of 24 on the test sites ([details](#candidates-placed-at-their-highest-point)):

| French tumuli | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output |
|---|---|---|---|---|
| Tuning sites (19 sites, 23 tumuli, 3.9 km²) | 9/23 = 39% (chance 2%) | 12/23 = 52% (chance 5%) | 12/23 = 52% (chance 8%) | 15/23 = 65% (chance 25%), 685 candidates |
| Test sites (21 sites, 24 tumuli, 4.2 km²) | 15/24 = 62% (chance 2%) | 15/24 = 62% (chance 4%) | 16/24 = 67% (chance 8%) | 17/24 = 71% (chance 19%), 515 candidates |
| Tuning sites, learned likeness ([details](#learned-likeness)) | 8/23 = 35% (chance 2%) | 11/23 = 48% (chance 5%) | 14/23 = 61% (chance 8%) | 16/23 = 70% (chance 25%), 685 candidates |
| Test sites, learned likeness (6th scoring) | 14/24 = 58% (chance 2%) | 15/24 = 62% (chance 5%) | 16/24 = 67% (chance 8%) | 16/24 = 67% (chance 19%), 515 candidates |
| Tuning sites, with Maya-like shapes (current; [details](#maya-like-structures-planted)) | 8/23 = 35% (chance 2%) | 12/23 = 52% (chance 5%) | 12/23 = 52% (chance 8%) | 16/23 = 70% (chance 25%), 685 candidates |
| Test sites, with Maya-like shapes (current; 7th scoring) | 14/24 = 58% (chance 2%) | 15/24 = 62% (chance 5%) | 17/24 = 71% (chance 8%) | 16/24 = 67% (chance 19%), 515 candidates |

The samples are small (95% interval at 25 per km² on the test sites: 38–81%). Hillshades of the 20 misses at 25 per km² show what the key measures:

- Nothing visible at or near the point, mostly in fields, in 9 (6 tuning, 3 test): most likely ploughed level.
- A mound 25–45 m from the point, in 5: three on the tuning sites (ranked 1st, 4th and 27th by the detector), two on the test sites (one with a top candidate on it). The register's point is off the mound.
- Low, broad swellings ranked below the budget, in 3, and two clear mounds ranked too low: a large flattened, restored tumulus among houses (55th), and a mound on a slope edge (11th, budget 4).
- A gap in the data under woodland, filled by triangles, in 1.

So most misses are in the key, not the detector. As for the other countries, detection is best on well-preserved mounds; levelled tumuli in farmland are beyond any terrain-based detector.

## Norwegian burial mounds

`benchmarks/no_gravhauger.py` is a fifth check, on the glaciated, rocky ground of Norway, and the only one that measures recall by a mound's height:

- **Answer key:** every burial mound (*gravhaug*) and burial cairn (*gravrøys*) in Riksantikvaren's register of individual monuments (Askeladden, published on Geonorge; Norwegian Licence for Open Government Data): 50,979 with an outline, about half of each kind. Mounds the register marks as not visible in the terrain are left out (1,955). Each is scored at its outline's centroid with the rule for outlines (within the equivalent radius plus 10 m). About 21% of outlines are a 75 m² standard symbol and 2% a 3 m² dot, drawn where no outline was measured, so some positions are approximate.
- **Heights:** the register's descriptions usually state the mound's size ("Rundhaug. D 8m, h 0,5m", "Høyde: opptil 0,7m"). The benchmark reads the first stated height: 58% of visible mounds have one, and 59% of those are under 1 m high, lower than most Welsh or Scottish monuments.
- **Sites:** mounds within 800 m of each other form a group; one group in 30 is kept (by a hash of its first mound's id), padded by 200 m, unless its box exceeds 9 km² (groups chained along a coast or valley). Every visible registered mound inside a kept box is in its key. Kept sites alternate between tuning and test: 125 tuning sites (597 mounds) and 122 test sites (446 mounds).
- **Terrain:** Kartverket's national 1 m DTM (CC BY 4.0), downloaded by MayaScan's own `--bbox` code.
- **Precision floor:** top candidates within 10 m of any registered burial mound or cairn, visible or not.

Both halves were scored once with the detector as it stood when the benchmark was added (December 2026), before any change was made for it:

| Norwegian burial mounds | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output |
|---|---|---|---|---|
| Tuning sites (125 sites, 597 mounds, 64.9 km²) | 65/597 = 11% (chance 1%) | 129/597 = 22% (chance 2%) | 210/597 = 35% (chance 4%) | 341/597 = 57% (chance 9%), 9,160 candidates |
| Test sites (122 sites, 446 mounds, 51.6 km²) | 56/446 = 13% (chance 1%) | 86/446 = 19% (chance 2%) | 122/446 = 27% (chance 4%) | 234/446 = 52% (chance 12%), 9,203 candidates |
| Test sites, steep-faced tops ranked lower ([details](#steep-faced-knolls)) | 66/446 = 15% (chance 1%) | 104/446 = 23% (chance 2%) | 133/446 = 30% (chance 4%) | 234/446 = 52% (chance 12%), 9,203 candidates |
| Test sites, with Maya-like shapes (current; [details](#maya-like-structures-planted)) | 84/446 = 19% (chance 1%) | 116/446 = 26% (chance 2%) | 159/446 = 36% (chance 4%) | 234/446 = 52% (chance 12%), 9,203 candidates |
| Test sites, learned likeness ([details](#learned-likeness)) | 85/446 = 19% (chance 1%) | 119/446 = 27% (chance 2%) | 158/446 = 35% (chance 4%) | 234/446 = 52% (chance 12%), 9,203 candidates |
| Test sites, logistic likeness ([details](#likeness-of-being-a-mound)) | 75/446 = 17% (chance 1%) | 110/446 = 25% (chance 2%) | 137/446 = 31% (chance 4%) | 234/446 = 52% (chance 12%), 9,203 candidates |
| Original LRM detector, test sites | 18/446 = 4% (chance 1%) | 29/446 = 7% (chance 1%) | 36/446 = 8% (chance 1%) | 36/446 = 8% (chance 1%), 998 candidates |

Under the footprint rule the test sites give 90 / 121 / 161 of 446 (chance 4 / 6 / 8%). At 10 candidates per km², at least 9% of candidates lie on a registered burial mound or cairn on both halves (random 1%).

By the height the register records (test sites; the tuning sites are similar):

| Recorded height | Mounds | Top 25 / km² | Default output |
|---|---|---|---|
| under 0.5 m | 53 | 4/53 = 8% | 27/53 = 51% |
| 0.5–1 m | 95 | 10/95 = 11% | 52/95 = 55% |
| 1–2 m | 103 | 29/103 = 28% | 62/103 = 60% |
| 2 m and over | 22 | 12/22 = 55% | 18/22 = 82% |
| not recorded | 173 | 31/173 = 18% | 75/173 = 43% |

This is the hardest benchmark. Most mounds are detected (the default output finds half of them) but ranked low: the default output here is dense (about 180 candidates per km²), because bedrock knolls, boulders and the ridges of glaciated ground form summits everywhere, and many stand 2–4 m, taller than most burial mounds. Ranking by height puts them first. Low stone cairns on bare rock (0.3 m on a rocky coast) cannot be told apart from the rock around them by terrain alone.

## Mounds on slopes

Prominence is measured against the saddle on the uphill side, so it shrinks on slopes: a 1 m mound 10 m across keeps 0.65 m on a 2% grade and 0.3 m on 6%, and on steeper ground a small mound is not a summit at all. The dome fit was added for these mounds (see [METHODS.md](METHODS.md)). Few mapped mounds sit on slopes, so the US benchmark cannot measure it. `benchmarks/slope_mounds.py` does instead:
- It plants synthetic mounds into the real DTMs of the benchmark sites. Round mounds are 0.4–1.2 m high and 8–16 m across; linear mounds are 0.4–1.0 m high and 28–66 m long.
- Up to four of each kind go into each slope class at each site, two plantings per site, away from mapped mounds.
- A planted mound counts as found if a candidate lies within its radius plus 5 m of its crest: its centre, or anywhere along the top of a linear mound. Before December 2026 a linear mound counted only near its centre, which undercounted them, since the highest point of a flat crest can be anywhere along it.

The planted mounds have the same smooth profile as the dome template, so these are upper bounds for real mounds of the same size. Real mounds are eroded, irregular and often smaller.

**Tuning sites** (used to choose the dome-fit settings). Default output, 11th-scoring DTMs (the ridge fit for linear mounds is in [the next section](#linear-mounds-on-slopes)):

| Detector | Mound | 0–3% | 3–7% | 7–12% | 12–20% | 20–35% | Candidates / km² |
|---|---|---|---|---|---|---|---|
| Summits only | round | 72/87 | 25/71 | 2/50 | 2/41 | 1/28 | 36 |
| Summits + dome fit | round | 82/87 | 57/71 | 33/50 | 22/41 | 12/28 | 40 |
| Summits only | linear | 75/84 | 29/66 | 11/45 | 1/32 | 2/24 | 36 |
| Summits + dome fit | linear | 75/84 | 30/66 | 12/45 | 1/32 | 2/24 | 40 |

**Held-out test sites** (scored after the settings were fixed; 11th scoring). Default output:

| Detector | Mound | 0–3% | 3–7% | 7–12% | 12–20% | 20–35% | Candidates / km² |
|---|---|---|---|---|---|---|---|
| Summits only | round | 87/110 | 39/87 | 9/79 | 2/56 | 1/33 | 38 |
| Summits + dome fit | round | 102/110 | 68/87 | 54/79 | 24/56 | 8/33 | 44 |
| Summits only | linear | 82/106 | 41/81 | 16/76 | 12/49 | 5/29 | 38 |
| Summits + dome fit | linear | 82/106 | 41/81 | 17/76 | 12/49 | 5/29 | 44 |

Most planted linear mounds on level ground are found (75 of 84 on the tuning sites); on slopes of 7% or more few are, and the round dome template does not help them. Among the top 25 candidates per km² (default ranking), planted round mounds on 3–20% slopes go from 15 of 161 to 50 of 161 on the tuning sites, and from 25 of 221 to 82 of 221 on the test sites. That ranking has a cost: dome candidates outrank planted linear mounds, which fall from 47 to 33 of 249 on the tuning sites and from 68 to 34 of 342 on the test sites, most of them on level ground. In the default output, linear mounds are unaffected (two more are found on the tuning sites, one on the test sites).

At Effigy Mounds the dome fit finds the rows of conical mounds along the ridge crests, which prominence alone missed:

![Effigy Mounds detections](../assets/effigy_detections.png)

*`mayascan --bbox -91.192,43.088,-91.177,43.097` with default settings. Orange: candidates found as summits. Blue: candidates found only by the dome fit. Green: the three mounds mapped in OpenStreetMap, none of which sits on a mound visible in this LiDAR. The large orange outlines are ridge ends that stand above their saddles, traced at half their prominence; several mounds sit on them.*

## Linear mounds on slopes

Prominence finds linear mounds on level ground, and the round dome fit finds round mounds on slopes, but a linear mound on a slope is neither a summit nor a dome: its crest runs level along the contour, or down the slope. The ridge fit looks for them (see [METHODS.md](METHODS.md)). At every cell it fits a straight piece of ridge (cos² across, level along, 3, 5 or 7 m half-width, in 8 orientations) on a quadratic surface, as the dome fit does for domes. A peak of the fit becomes a linear candidate only if its crest ends within 70 m: followed along the fitted orientation, allowing 12° of bend, the ridge height must fall below 40% of its peak at both ends. Roads, levees, field banks and long natural ridges run on and are left out. Taller short ridges (over 2 m) are left out too: they are terrace edges and spurs, and built linear mounds are low. Linear candidates rank at 0.3 of their height, after summits and domes of similar height, since they are a newer and less certain kind. A crest that already carries a summit or dome adds nothing.

Planted mounds, default output (summits + dome fit, without and with the ridge fit; linear mounds matched along their crest; 11th-scoring DTMs):

| Sites | Mound | 0–3% | 3–7% | 7–12% | 12–20% | 20–35% | Candidates / km² |
|---|---|---|---|---|---|---|---|
| Tuning, without | linear | 75/84 | 30/66 | 12/45 | 1/32 | 2/24 | 40 |
| **Tuning, with** | **linear** | **76/84** | **50/66** | **30/45** | **15/32** | **10/24** | **43** |
| Test, without | linear | 82/106 | 41/81 | 17/76 | 12/49 | 5/29 | 44 |
| **Test, with** | **linear** | **85/106** | **59/81** | **48/76** | **23/49** | **7/29** | **47** |

When the ridge fit was added (measured on the DTMs of the 10th scoring, before the sparse-ground fill): planted round mounds were unchanged, at the default output and among the top 25 per km², on both splits, and so were planted linear mounds among the top 25 per km². On the mapped US mounds every budget is unchanged on both splits; the default output finds one more mapped mound on the tuning sites (a marker at Effigy Mounds' Great Bear group) and none more on the test sites, with 5% (tuning) and 8% (test) more candidates. On the test sites slightly more top candidates sit on mapped roads, rails and buildings: 16 of 223 at 25 per km² against 14, and 27 of 448 at 50 per km² against 23 (random 15%), mostly ditch banks and cuts beside roads. On the tuning sites that count did not change.

These are smooth planted mounds of the template's own shape, so the gain on slopes is an upper bound. Real linear and effigy mounds are eroded and irregular; effigies with limbs and bends fit a straight template only in pieces. The fit costs about 4 seconds per km² on one core and about 1 second on all cores of a 10-core laptop, with identical results.

What was tried on the way (tuning sites):
- Linear candidates ranked at their full height: the top 25 per km² lost 3 mapped mounds and 12 planted round mounds, displaced mainly by tall short ridges (natural spurs and terrace edges up to 5 m). Capping the height at 2 m removed the mapped-mound loss; a rank factor of 0.7 or 0.5 still cost 2–5 planted round mounds; 0.3 cost nothing.
- Following the crest on the best-fitting orientation's map instead of one map per orientation was cheaper in memory but lost about 15% of the gain, because crossing features made crests look longer.
- Following the crest within 2 cells of the fitted orientation let highway embankments 10° off it look as if they ended.

## Sparse point clouds

Most of the benchmark's 3DEP data has 2–11 ground points per m². Older LiDAR, and ground under dense canopy, can have under one. To see what that does, the tuning sites' ground points were thinned (every *n*th point) to about 2, 1 and 0.5 per m² and gridded again.

Gridded as before (the lowest point within √2 cells of each cell centre), sparse ground leaves scattered empty cells: 3–11% of the data at 0.5 points per m². They chain into networks that reach the edge of the raster, where the detector treats them as the edge of the data, and no summit next to an empty cell is used. At 0.5 points per m² the default output found 39 of 93 mapped mounds still on data (chance 7%), against 62 of 97 at full density, and the planted-mound benchmark could not even place its mounds.

Ways to fill the gaps, tried on the tuning sites:
- **Fill every empty cell** from its neighbours (PDAL's `window_size`, or a Gaussian mean of the valid cells around each gap). This recovers most of the loss at 0.5 points per m², but at full density it adds 46–102 candidates and loses 1–7 mapped mounds in the top budgets. Empty cells in dense data mark cliff faces, building walls and water edges, and filling them makes ramps that the dome fit reads as 4–5 m domes.
- **Grid sparse inputs with a wider radius**, chosen from the input's overall density. Full-density results stay the same, but a survey tile would decide from its own points and could disagree with one large run, so it was not used.
- **Fill only where the ground is sparse** (adopted). PDAL grids the same points a second time, taking the lowest point within 2.26 cells and counting the points. An empty cell takes that value only where the ground near it is sparse: the mean count over the cells that have points within about 5 m is under 0.8 points per cell. A void in dense data (a building, water, the edge of the survey) has dense ground around it and stays empty, and because the rule is local, a tiled survey still gives exactly the candidates of one run. A threshold of 1.5 points per cell did as well at 0.5 points per m², slightly worse at 1 per m² (54 instead of 57 mapped mounds at 25 per km²), and changed more at full density (401 candidates instead of 389).

Tuning sites, by ground point density (default settings):

| Ground points per m² | DTM | Mapped, 10 / 25 / 50 per km² | Default output |
|---|---|---|---|
| Full (2–11) | without fill | 40 / 58 / 67 of 97 | 62/97 = 64% (chance 11%), 380 candidates |
| Full (2–11) | **with fill** | **40 / 58 / 66 of 97** | **62/97 = 64% (chance 11%), 389 candidates** |
| 1 | without fill | 38 / 55 / 60 of 96 | 56/96 = 58% (chance 10%), 358 candidates |
| 1 | **with fill** | **39 / 57 / 63 of 97** | **59/97 = 61% (chance 11%), 402 candidates** |
| 0.5 | without fill | 29 / 40 / 43 of 93 | 39/93 = 42% (chance 7%), 212 candidates |
| 0.5 | **with fill** | **39 / 58 / 62 of 97** | **59/97 = 61% (chance 11%), 375 candidates** |

Mounds whose marker lands on an empty cell drop out of the count (93 of 97 at 0.5 points per m² without the fill). Planted mounds on the tuning sites at 0.5 points per m² with the fill: 168 of 239 round mounds (70%) and 150 of 218 linear mounds (69%) found at the default output, against 74% and 72% at full density; fewer can be planted on steep slopes, where sparse ground leaves more voids.

Held-out test sites (11th scoring):

| Ground points per m² | DTM | Mapped, 10 / 25 / 50 per km² | Default output |
|---|---|---|---|
| Full | without fill (10th scoring) | 34 / 51 / 57 of 80 | 57/80 = 71% (chance 9%), 395 candidates |
| Full | **with fill** | **33 / 51 / 55 of 80** | **57/80 = 71% (chance 10%), 429 candidates** |
| 0.5 | without fill | 25 / 42 / 46 of 76 | 40/76 = 53% (chance 6%), 220 candidates |
| 0.5 | **with fill** | **32 / 45 / 54 of 80** | **53/80 = 66% (chance 10%), 429 candidates** |

At full density the fill has a cost on the test sites that the tuning sites barely showed: 9% more candidates and one or two fewer mapped mounds at 10 and 50 per km². Most of it is at two wooded bluff sites, Casper Bluff (49 → 64 candidates) and the central Pinson Mounds (45 → 62), whose native ground has sparse patches under forest. Gaps used to keep the detector out of those patches; now it looks there, and some of what it finds outranks a mapped mound. Planted mounds on the test sites barely move (round 255 → 256 of 364–365 at the default output, 138 → 134 at the top 25 per km²; linear 225 → 222 of 341–342). Fewer top candidates sit on mapped roads, rails and buildings (24 of 459 at 50 per km² against 27 of 448). The fill was kept because without it, data with half a ground point per m² loses about a third of its mounds at the default output, and data with one loses a tenth; `--no-sparse-fill` gives the previous DTM. It doubles the time PDAL takes to grid (Cahokia, 4.8 km²: 6 s → 13 s).

## DEM products as input

MayaScan also reads DTM rasters, and many people download the USGS 3DEP 1 m DEM instead of point clouds. To see what that costs, the DEM was fetched for every tuning site from the 3DEPElevation image service, bilinearly resampled onto the 1 m grid of the benchmark's own DTM, and run with default settings. Nothing was tuned for it:

| Input (tuning sites) | Mapped, 10 / 25 / 50 per km² (of 97) | Default output | Candidates by kind (summit / dome / linear) |
|---|---|---|---|
| MayaScan's DTM from the ground points (lowest point per cell) | 40 / 58 / 66 (chance 3 / 6 / 11%) | 62/97 (chance 11%), 389 candidates | 340 / 30 / 19 |
| USGS 3DEP 1 m DEM | 40 / 51 / 53 (chance 3 / 6 / 11%) | 64/97 (chance 15%), 658 candidates | 510 / 113 / 35 |
| The same DEM with MayaScan's voids (buildings, water, cliff faces) cut out | 38 / 53 / 59 (chance 3 / 6 / 11%) | 64/97 (chance 13%), 495 candidates | |

The DEM finds the same mounds at the top of the list but reports 70% more candidates, so the mounds further down rank lower. About half of the difference comes from voids: the DEM is interpolated across buildings, water and cliff faces, where a DTM made from points has no data and nothing is reported, and the edges of those patches read as summits and domes. The rest comes from the surface itself: it sits 4–29 cm above the lowest-point DTM (median by site), may come from a different acquisition, and is smoother, which lets more low bumps through, as gridding with the mean of the points did ([What did not work](#what-did-not-work)). Marking cells too smooth to be measured (interpolated) as voids removed almost nothing (658 → 656 candidates), and a floor under the fit residual would not help either: the fits' residuals on the DEM are only about 20% smaller.

So for ranking, point clouds are better input than the DEM made from them. A DEM still finds most mapped mounds at the default output; review it further down the list, or with a higher `--mound-min-prominence`.

## DTM resolution

The detector was designed and tuned on 1 m DTMs. The tuning sites' ground points were also gridded at 0.5 m and 2 m (default settings otherwise):

| Resolution (tuning sites) | Mapped, 10 / 25 / 50 per km² | Default output |
|---|---|---|
| 0.5 m | 37 / 50 / 61 of 96 (chance 3 / 6 / 11%) | 58/96 (chance 11%), 398 candidates |
| **1 m (default)** | **40 / 58 / 66 of 97 (chance 3 / 6 / 11%)** | **62/97 (chance 11%), 389 candidates** |
| 2 m | 39 / 48 / 59 of 97 (chance 3 / 6 / 12%) | 58/97 (chance 11%), 387 candidates |

Finer is not better: at 0.5 m a cell holds a quarter of the points, so the lowest point per cell is noisier, and the smoothing and fit windows (set in metres) see more of that noise. At 2 m small mounds lose their shape. The command line prints a note when another resolution is asked for. DTM rasters finer than 1 m are averaged to 1 m; coarser ones keep their own resolution, with a warning.

## Point classes

The benchmark downloads USGS-classified ground points only. A delivered LAZ file usually holds every class: ground, vegetation, buildings, water, noise. Until December 2026 MayaScan gridded a local file from the lowest of all its points unless `--try-smrf` was given. To measure what that did, the tuning sites were downloaded with every class except noise and gridded three ways (default settings otherwise):

| Gridding | Mapped, 10 / 25 / 50 per km² (of 97) | Default output | On roads, rails or buildings at 50 per km² |
|---|---|---|---|
| Lowest of all points (the old default for local files) | 6 / 14 / 29 (chance 2 / 5 / 9%) | 66/97 (chance 29%), 2,520 candidates | 26/484 |
| **The file's ground class (2), the default now** | **40 / 58 / 66 (chance 3 / 6 / 11%)** | **62/97 (chance 11%), 389 candidates** | **4/454** |
| SMRF reclassification (`--try-smrf`) | 41 / 52 / 65 (chance 3 / 6 / 11%) | 61/97 (chance 12%), 547 candidates | 11/479 |

The lowest of all points keeps roofs, where no ground point lies under them, and low vegetation wherever the canopy hides the ground; the ranking is then little better than chance. Gridding the ground class gives the same DTM, cell for cell, as the ground-only download, so every other number in this document applies to classified files too. SMRF found fewer mapped mounds at 25 per km² and reported 40% more candidates than the data provider's own classification, so it is now only for files without one; the app's SMRF box is off by default.

Two bugs were found on the way. The download filter that was meant to drop noise (`Classification![7:7],Classification![18:18]` in one `filters.range`) kept every point, because PDAL ORs ranges of the same dimension; each class is now dropped in its own stage. And SMRF stopped on some 3DEP datasets that store return number 0 for some points, so `--all-classes` failed there; return numbers of 0 are now set to 1 first.

## Synthetic tile

`benchmarks/run_synthetic.py` builds a 500 × 500 m point cloud and scores each shipped preset against it. A mound counts as found if a candidate lies within 8 m. The tile contains:
- 15 Gaussian mounds, 0.33–0.62 m tall with σ = 3–6 m
- 2 elongated ridges as false-positive traps

| Preset | Recall | False positives | Chance baseline |
|---|---|---|---|
| Mound prominence (default) | 13/15 (87%) | 0 | 1.0% |
| LRM: Balanced | 9/15 (60%) | 0 | 0.7% |
| LRM: Strict | 0/15 (0%) | 0 | 0.0% |
| LRM: Exploratory | 8/15 (53%) | 0 | 0.6% |
| LRM: Karst / low-relief | 12/15 (80%) | 0 | 0.9% |
| LRM: Demo / mixed terrain | 3/15 (20%) | 0 | 0.2% |

- The prominence detector keeps elongated features on purpose, since linear and effigy mounds are real, so the planted ridges can appear. Earlier versions reported the taller one (0.40 m); since DTM grids are snapped to whole cells it scores just under the 0.3 m threshold.
- Its two misses are the two smallest mounds (0.33 and 0.35 m tall, σ = 3 m), which smoothing brings under the 0.3 m default.
- Earlier versions of the README reported 14/15 for the LRM detector. That figure could not be reproduced: the documented command scored 2/15 on the commits from that period.

This shows that detection, outlining and georeferencing are consistent on idealized mounds. It says nothing about real sites.

## Earlier negative result at Effigy Mounds

An earlier benchmark compared the LRM detector with two mound positions at Effigy Mounds National Monument. It found neither within 25 m, against a 6.6% chance baseline. An earlier version of this project had reported that run as "100% recall" at a 100 m radius, where random points hit 61% of the time; that claim was retracted. The relief signal near bluff edges reaches several meters, swamping 1 m mounds. That finding led to the prominence detector. Both Effigy Mounds sites are now part of the US benchmark, where they remain among the hardest.

![Bundled demo tile: LRM candidates versus known mounds](../assets/demo_effigy.png)

## Maya-like structures (planted)

The registers above hold round barrows and cairns. Maya house mounds and platforms are mostly rectangular and flat-topped, a shape the registers hardly hold, and nothing measured how the ranking treats them. `benchmarks/maya_planted.py` plants idealized ones into real terrain:

- **House mounds:** 0.2–0.8 m high, 4–12 m long and 4–9 m wide, with edges that slump over 1–2 m.
- **Platforms:** 1–3 m high, 12–30 m long and 10–25 m wide, with sides 2–4 m wide.

Both are flat-topped rectangles at random orientations, eight of each per DTM, at least 60 m apart, 45 m from the edge of the data and 50 m from mapped mounds. A structure counts as found when a candidate's top lies on it or within 5 m. The terrain is the US benchmark's DTMs, or any 1 m DTM: here also a 1 m DTM of one G-LiHT transect over Yucatán lowland forest (6 plantings, 6.4 km² in all; the transect's location is not published).

With the learned likeness as it was, flat-topped structures were ranked low. Among the top 25 candidates per km² on the US tuning sites were only 35 of 97 platforms, 1–3 m high, though the default output held 84. Probably because a flat top fits a dome poorly, and the registers taught the trees that a mound rises to a peak.

So, as with the small mounds, structures from the same generator were planted into the tuning DTMs of the Dutch, Scottish, Welsh and Norwegian benchmarks (none on US or Maya ground), and the candidate on each was added to the training data as a mound. Together they weigh 0.02 of one benchmark: 0.01, 0.02, 0.05, 0.1 and 0.2 were compared on the tuning sites, and more weight cost the registers (mostly the Dutch and Norwegian) without finding more platforms. **This is circular:** the model is trained on the shapes this benchmark plants, so its rows show that clean, flat-topped structures are no longer pushed down. They do not show how real, eroded Maya structures under forest are ranked. That needs a map of real structures ([below](#why-there-is-no-maya-benchmark)).

Planted structures found among the top 25 candidates per km² (the default output, which ranking does not change, in brackets):

| Terrain | Structure | Learned likeness | With Maya-like shapes |
|---|---|---|---|
| US tuning sites (9.1 km²) | house mounds | 19 of 78 (55) | 18 |
| | platforms | 35 of 97 (84) | 58 |
| US test sites (9.2 km²) | house mounds | 29 of 85 (51) | 33 |
| | platforms | 57 of 109 (100) | 81 |
| G-LiHT transect, Yucatán (6.4 km²) | house mounds | 15 of 48 (39) | 21 |
| | platforms | 40 of 48 (48) | 48 |

Most house mounds missed at 25 per km² are in the default output but rank below the budget, among the terrain's own bumps of similar height.

On everything else, fitted on four benchmarks and ranking the fifth (top 10 / 25 / 50 per km², tuning sites), the sum is within the noise of the learned likeness: 540 / 682 / 797 against 541 / 686 / 803 of 1,312 (US 41 / 59 / 68, Dutch 86 / 91 / 97, Scottish 127 / 148 / 163, Welsh 183 / 217 / 236, Norwegian 103 / 167 / 233). French tumuli (not in the fit), tuning sites: 8 / 11 / 14 → 8 / 12 / 12 of 23. Planted mounds (tuning sites, top 25 per km²): round 124 → 126 of 277, linear 53 → 52 of 250.

Adopted, and the test sites were scored once (US 19th, Dutch 10th, Scottish 8th, Welsh 6th, Norwegian 5th and French 7th scoring), top 10 / 25 / 50 candidates per km²:

| Benchmark (default output's candidates) | Learned likeness | With Maya-like shapes | Chance |
|---|---|---|---|
| US test (429) | 37 / 52 / 59 of 80 | 36 / 54 / 59 | 2 / 5 / 10% |
| US test, footprint rule | 40 / 55 / 62 of 80 | 37 / 57 / 62 | 3 / 7 / 11% |
| Dutch test (1,486) | 67 / 69 / 73 of 77 | 63 / 70 / 73 | 3 / 6 / 11% |
| Scottish test (2,632) | 132 / 143 / 159 of 188 | 131 / 147 / 159 | 3 / 7 / 11% |
| Welsh test (3,713) | 208 / 234 / 243 of 323 | 208 / 232 / 241 | 2 / 4 / 8% |
| Norwegian test (9,203) | 85 / 119 / 158 of 446 | 84 / 116 / 159 | 1 / 2 / 4% |
| French test (515) | 14 / 15 / 16 of 24 | 14 / 15 / 17 | 2 / 5 / 8% |
| Planted round mounds, test sites, top 25 per km² | 197 of 365 | 196 | — |
| Planted linear mounds, test sites, top 25 per km² | 93 of 341 | 100 | — |

Over the five mapped benchmarks the top candidates find 522 / 619 / 691 instead of 529 / 617 / 692 of 1,114 mounds: within noise. The largest loss is 4 Dutch barrows at 10 per km², which the Dutch tuning sites, ranked by a model fitted without them, did not show (86 against 86). Top candidates on US roads and buildings: 12 of 229 at 25 per km², as before (random 15%). Precision floors, test sites, at 10 / 25 / 50 per km²: Dutch 52 / 28 / 18%, Scottish 36 / 20 / 13%, Welsh 30 / 16 / 10%, Norwegian 14 / 8 / 6%. It was adopted because a 2 m platform ranked below the budget is a plain fault in a tool meant for Maya survey, and fixing it cost no benchmark more than its noise.

## Why there is no Maya benchmark

The public Belize tiles used during development (OpenTopography `OTDS.022019.32616.2`) are height-normalized. Their [metadata](https://opentopography.s3.sdsc.edu/dataspace/OTDS.022019.32616.2/docs/western_belize_metadata.pdf) says they "have been normalized and have no ground or topography data". In all 13 tiles checked, ground returns average within 0.003 m of zero.

A relief model of such a tile measures normalization residuals, not terrain, so earlier Belize demo results were removed. The pipeline warns when its input looks height-normalized and records `suspected_height_normalized` in `run_params.json`. The check flags a DTM whose median is within 0.25 m of zero and whose 1st–99th percentile spread is under 2 m. That covers every normalized tile checked, and it no longer flags real coastal ground such as Crystal River.

Two public sources were checked in December 2026:
- **Chactún** ([Kokalj et al. 2023](https://doi.org/10.1038/s41597-023-02455-x), [data](https://doi.org/10.6084/m9.figshare.22202395)) has hand-drawn masks of Maya buildings, platforms and aguadas. Its ALS layers are 8-bit visualizations (sky-view factor, openness, slope) without elevation, and its 480 × 480 tiles are not georeferenced, so the masks cannot be matched to any DTM.
- **NASA G-LiHT transects over the Yucatán** ([Scholar@UC](https://scholar.uc.edu/collections/v979v484m), public domain) have ground points and 33 cm DEMs, but no map of structures. The ground points are TerraScan FastBinary files named `.laz`; MayaScan reads the DEMs directly (`-i dem.tif`).

Two more were checked in December 2026. The PACUNAM LiDAR Initiative's structure points ([Canuto et al. 2018 data](https://doi.org/10.5061/dryad.k51j708), CC0) are geo-masked, deliberately shifted to protect the sites, and its LiDAR is not public. The structures mapped on G-LiHT for [Britton et al. 2025](https://doi.org/10.1007/s10816-025-09741-5) (about 3,500) are available on request.

Leads checked the same month, none with a public download of structures on public LiDAR: the Valeriana survey in Campeche ([Auld-Thomas et al. 2024](https://doi.org/10.15184/aqy.2024.148)) describes LiDAR, DTMs and 6,764 interpreted structures as available through Tulane with INAH permission; Becan has a public ground-survey structure map but no public LiDAR; and a 2025 regional study points to a map server that could not be reached.

On one G-LiHT Centro_NFI transect (about 1 km² of data, 5.5 ground points/m²), the default output was 58 candidates. The top three sit on rectangular platforms and on a structure next to a depression. Many of the lower ones are 0.3–0.5 m bumps a few metres across in rough ground, and they change with the interpolation: MayaScan's DTM of the ground points and the published DEM of the same transect share 8 of their top 10 candidates but only 30 of 58. A height floor relative to local roughness, tried on the US tuning sites, did not remove these bumps. Without a map of structures this is an impression, not a measurement.

## Chance baseline

`--validate-against` reports `chance_hit_rate`: the share of valid terrain within the match radius of any candidate. That is the recall random reference points would score. Recall only counts as evidence when it is clearly higher.

## What would change this

1. A survey-grade answer key (for example, state site files used under a data agreement) instead of OpenStreetMap markers.
2. Effigy mounds: the ridge fit finds straight pieces of them, but not their shape, and a map of real effigy and linear mounds on slopes would show how much of the planted-mound gain carries over.
3. Un-normalized LiDAR over a mapped Maya site, such as restricted NCALM or PACUNAM data, or a map of structures on public data. `benchmarks/maya_labels.py` scores and records such labels with the same rules as the other benchmarks (a tuning and a test split, chance, precision; [USAGE.md](USAGE.md#scoring-and-training-on-mapped-structures)), and [LABELLING.md](LABELLING.md) is a protocol for making them. The app's **Answer key** tab is built for this: a reviewer marks every structure in randomly ordered 100 m cells of a G-LiHT transect, blind to the detector, and runs are scored inside the reviewed cells. The key is only as good as its reviewer, so it should come from someone who knows Maya settlement on LiDAR.
