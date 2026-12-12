# Labelling structures for MayaScan

This protocol is for an archaeologist who knows Maya settlement on LiDAR. Your labels will be used to measure how well MayaScan finds structures and to train it on Maya ground. MayaScan has been measured on barrows and mounds in Europe and the US, but never on Maya structures, because no public Maya LiDAR comes with a georeferenced map of structures ([why](VALIDATION.md#why-there-is-no-maya-benchmark)).

## What is needed

- **About 1,000 structures over 5–10 km²**, from at least three separate areas, so that results do not rest on one site. Include different settlement densities and terrain: hilly karst, flat ground and bajo edges.
- **Every structure in each area you review, whatever its size.** Recall and precision can only be counted where nothing was skipped. A cell you mark reviewed with no structures in it means "no structures here", and it counts.
- **Bare-earth terrain at 1 m or finer**: a MayaScan run of a G-LiHT DEM, or a DTM of your own survey.

## How

Use the **Answer key** tab in MayaScan's app (Results → Answer key). Setup is in [USAGE.md](USAGE.md#building-an-answer-key); the key is a GeoJSON file that also opens in QGIS.

1. **Work cell by cell, in the order the tab gives.** The tab cuts the area into 100 m cells in a fixed random order. Working in that order keeps the reviewed sample even across the area, however far you get.
2. **Choose the views you trust.** The options are local relief, a 16-direction hillshade, sky-view factor and openness. Switch between them freely.
3. **Click on the top or centre of each structure, and give it a type:**
   - **mound**: house mounds and small platforms with no visible superstructure;
   - **platform**: larger basal platforms, plazas raised above the ground, and patio groups' shared platforms (mark the platform once, and each mound on it separately);
   - **building**: range structures, temple-pyramids and other substantial architecture;
   - **linear**: walls, causeways (sacbeob), terraces and field walls (mark points about every 20 m along them);
   - **other**: anything cultural that fits none of these, such as quarries, chultun mouths, or aguadas and reservoirs (mark their centre).
4. **Set certainty.** Use **certain** when you would record the structure in a survey; use **probable** when you think it is cultural but would want to check it on the ground. Results are given with and without probable structures.
5. **Mark the cell reviewed** only when every structure in it is marked. If you cannot judge a cell (data gaps, heavy interpolation artefacts), skip it instead of marking it reviewed.
6. **Keep the detector's candidates hidden.** Leave *Show detector candidates* off. Structures marked while candidates are shown are recorded as such, and recall is reported on blind structures, which only you can give. If you want to look at the candidates, finish the cell blind first.

## Things to avoid

- Natural features that look like mounds: karst knolls, tree throws, termite mounds, and bumps that are only interpolation texture (common where the ground points are sparse). If you are unsure whether something is cultural at all, leave it out.
- Marking only the clear structures. Low, eroded house mounds matter most, because they are what MayaScan has never been tested on.
- Moving on to new cells before finishing the current one. Partial cells cannot be scored.

## Time

Time your first ten cells; that gives a better estimate than any rule of thumb, because density varies so much. A cell in dense settlement takes far longer than one in empty forest.

## Handing over

Send the key file (`runs/answer_keys/<run>.geojson`) privately, with a note of who labelled it, the views used, and any area you had doubts about.

The key holds exact structure locations, so treat it as a site record:
- it is not published or committed to the repository;
- only aggregate scores are reported;
- [VALIDATION.md](VALIDATION.md) describes an area without coordinates.

Labels from an existing survey, as points or footprint polygons in a shapefile, GeoPackage or GeoJSON, can be used directly. Say which areas they map completely.

## What happens next

`benchmarks/maya_labels.py` splits the labelled area into tuning and test cells by position. It scores MayaScan on the test cells, recording recall and precision next to chance, by structure type, for all structures, for those marked certain, and for those marked blind. The tuning cells are then added to the training of MayaScan's ranking, and the test cells are scored once more. Both results are written up in VALIDATION.md, with your credit if you agree.
