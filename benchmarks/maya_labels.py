#!/usr/bin/env python3
"""
Score MayaScan on structures someone has mapped, and record them for the ranking's likeness model.

Built for Maya LiDAR with a map of structures (no public one exists yet; docs/VALIDATION.md), but it
reads any labels on any 1 m DTMs:

- Terrain: one or more DTMs (--dtm, repeatable), such as a MayaScan run's dtm.tif or a published 1 m DEM.
  Each is put on MayaScan's grid as a run would; finer DTMs are averaged to 1 m.
- Labels (--labels, repeatable): a MayaScan answer key from the app's Answer key tab, or points or
  polygons of structures as GeoJSON, GeoPackage or shapefile, in any CRS (a shapefile needs its .prj, or
  give --labels-crs). Recall can be limited to structures marked certain (--certain-only) or marked with the
  detector's candidates hidden (--blind-only), as an answer key records them. A point is found when a candidate's top lies within --match-m of it (default 8 m,
  as the answer key); a polygon when a candidate lies within its equivalent radius plus --pad-m (5 m).
  A structure type is read from --type-field, or from a field named type or class.
- Labelled area: where every structure was mapped, so a candidate with no label nearby is a false
  positive. An answer key's reviewed cells, polygons given with --area, or else the whole of each DTM
  (only right if the labels are complete there).
- Split: the labelled area is cut into 200 m cells on the DTM's grid, and cells go to the tuning or the
  test split by a hash of their position, so the split is fixed for an area whoever runs it. Tune any
  setting on --split tune only; score --split test once a change is final, as for the other benchmarks.

Printed: structures found among the top 10 / 25 / 50 candidates per km² of labelled area and in the
default output, next to what as many random candidates would find; the share of top candidates that lie
on a mapped structure (precision, meaningful here because the labelled area is complete) against the
share of the ground near one; and recall by structure type.

--record OUT.json writes the tuning split's candidates with their likeness features and labels in
benchmarks/fit_likeness.py's format; `fit_likeness.py --extra maya=OUT.json` then fits on them as
a sixth benchmark and reports how they fare when left out. Test cells are never recorded.

Run:
    python benchmarks/maya_labels.py --dtm runs/transect/dtm.tif --labels structures.shp --split tune
    python benchmarks/maya_labels.py --dtm runs/transect/dtm.tif --labels runs/answer_keys/transect.geojson
    python benchmarks/maya_labels.py --dtm a.tif --dtm b.tif --labels s.gpkg --record ~/maya_tune.json
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import sqlite3
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
from rasterio import features as rio_features
from scipy import ndimage as ndi
from shapely import wkb
from shapely.geometry import MultiPoint, MultiPolygon, Point, Polygon, box, mapping, shape
from shapely.ops import transform as shp_transform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import scot_cairns  # noqa: E402
import us_mounds as um  # noqa: E402

from mayascan import answer_key, pipeline  # noqa: E402
from mayascan.mounds import detect_mounds, rank_height  # noqa: E402
from mayascan.params import Params  # noqa: E402

SPLIT_CELL_M = 200.0
POINT_MATCH_M = answer_key.DEFAULT_MATCH_M
OUTLINE_PAD_M = 5.0  # less than the barrow benchmarks' 10 m: Maya structures stand close together
BUDGETS = (10, 25, 50)
TYPE_FIELDS = ("type", "Type", "TYPE", "class", "Class", "CLASS", "category", "Category")


@dataclass
class Label:
    geom: object  # shapely geometry in the labels' CRS
    type: str
    certain: bool = True  # an answer key's "probable" structures are not
    blind: bool = True  # marked without the detector's candidates shown (answer keys record this)


@dataclass
class LabelSet:
    labels: list[Label]
    crs: CRS
    area: list[object]  # polygons of complete labelling, in the same CRS (empty: not given)


# --- reading -------------------------------------------------------------------------------------------------
def _type_of(props: dict, field: str | None) -> str:
    for k in ([field] if field else []) + list(TYPE_FIELDS):
        if k and props.get(k) not in (None, ""):
            return str(props[k]).strip().lower()
    return "structure"


def _geojson(path: Path, crs: CRS | None, field: str | None) -> LabelSet:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(doc.get("answer_key"), dict):  # the app's answer key: structures and reviewed cells
        key = answer_key.AnswerKey.load(path)
        c = key.cell_m
        return LabelSet([Label(Point(s.x, s.y), s.type, s.certainty == "certain", not s.seen_candidates)
                         for s in key.structures], key.crs,
                        [box(r.x0, r.y0, r.x0 + c, r.y0 + c) for r in key.reviewed.values()])
    named = (doc.get("crs") or {}).get("properties", {}).get("name")
    crs = crs or (CRS.from_user_input(named) if named else CRS.from_epsg(4326))
    labels = [Label(shape(f["geometry"]), _type_of(f.get("properties") or {}, field))
              for f in doc.get("features", []) if f.get("geometry")]
    return LabelSet(labels, crs, [])


def _gpkg(path: Path, crs: CRS | None, field: str | None) -> LabelSet:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        table, column, srs = con.execute(
            "SELECT table_name, column_name, srs_id FROM gpkg_geometry_columns LIMIT 1").fetchone()
        if crs is None:
            (definition,) = con.execute("SELECT definition FROM gpkg_spatial_ref_sys WHERE srs_id = ?", (srs,)).fetchone()
            crs = CRS.from_user_input(definition) if definition and definition != "undefined" else CRS.from_epsg(srs)
        cur = con.execute(f'SELECT * FROM "{table}"')
        names = [d[0] for d in cur.description]
        labels = []
        for row in cur:
            props = dict(zip(names, row))
            blob = props.pop(column)
            if not blob:
                continue
            flags = blob[3]
            envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
            labels.append(Label(wkb.loads(bytes(blob[8 + envelope:])), _type_of(props, field)))
    finally:
        con.close()
    return LabelSet(labels, crs, [])


def read_shp(data: bytes) -> list[object]:
    """Geometries of a shapefile's .shp (points, multipoints and polygons, with or without Z/M)."""
    out, pos = [], 100
    while pos + 8 <= len(data):
        length = struct.unpack(">i", data[pos + 4:pos + 8])[0] * 2
        rec = data[pos + 8:pos + 8 + length]
        pos += 8 + length
        kind = struct.unpack("<i", rec[:4])[0]
        if kind == 0:
            out.append(None)
        elif kind in (1, 11, 21):
            out.append(Point(struct.unpack("<2d", rec[4:20])))
        elif kind in (8, 18, 28):
            n = struct.unpack("<i", rec[36:40])[0]
            out.append(MultiPoint(np.frombuffer(rec[40:40 + 16 * n], "<f8").reshape(n, 2)))
        elif kind in (5, 15, 25):
            n_parts, n_points = struct.unpack("<2i", rec[36:44])
            parts = list(struct.unpack(f"<{n_parts}i", rec[44:44 + 4 * n_parts])) + [n_points]
            pts = np.frombuffer(rec[44 + 4 * n_parts:44 + 4 * n_parts + 16 * n_points], "<f8").reshape(n_points, 2)
            rings = [pts[a:b] for a, b in zip(parts[:-1], parts[1:]) if b - a >= 4]
            # outer rings run clockwise in a shapefile; holes are left out (a structure's footprint is what counts)
            outers = [r for r in rings if _signed_area(r) < 0] or rings
            polys = [Polygon(r) for r in outers]
            out.append(polys[0] if len(polys) == 1 else MultiPolygon(polys))
        else:
            raise ValueError(f"shapefile geometry type {kind} is not supported (points and polygons are)")
    return out


def _signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))


def _shp(path: Path, crs: CRS | None, field: str | None) -> LabelSet:
    geoms = read_shp(path.read_bytes())
    dbf = path.with_suffix(".dbf")
    rows = scot_cairns.read_dbf(dbf.read_bytes()) if dbf.exists() else [{}] * len(geoms)
    if crs is None:
        prj = path.with_suffix(".prj")
        if not prj.exists():
            raise SystemExit(f"{path} has no .prj: give its CRS with --labels-crs")
        crs = CRS.from_wkt(prj.read_text(encoding="utf-8", errors="replace"))
    return LabelSet([Label(g, _type_of(r, field)) for g, r in zip(geoms, rows) if g is not None], crs, [])


def read_labels(path: Path, crs: CRS | None = None, field: str | None = None) -> LabelSet:
    suffix = path.suffix.lower()
    if suffix in (".geojson", ".json"):
        return _geojson(path, crs, field)
    if suffix == ".gpkg":
        return _gpkg(path, crs, field)
    if suffix == ".shp":
        return _shp(path, crs, field)
    raise SystemExit(f"{path}: give labels as .geojson, .gpkg or .shp")


# --- one DTM ---------------------------------------------------------------------------------------------------
def _to(crs_from: CRS, crs_to: CRS):
    t = Transformer.from_crs(crs_from, crs_to, always_xy=True)
    return lambda g: shp_transform(lambda x, y, z=None: t.transform(x, y), g)


def split_of_cells(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True where a point's 200 m cell is in the tuning split (by a hash of the cell's position)."""
    cx, cy = np.floor(x / SPLIT_CELL_M).astype(np.int64), np.floor(y / SPLIT_CELL_M).astype(np.int64)
    ax, ay = int(cx.min()), int(cy.min())
    table = np.array([[int(hashlib.sha256(f"maya-labels:{a}:{b}".encode()).hexdigest(), 16) % 2 == 0
                       for a in range(ax, int(cx.max()) + 1)] for b in range(ay, int(cy.max()) + 1)], bool)
    return table[cy - ay, cx - ax]


def site_masks(terrain: pipeline.Terrain, label_sets: list[LabelSet], use_area: bool) -> tuple[np.ndarray, np.ndarray]:
    """(labelled area, tuning cells) as masks on the terrain's grid."""
    crs = CRS.from_user_input(terrain.profile["crs"])
    h, w = terrain.dtm.shape
    valid = np.isfinite(terrain.dtm)
    edge = int(math.ceil(um.EDGE_M / terrain.res_m))
    inner = ndi.binary_erosion(valid, iterations=edge, border_value=0)
    if use_area:
        polys = [_to(ls.crs, crs)(a) for ls in label_sets for a in ls.area]
        area = rio_features.rasterize([(mapping(p), 1) for p in polys], out_shape=(h, w),
                                      transform=terrain.transform, dtype="uint8").astype(bool) if polys else \
            np.zeros((h, w), bool)
    else:
        area = np.ones((h, w), bool)
    t = terrain.transform
    xs = t.c + (np.arange(w) + 0.5) * t.a
    ys = t.f + (np.arange(h) + 0.5) * t.e
    tune = split_of_cells(*np.meshgrid(xs, ys))
    return area & inner, tune


def truth_in_pixels(terrain: pipeline.Terrain, label_sets: list[LabelSet], match_m: float, pad_m: float) -> list[dict]:
    """Every label as the benchmarks' truth: centre (row, col), match radius in pixels, type."""
    crs = CRS.from_user_input(terrain.profile["crs"])
    inv = ~terrain.transform
    h, w = terrain.dtm.shape
    out = []
    for ls in label_sets:
        to = _to(ls.crs, crs)
        for lab in ls.labels:
            g = to(lab.geom)
            if g.geom_type in ("Point", "MultiPoint"):
                c, r_m = g.centroid, match_m
            else:
                c, r_m = g.centroid, math.sqrt(max(g.area, 0.0) / math.pi) + pad_m
            col, row = inv * (c.x, c.y)
            col, row = col - 0.5, row - 0.5
            if 0 <= row < h and 0 <= col < w:
                out.append({"name": f"{len(out)}", "row": row, "col": col, "r_px": r_m / terrain.res_m, "type": lab.type,
                            "certain": lab.certain, "blind": lab.blind})
    return out


def _near_any(truth: list[dict], shape_: tuple[int, int]) -> np.ndarray:
    """Cells within its match radius of any structure."""
    near = np.zeros(shape_, bool)
    for t in truth:
        r = int(math.ceil(t["r_px"]))
        r0, r1 = max(0, int(t["row"]) - r - 1), min(shape_[0], int(t["row"]) + r + 2)
        c0, c1 = max(0, int(t["col"]) - r - 1), min(shape_[1], int(t["col"]) + r + 2)
        yy, xx = np.mgrid[r0:r1, c0:c1]
        near[r0:r1, c0:c1] |= np.hypot(yy - t["row"], xx - t["col"]) <= t["r_px"]
    return near


def score_site(terrain: pipeline.Terrain, truth: list[dict], mask: np.ndarray, params: Params,
               counts=lambda t: True) -> dict:
    """One DTM's split: recall and precision at each budget and at the default output, with chance.
    Recall counts the structures ``counts`` accepts; precision credits a candidate near any structure."""
    found = detect_mounds(terrain.dtm, float(terrain.res_m),
                          pipeline.mound_settings(dataclasses.replace(params, mound_min_prominence_m=0.05)))
    inside = [m for m in found if mask[int(m.peak_row), int(m.peak_col)]]
    inside.sort(key=lambda m: -rank_height(m))
    km2 = float(mask.sum()) * terrain.res_m ** 2 / 1e6
    here = [t for t in truth if mask[int(round(t["row"])), int(round(t["col"]))] and counts(t)]
    near = _near_any(truth, mask.shape)
    out = {"km2": km2, "structures": len(here), "near_share": float(near[mask].mean()) if mask.any() else 0.0,
           "types": {}}
    lists = {f"top{b}": inside[:max(1, round(b * km2))] if km2 > 0 else [] for b in BUDGETS}
    lists["default"] = [m for m in inside if m.score_m >= params.mound_min_prominence_m]
    for name, ms in lists.items():
        pts = [(m.peak_row, m.peak_col) for m in ms]
        hits, chance = um.score(pts, here, mask)
        on = sum(bool(near[int(m.peak_row), int(m.peak_col)]) for m in ms)
        out[name] = {"hits": hits, "chance": chance, "candidates": len(ms), "on_structure": on}
        for t in here:
            got = bool(pts) and bool((np.hypot(np.array(pts)[:, 0] - t["row"],
                                               np.array(pts)[:, 1] - t["col"]) <= t["r_px"]).any())
            tt = out["types"].setdefault(t["type"], {"n": 0})
            tt[name] = tt.get(name, 0) + got
    for t in here:
        out["types"][t["type"]]["n"] += 1
    return out


def _merge(results: list[dict]) -> dict:
    tot = {"km2": 0.0, "structures": 0, "near": 0.0, "types": {}}
    for r in results:
        tot["km2"] += r["km2"]
        tot["structures"] += r["structures"]
        tot["near"] += r["near_share"] * r["km2"]
        for k in [f"top{b}" for b in BUDGETS] + ["default"]:
            d = tot.setdefault(k, {"hits": 0, "chance": 0.0, "candidates": 0, "on_structure": 0})
            for f in d:
                d[f] += r[k][f]
        for ty, v in r["types"].items():
            d = tot["types"].setdefault(ty, {})
            for f, n in v.items():
                d[f] = d.get(f, 0) + n
    return tot


def report(tot: dict, split: str) -> str:
    n = max(tot["structures"], 1)
    pct = lambda a, b: f"{a}/{b} = {100 * a / b:.0f}%" if b else "–"  # noqa: E731
    near = tot["near"] / tot["km2"] if tot["km2"] else 0.0
    lines = [f"### Mapped structures, {split}: {tot['structures']} structures, {tot['km2']:.2f} km² of labelled area\n",
             "| | Top 10 / km² | Top 25 / km² | Top 50 / km² | Default output |", "|---|---|---|---|---|"]
    keys = [f"top{b}" for b in BUDGETS] + ["default"]
    lines.append("| Structures found | " + " | ".join(
        f"{pct(tot[k]['hits'], tot['structures'])} (chance {100 * tot[k]['chance'] / n:.0f}%)" for k in keys) + " |")
    lines.append("| Candidates on a structure | " + " | ".join(
        f"{pct(tot[k]['on_structure'], tot[k]['candidates'])} (random {100 * near:.0f}%)" for k in keys) + " |")
    lines.append(f"\nDefault output: {tot['default']['candidates']} candidates "
                 f"({tot['default']['candidates'] / max(tot['km2'], 1e-9):.0f} per km²).")
    if len(tot["types"]) > 1:
        lines += ["", "| Type | Structures | Top 25 / km² | Default output |", "|---|---|---|---|"]
        for ty, v in sorted(tot["types"].items(), key=lambda kv: -kv[1]["n"]):
            lines.append(f"| {ty} | {v['n']} | {pct(v.get('top25', 0), v['n'])} | {pct(v.get('default', 0), v['n'])} |")
    return "\n".join(lines)


def record_site(dtm: Path, label_sets: list[LabelSet], use_area: bool, match_m: float, pad_m: float) -> dict | None:
    """fit_likeness.site_terms for one DTM, cut to its labelled tuning cells."""
    import fit_likeness as fl

    held: dict = {}

    def truth_fn(terrain):
        area, tune = site_masks(terrain, label_sets, use_area)
        held.update(mask=area & tune, res=float(terrain.res_m))
        return truth_in_pixels(terrain, label_sets, match_m, pad_m)

    rec = fl.site_terms(dtm, truth_fn)
    if not rec or "mask" not in held:
        return None
    mask = held["mask"]
    rec["cands"] = [c for c in rec["cands"] if mask[int(c["r"]), int(c["c"])]]
    rec["truth"] = [{k: v for k, v in t.items() if k not in ("type", "certain", "blind")} for t in rec["truth"]
                    if mask[int(round(t["row"])), int(round(t["col"]))]]
    rec["km2"] = float(mask.sum()) * held["res"] ** 2 / 1e6
    return rec if rec["truth"] and rec["cands"] else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtm", type=Path, action="append", required=True, help="A DTM to score (repeatable)")
    ap.add_argument("--labels", type=Path, action="append", required=True,
                    help="Structures: answer key, GeoJSON, GeoPackage or shapefile (repeatable)")
    ap.add_argument("--labels-crs", help="CRS of the labels, if their file does not say (e.g. EPSG:32616)")
    ap.add_argument("--type-field", help="Attribute holding each structure's type")
    ap.add_argument("--area", type=Path, action="append",
                    help="Polygons where labelling is complete (repeatable; default: an answer key's reviewed cells, "
                         "else each whole DTM)")
    ap.add_argument("--split", choices=("tune", "test", "all"), default="tune")
    ap.add_argument("--match-m", type=float, default=POINT_MATCH_M, help="Match radius for point labels (m)")
    ap.add_argument("--pad-m", type=float, default=OUTLINE_PAD_M, help="Added to a polygon's equivalent radius (m)")
    ap.add_argument("--certain-only", action="store_true", help="Recall on structures marked certain only")
    ap.add_argument("--blind-only", action="store_true",
                    help="Recall on structures marked with the detector's candidates hidden only")
    ap.add_argument("--record", type=Path, help="Write the tuning cells' candidates for fit_likeness.py --extra")
    args = ap.parse_args()
    logging.getLogger("maya_scan").setLevel(logging.ERROR)

    crs = CRS.from_user_input(args.labels_crs) if args.labels_crs else None
    label_sets = [read_labels(p, crs, args.type_field) for p in args.labels]
    for p in args.area or []:
        extra = read_labels(p, crs)
        label_sets.append(LabelSet([], extra.crs, [lab.geom for lab in extra.labels]))
    use_area = any(ls.area for ls in label_sets)
    if not use_area:
        print("No labelled area given: each whole DTM is taken as completely labelled.", file=sys.stderr)
    print(f"{sum(len(ls.labels) for ls in label_sets)} labels read.", file=sys.stderr)

    if args.record:
        import fit_likeness as fl

        sites = []
        for dtm in args.dtm:
            rec = record_site(dtm, label_sets, use_area, args.match_m, args.pad_m)
            if rec:
                sites.append({"site": dtm.stem, **rec})
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps({"version": fl.CACHE_VERSION, "sites": sites}), encoding="utf-8")
        print(f"Recorded {sum(len(s['truth']) for s in sites)} structures and "
              f"{sum(len(s['cands']) for s in sites)} candidates in the tuning cells to {args.record}.")
        return

    params = Params(terrain_views=False, html_report=False)
    results = []
    for dtm in args.dtm:
        with tempfile.TemporaryDirectory() as tmp:
            terrain = pipeline._build_terrain(dtm, Path(tmp), params)
        if abs(terrain.res_m - 1.0) > 1e-6:
            print(f"{dtm}: resolution {terrain.res_m:g} m; MayaScan's benchmarks are on 1 m grids", file=sys.stderr)
        area, tune = site_masks(terrain, label_sets, use_area)
        mask = area & (tune if args.split == "tune" else ~tune if args.split == "test" else True)
        truth = truth_in_pixels(terrain, label_sets, args.match_m, args.pad_m)
        counts = lambda t: (t["certain"] or not args.certain_only) and (t["blind"] or not args.blind_only)  # noqa: E731
        results.append(score_site(terrain, truth, mask, params, counts))
        print(f"{dtm.name}: {results[-1]['structures']} structures in {results[-1]['km2']:.2f} km²",
              file=sys.stderr, flush=True)
    which = {"tune": "tuning cells", "test": "test cells", "all": "all cells"}[args.split]
    which += ", certain only" * args.certain_only + ", marked blind only" * args.blind_only
    print(report(_merge(results), which))


if __name__ == "__main__":
    main()
