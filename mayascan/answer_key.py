"""Answer keys: structures a person marked, and the ground they searched completely.

An answer key belongs to an area, not to a run, so it survives reruns with other
settings. It is a GeoJSON FeatureCollection in WGS84:

- Point features with ``"kind": "structure"``: a structure the reviewer marked, with
  its ``type`` (mound, platform, building, linear, other), ``certainty`` (certain or
  probable), and ``seen_candidates``: whether the detector's candidates were shown
  when it was marked. Structures marked blind give an unbiased recall.
- Polygon features with ``"kind": "reviewed_cell"``: grid cells searched completely.
  Recall and precision are counted only inside them, so an unmarked spot in a
  reviewed cell means "no structure here", not "not looked at".

The grid is fixed by the key (its CRS and cell size), with cells on whole multiples
of the cell size, so every run of the area in that CRS sees the same cells.

Run ``python -m mayascan.answer_key RUN_DIR KEY.geojson`` to score a run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from pyproj import CRS, Transformer

TYPES = ("mound", "platform", "building", "linear", "other")
CERTAINTIES = ("certain", "probable")
DEFAULT_CELL_M = 100.0
DEFAULT_MATCH_M = 8.0
FORMAT_VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Structure:
    x: float  # in the key's grid CRS
    y: float
    type: str = "mound"
    certainty: str = "certain"
    seen_candidates: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_utc: str = field(default_factory=_now)


@dataclass
class ReviewedCell:
    x0: float  # south-west corner in the key's grid CRS
    y0: float
    seen_candidates: bool = False
    reviewed_utc: str = field(default_factory=_now)


def cell_id(x0: float, y0: float) -> str:
    return f"E{x0:.0f}_N{y0:.0f}"


@dataclass
class AnswerKey:
    crs: CRS
    cell_m: float = DEFAULT_CELL_M
    structures: List[Structure] = field(default_factory=list)
    reviewed: Dict[str, ReviewedCell] = field(default_factory=dict)
    notes: str = ""

    # --- editing -----------------------------------------------------------
    def cell_of(self, x: float, y: float) -> Tuple[float, float]:
        c = self.cell_m
        return math.floor(x / c) * c, math.floor(y / c) * c

    def add(self, x: float, y: float, type: str = "mound", certainty: str = "certain",
            seen_candidates: bool = False) -> Structure:
        if type not in TYPES:
            raise ValueError(f"type must be one of {TYPES}")
        if certainty not in CERTAINTIES:
            raise ValueError(f"certainty must be one of {CERTAINTIES}")
        s = Structure(float(x), float(y), type, certainty, bool(seen_candidates))
        self.structures.append(s)
        return s

    def remove_near(self, x: float, y: float, radius_m: float) -> Optional[Structure]:
        """Remove the structure nearest to (x, y) if it is within ``radius_m``; return it."""
        if not self.structures:
            return None
        d = [math.hypot(s.x - x, s.y - y) for s in self.structures]
        i = int(np.argmin(d))
        return self.structures.pop(i) if d[i] <= radius_m else None

    def mark_reviewed(self, x0: float, y0: float, seen_candidates: bool = False) -> None:
        self.reviewed[cell_id(x0, y0)] = ReviewedCell(float(x0), float(y0), bool(seen_candidates))

    def unmark_reviewed(self, x0: float, y0: float) -> None:
        self.reviewed.pop(cell_id(x0, y0), None)

    def is_reviewed(self, x0: float, y0: float) -> bool:
        return cell_id(x0, y0) in self.reviewed

    def structures_in(self, x0: float, y0: float, x1: float, y1: float) -> List[Structure]:
        return [s for s in self.structures if x0 <= s.x < x1 and y0 <= s.y < y1]

    def in_reviewed(self, x: float, y: float) -> bool:
        return cell_id(*self.cell_of(x, y)) in self.reviewed

    # --- files -------------------------------------------------------------
    def to_geojson(self) -> dict:
        to_ll = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        feats = []
        for s in self.structures:
            lon, lat = to_ll.transform(s.x, s.y)
            feats.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon, 8), round(lat, 8)]},
                "properties": {"kind": "structure", "id": s.id, "type": s.type, "certainty": s.certainty,
                               "seen_candidates": s.seen_candidates, "created_utc": s.created_utc,
                               "x": round(s.x, 3), "y": round(s.y, 3)},
            })
        c = self.cell_m
        for cid, cell in sorted(self.reviewed.items()):
            ring = [(cell.x0, cell.y0), (cell.x0 + c, cell.y0), (cell.x0 + c, cell.y0 + c), (cell.x0, cell.y0 + c),
                    (cell.x0, cell.y0)]
            lonlat = [list(map(lambda v: round(v, 8), to_ll.transform(x, y))) for x, y in ring]
            feats.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [lonlat]},
                "properties": {"kind": "reviewed_cell", "cell": cid, "x0": cell.x0, "y0": cell.y0,
                               "seen_candidates": cell.seen_candidates, "reviewed_utc": cell.reviewed_utc},
            })
        return {
            "type": "FeatureCollection",
            "answer_key": {"version": FORMAT_VERSION, "grid_crs": self.crs.to_wkt(), "grid_epsg": self.crs.to_epsg(),
                           "cell_m": self.cell_m, "notes": self.notes},
            "features": feats,
        }

    def save(self, path: Path) -> None:
        """Write atomically, so an interrupted save never leaves a broken key."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.to_geojson(), f, indent=1)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> "AnswerKey":
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        meta = doc.get("answer_key")
        if doc.get("type") != "FeatureCollection" or not isinstance(meta, dict):
            raise ValueError(f"{path} is not a MayaScan answer key")
        crs = CRS.from_user_input(meta.get("grid_epsg") or meta["grid_crs"])
        key = cls(crs, float(meta.get("cell_m", DEFAULT_CELL_M)), notes=str(meta.get("notes", "")))
        to_grid = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        for f in doc.get("features", []):
            p = f.get("properties") or {}
            if p.get("kind") == "structure":
                if "x" in p and "y" in p:
                    x, y = float(p["x"]), float(p["y"])
                else:  # a key edited in a GIS: trust the geometry
                    x, y = to_grid.transform(*f["geometry"]["coordinates"][:2])
                key.structures.append(Structure(x, y, p.get("type", "mound"), p.get("certainty", "certain"),
                                                bool(p.get("seen_candidates", False)), p.get("id") or uuid.uuid4().hex[:12],
                                                p.get("created_utc", "")))
            elif p.get("kind") == "reviewed_cell":
                x0, y0 = float(p["x0"]), float(p["y0"])
                key.reviewed[cell_id(x0, y0)] = ReviewedCell(x0, y0, bool(p.get("seen_candidates", False)),
                                                             p.get("reviewed_utc", ""))
        return key


# --- review order ------------------------------------------------------------
def cells_with_data(valid: np.ndarray, transform, cell_m: float, min_valid: float = 0.5,
                    seed: str = "") -> List[Tuple[float, float]]:
    """Grid cells (south-west corners) at least ``min_valid`` covered by data, in a fixed random order.

    The order comes from a hash of each cell's id, so it is the same every session, and
    reviewing cells in it samples the area evenly however far a reviewer gets.
    """
    res = abs(transform.a)
    x_left, y_top = transform.c, transform.f
    h, w = valid.shape
    x_right, y_bottom = x_left + w * res, y_top - h * res
    out = []
    x0 = math.floor(x_left / cell_m) * cell_m
    while x0 < x_right:
        y0 = math.floor(y_bottom / cell_m) * cell_m
        while y0 < y_top:
            c0 = int(round((x0 - x_left) / res))
            c1 = int(round((x0 + cell_m - x_left) / res))
            r0 = int(round((y_top - (y0 + cell_m)) / res))
            r1 = int(round((y_top - y0) / res))
            cells = (cell_m / res) ** 2
            sub = valid[max(0, r0):max(0, r1), max(0, c0):max(0, c1)]
            if sub.size and sub.sum() >= min_valid * cells:
                out.append((x0, y0))
            y0 += cell_m
        x0 += cell_m
    order = lambda c: hashlib.sha256(f"{seed}{cell_id(*c)}".encode()).hexdigest()  # noqa: E731
    return sorted(out, key=order)


# --- scoring -----------------------------------------------------------------
def _reviewed_mask(key: AnswerKey, valid: np.ndarray, transform) -> np.ndarray:
    res = abs(transform.a)
    h, w = valid.shape
    cols = transform.c + (np.arange(w) + 0.5) * res
    rows = transform.f - (np.arange(h) + 0.5) * res
    cx = np.floor(cols / key.cell_m) * key.cell_m
    cy = np.floor(rows / key.cell_m) * key.cell_m
    reviewed = {(c.x0, c.y0) for c in key.reviewed.values()}
    mx = np.zeros((h, w), dtype=bool)
    for x0, y0 in reviewed:
        mx[np.ix_(np.isclose(cy, y0), np.isclose(cx, x0))] = True
    return mx & valid


def _near_fraction(points: np.ndarray, area: np.ndarray, transform, radius_m: float) -> float:
    """Share of the ``area`` cells within ``radius_m`` of any point: the hit rate of a random point."""
    if not area.any():
        return 0.0
    if len(points) == 0:
        return 0.0
    from scipy import ndimage as ndi

    res = abs(transform.a)
    seeds = np.ones(area.shape, dtype=bool)
    cols = np.floor((points[:, 0] - transform.c) / res).astype(int)
    rows = np.floor((transform.f - points[:, 1]) / res).astype(int)
    ok = (rows >= 0) & (rows < area.shape[0]) & (cols >= 0) & (cols < area.shape[1])
    seeds[rows[ok], cols[ok]] = False
    if seeds.all():
        return 0.0
    dist = ndi.distance_transform_edt(seeds) * res
    return float((dist[area] <= radius_m).mean())


@dataclass
class Score:
    reviewed_cells: int
    reviewed_km2: float
    structures: int
    found: int
    candidates: int
    true_candidates: int
    recall_chance: float
    precision_chance: float
    blind_structures: int
    blind_found: int
    by_type: Dict[str, Tuple[int, int]]

    @property
    def recall(self) -> float:
        return self.found / self.structures if self.structures else float("nan")

    @property
    def precision(self) -> float:
        return self.true_candidates / self.candidates if self.candidates else float("nan")

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()}
        d.update(recall=self.recall, precision=self.precision)
        return d

    def as_markdown(self, match_m: float) -> str:
        pct = lambda v: "–" if v != v else f"{100 * v:.0f}%"  # noqa: E731
        lines = [
            f"Reviewed: {self.reviewed_cells} cell{'s' if self.reviewed_cells != 1 else ''}, "
            f"{self.reviewed_km2:.2f} km² of data. Match radius {match_m:g} m.",
            "",
            "| | Found | Rate | Random candidates would get |",
            "|---|---|---|---|",
            f"| Recall: structures with a candidate nearby | {self.found}/{self.structures} | {pct(self.recall)} | "
            f"{pct(self.recall_chance)} |",
            f"| Recall, structures marked blind | {self.blind_found}/{self.blind_structures} | "
            f"{pct(self.blind_found / self.blind_structures if self.blind_structures else float('nan'))} | "
            f"{pct(self.recall_chance)} |",
            f"| Precision: candidates near a structure | {self.true_candidates}/{self.candidates} | "
            f"{pct(self.precision)} | {pct(self.precision_chance)} |",
        ]
        if self.by_type:
            lines += ["", "| Type | Found |", "|---|---|"]
            lines += [f"| {t} | {f}/{n} |" for t, (n, f) in sorted(self.by_type.items())]
        return "\n".join(lines)


def score(key: AnswerKey, candidates_xy: Sequence[Tuple[float, float]], valid: np.ndarray, transform,
          match_m: float = DEFAULT_MATCH_M, certain_only: bool = False) -> Score:
    """Score candidates (in the key's CRS) against the key, inside its reviewed cells only.

    ``valid`` and ``transform`` describe the run's DTM in the key's CRS; they give the
    reviewed area and the chance rates.
    """
    area = _reviewed_mask(key, valid, transform)
    res = abs(transform.a)
    cands = np.array([c for c in candidates_xy if key.in_reviewed(*c)], dtype=float).reshape(-1, 2)
    structs = [s for s in key.structures if key.in_reviewed(s.x, s.y)
               and (not certain_only or s.certainty == "certain")]
    sxy = np.array([(s.x, s.y) for s in structs], dtype=float).reshape(-1, 2)
    if len(sxy) and len(cands):
        d = np.hypot(sxy[:, None, 0] - cands[None, :, 0], sxy[:, None, 1] - cands[None, :, 1])
        s_found = d.min(axis=1) <= match_m
        c_true = d.min(axis=0) <= match_m
    else:
        s_found = np.zeros(len(sxy), dtype=bool)
        c_true = np.zeros(len(cands), dtype=bool)
    by_type: Dict[str, Tuple[int, int]] = {}
    for s, f in zip(structs, s_found):
        n, k = by_type.get(s.type, (0, 0))
        by_type[s.type] = (n + 1, k + int(f))
    blind = np.array([not s.seen_candidates for s in structs], dtype=bool)
    return Score(
        reviewed_cells=len(key.reviewed),
        reviewed_km2=float(area.sum()) * res * res / 1e6,
        structures=len(structs),
        found=int(s_found.sum()),
        candidates=len(cands),
        true_candidates=int(c_true.sum()),
        recall_chance=_near_fraction(cands, area, transform, match_m),
        precision_chance=_near_fraction(sxy, area, transform, match_m),
        blind_structures=int(blind.sum()),
        blind_found=int((s_found & blind).sum()),
        by_type=by_type,
    )


# --- runs --------------------------------------------------------------------
def run_dtm_path(run_dir: Path) -> Optional[Path]:
    for name in ("dtm.tif", "dtm.vrt"):
        if (Path(run_dir) / name).exists():
            return Path(run_dir) / name
    return None


def run_candidates_xy(run_dir: Path, crs: CRS) -> List[Tuple[float, float]]:
    """A run's candidate positions (from candidates.csv lon/lat) in ``crs``."""
    import csv

    to_grid = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    out = []
    with (Path(run_dir) / "candidates.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("feature_type", "mound") not in ("", "mound"):
                continue
            out.append(to_grid.transform(float(row["lon"]), float(row["lat"])))
    return out


def score_run(run_dir: Path, key: AnswerKey, match_m: float = DEFAULT_MATCH_M,
              certain_only: bool = False) -> Score:
    """Score a run folder's candidates against a key. The run's DTM must be in the key's CRS."""
    import rasterio

    dtm = run_dtm_path(run_dir)
    if dtm is None:
        raise FileNotFoundError(f"No dtm.tif or dtm.vrt in {run_dir}")
    with rasterio.open(dtm) as src:
        if src.crs is None or not CRS.from_user_input(src.crs.to_wkt()).equals(key.crs, ignore_axis_order=True):
            raise ValueError(f"The run's DTM is in {src.crs}, the key's grid in {key.crs.name}; they must match.")
        valid = src.read_masks(1) > 0
        transform = src.transform
    return score(key, run_candidates_xy(run_dir, key.crs), valid, transform, match_m, certain_only)


# --- review imagery ------------------------------------------------------------
COMPUTED_VIEWS = {"local_relief": "Local relief (DTM − 8 m smoothing)", "hillshade_multi": "Hillshade, 16 directions"}
STORED_VIEWS = {"sky_view_factor": "Sky-view factor", "openness_negative": "Negative openness",
                "openness_positive": "Positive openness", "slope": "Slope"}


def available_views(run_dir: Path) -> Dict[str, str]:
    """Views that can be shown for a run: computed from its DTM, plus the stored ones it has."""
    out = dict(COMPUTED_VIEWS)
    for name, label in STORED_VIEWS.items():
        if any((Path(run_dir) / "views" / f"{name}{ext}").exists() for ext in (".tif", ".vrt")):
            out[name] = label
    return out


def _read_window(path: Path, x0: float, y0: float, x1: float, y1: float) -> Tuple[np.ndarray, float]:
    """Read [x0, x1) × [y0, y1) (map coordinates) as float32 with NaN outside the data."""
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.open(path) as src:
        res = abs(src.transform.a)
        win = from_bounds(x0, y0, x1, y1, src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win, boundless=True, fill_value=np.nan if src.nodata is None else src.nodata,
                       out_dtype="float32")
        if src.nodata is not None:
            arr[arr == np.float32(src.nodata)] = np.nan
    return arr, res


def review_image(run_dir: Path, x0: float, y0: float, cell_m: float, view: str,
                 margin_m: float = 25.0) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """The image of one review cell with a margin: (array, (left, right, bottom, top) in map units)."""
    from scipy import ndimage as ndi

    from mayascan.mounds import fill_nodata
    from mayascan.views import multi_hillshade

    left, bottom, right, top = x0 - margin_m, y0 - margin_m, x0 + cell_m + margin_m, y0 + cell_m + margin_m
    if view in STORED_VIEWS:
        path = next(p for p in (Path(run_dir) / "views" / f"{view}{ext}" for ext in (".tif", ".vrt")) if p.exists())
        arr, _ = _read_window(path, left, bottom, right, top)
        return arr, (left, right, bottom, top)
    dtm = run_dtm_path(run_dir)
    if dtm is None:
        raise FileNotFoundError(f"No dtm.tif or dtm.vrt in {run_dir}")
    pad = 40.0  # room for the filters, so the cell looks the same whichever neighbour is reviewed
    z, res = _read_window(dtm, left - pad, bottom - pad, right + pad, top + pad)
    valid = np.isfinite(z)
    if not valid.any():
        return np.full((int((top - bottom) / res), int((right - left) / res)), np.nan, "float32"), (left, right, bottom, top)
    if view == "local_relief":
        f = fill_nodata(z)
        out = (ndi.gaussian_filter(f, 1.0 / res) - ndi.gaussian_filter(f, 8.0 / res)).astype("float32")
    elif view == "hillshade_multi":
        out = multi_hillshade(fill_nodata(z), res)
    else:
        raise ValueError(f"unknown view {view!r}")
    out[~valid] = np.nan
    k = int(round(pad / res))
    return out[k:out.shape[0] - k, k:out.shape[1] - k], (left, right, bottom, top)


def main(argv: Optional[Iterable[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m mayascan.answer_key",
                                 description="Score a MayaScan run against an answer key, inside its reviewed cells.")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("key", type=Path)
    ap.add_argument("--match-m", type=float, default=DEFAULT_MATCH_M,
                    help=f"A structure is found if a candidate lies this close (default {DEFAULT_MATCH_M:g} m)")
    ap.add_argument("--certain-only", action="store_true", help="Ignore structures marked probable")
    ap.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        result = score_run(args.run_dir, AnswerKey.load(args.key), args.match_m, args.certain_only)
    except (OSError, ValueError) as exc:
        ap.exit(2, f"error: {exc}\n")
    if args.json:
        print(json.dumps(result.as_dict(), indent=1))
    else:
        print(result.as_markdown(args.match_m))


if __name__ == "__main__":
    main(sys.argv[1:])
