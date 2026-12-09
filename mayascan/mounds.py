"""Mound detection by topographic prominence.

Every summit of the lightly smoothed DTM is a candidate. Each is measured by
its prominence: how far the ground must drop from its top before it connects
to higher ground. A mound on a terrace or plain has a closed contour and a
prominence close to its height. A bluff spur or ridge nose looks like a bump
in a local relief model, but it connects straight back to higher ground, so
its prominence is near zero. The footprint is the contour at half the
prominence. Candidates are ranked by prominence.

Each candidate also carries its local convexity: the mean height of the
summit above the midpoints of opposite points ``r`` meters away, over eight
orientations, at the scale ``r`` where that is largest. Convexity is zero on
any plane, so it describes the size and sharpness of the bump independently
of the hillslope it sits on.

Prominence shrinks on hillslopes, because the saddle on the uphill side rises:
a 1 m mound 10 m across keeps about 0.65 m on a 2% grade and 0.3 m on 6%, and
small mounds on steeper ground are not summits at all. Removing the local
tilt, or adding convexity peaks as candidates, recovers some of them but on
the benchmark admitted more false positives than mounds, so neither is done.

``benchmarks/us_mounds.py`` measures this against mapped mounds at 26 US sites.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import contourpy
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import Point, Polygon

DEFAULT_SCALES_M: Tuple[float, ...] = (3.0, 5.0, 8.0, 12.0, 18.0, 27.0, 40.0, 60.0)
_ORIENTATIONS = 8  # opposite-point pairs, i.e. 16 directions


@dataclass(frozen=True)
class MoundSettings:
    scales_m: Tuple[float, ...] = DEFAULT_SCALES_M
    min_prominence_m: float = 0.3      # report candidates at least this high above their saddle
    max_search_m: float = 15.0         # prominence is measured up to this height
    window_m: float = 150.0            # half-width of the area searched for the saddle
    snap_m: float = 10.0               # a summit defers to higher ground this close
    smooth_m: float = 1.0              # Gaussian smoothing before finding summits
    edge_buffer_m: float = 10.0        # ignore summits this close to the raster edge or nodata


@dataclass
class Mound:
    """One candidate. Row/column values are raster pixel coordinates."""

    peak_row: int
    peak_col: int
    prominence_m: float
    convexity_m: float
    scale_m: float
    z_top: float
    row: float = 0.0                   # footprint centroid
    col: float = 0.0
    area_m2: float = 0.0
    elongation: float = 1.0            # sqrt of the footprint's principal-axis variance ratio
    footprint_origin: Tuple[int, int] = (0, 0)
    footprint: Optional[np.ndarray] = field(default=None, repr=False)  # cells in the footprint, cropped
    outline: Optional[Polygon] = field(default=None, repr=False)  # half-height contour, x=col, y=row

    def footprint_ring(self) -> Optional[List[Tuple[float, float]]]:
        """Half-height contour as a closed ring of (row, col) pixel-center coordinates."""
        if self.outline is None:
            return None
        return [(float(y), float(x)) for x, y in self.outline.exterior.coords]

    def shape_metrics(self, res_m: float) -> dict:
        """Extent, compactness, solidity and size of the half-height contour."""
        poly = self.outline
        if poly is None or poly.area <= 0:
            return dict(extent=0.0, compactness=0.0, solidity=0.0, width_m=0.0, height_m=0.0, bbox=(0, 0, 0, 0))
        minx, miny, maxx, maxy = poly.bounds
        return dict(
            extent=float(poly.area / max(1e-9, (maxx - minx) * (maxy - miny))),
            compactness=float(min(1.0, 4.0 * math.pi * poly.area / max(1e-9, poly.length ** 2))),
            solidity=float(poly.area / max(1e-9, poly.convex_hull.area)),
            width_m=float((maxx - minx) * res_m),
            height_m=float((maxy - miny) * res_m),
            bbox=(int(math.floor(minx)), int(math.floor(miny)), int(math.ceil(maxx)), int(math.ceil(maxy))),
        )


def _contour_around(win: np.ndarray, level: float, row: int, col: int) -> Optional[Polygon]:
    """The closed contour of ``win`` at ``level`` that encloses (row, col), in window pixel coordinates."""
    lines = contourpy.contour_generator(z=win, line_type=contourpy.LineType.Separate).lines(level)
    inside = Point(col, row)
    best: Optional[Polygon] = None
    for line in lines:
        if len(line) < 4 or not np.allclose(line[0], line[-1]):
            continue
        poly = Polygon(line)
        if poly.is_valid and poly.contains(inside) and (best is None or poly.area < best.area):
            best = poly  # the innermost ring around the summit
    return best


def fill_nodata(dtm: np.ndarray) -> np.ndarray:
    """Replace NaN cells with the nearest valid value."""
    missing = ~np.isfinite(dtm)
    if not missing.any():
        return dtm
    if missing.all():
        raise ValueError("DTM has no valid cells")
    idx = ndi.distance_transform_edt(missing, return_distances=False, return_indices=True)
    return dtm[tuple(idx)]


def _shifted(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """out[y, x] = a[y + dy, x + dx], clamped at the edges."""
    h, w = a.shape
    rows = np.clip(np.arange(h) + dy, 0, h - 1)
    cols = np.clip(np.arange(w) + dx, 0, w - 1)
    return a[np.ix_(rows, cols)]


def convexity(z: np.ndarray, radius_px: float) -> np.ndarray:
    """Mean height of each cell above the midpoints of opposite cells ``radius_px`` away."""
    zs = ndi.gaussian_filter(z, max(0.7, radius_px / 6.0))
    acc = np.zeros(z.shape, np.float32)
    for k in range(_ORIENTATIONS):
        theta = math.pi * k / _ORIENTATIONS
        dy = int(round(radius_px * math.sin(theta)))
        dx = int(round(radius_px * math.cos(theta)))
        acc += zs - 0.5 * (_shifted(zs, dy, dx) + _shifted(zs, -dy, -dx))
    return acc / _ORIENTATIONS


def strongest_convexity(z: np.ndarray, res_m: float, scales_m: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Per-cell maximum convexity over scales, and the scale (m) that produced it."""
    best = np.full(z.shape, -np.inf, np.float32)
    best_scale = np.zeros(z.shape, np.float32)
    max_px = max(z.shape) / 4.0
    for s in scales_m:
        r = s / res_m
        if r < 1.5 or r > max_px:
            continue
        c = convexity(z, r)
        better = c > best
        best[better] = c[better]
        best_scale[better] = s
    return best, best_scale


def _window(shape: Tuple[int, int], row: int, col: int, half: int) -> Tuple[slice, slice]:
    h, w = shape
    return slice(max(0, row - half), min(h, row + half + 1)), slice(max(0, col - half), min(w, col + half + 1))


def rises_at_least(zs: np.ndarray, row: int, col: int, height_m: float, half_px: int) -> bool:
    """Cheap pre-check: False if higher ground joins the summit within ``height_m`` of its top."""
    rows, cols = _window(zs.shape, row, col, half_px)
    win = zs[rows, cols]
    top = zs[row, col]
    labels, _ = ndi.label(win >= top - height_m)
    island = labels == labels[row - rows.start, col - cols.start]
    return not bool(win[island].max() > top + 1e-4)


def measure(
    zs: np.ndarray,
    row: int,
    col: int,
    res_m: float,
    max_search_m: float = 15.0,
    window_m: float = 150.0,
    snap_m: float = 10.0,
    tol_m: float = 0.02,
) -> Mound:
    """Prominence and half-height footprint of the summit at (row, col).

    The summit first defers to the highest cell within ``snap_m``. Then, lowering
    a water level from the top, the summit's island "escapes" once it joins
    higher ground or reaches the edge of a ``window_m`` half-width window;
    prominence is the drop at that point, found by bisection.
    """
    rows, cols = _window(zs.shape, row, col, int(window_m / res_m))
    y0, x0 = rows.start, cols.start
    win = zs[rows, cols]

    snap = max(1, int(snap_m / res_m))
    srows, scols = _window(win.shape, row - y0, col - x0, snap)
    sub = win[srows, scols]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    sy, sx = srows.start + int(iy), scols.start + int(ix)
    z_top = float(win[sy, sx])

    def island(level: float) -> np.ndarray:
        labels, _ = ndi.label(win >= level)
        return labels == labels[sy, sx]

    def escaped(level: float) -> bool:
        isl = island(level)
        touches_edge = isl[0].any() or isl[-1].any() or isl[:, 0].any() or isl[:, -1].any()
        return bool(touches_edge or win[isl].max() > z_top + 1e-4)

    if escaped(z_top - 1e-3):
        prominence = 0.0
    elif not escaped(z_top - max_search_m):
        prominence = float(max_search_m)
    else:
        lo, hi = z_top - max_search_m, z_top
        while hi - lo > tol_m:
            mid = 0.5 * (lo + hi)
            if escaped(mid):
                lo = mid
            else:
                hi = mid
        prominence = z_top - lo

    m = Mound(
        peak_row=y0 + sy, peak_col=x0 + sx, prominence_m=float(prominence),
        convexity_m=0.0, scale_m=0.0, z_top=z_top, row=float(y0 + sy), col=float(x0 + sx),
    )
    if prominence > 0:
        level = z_top - prominence / 2.0
        isl = island(level)
        ys, xs = np.nonzero(isl)
        by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        m.footprint = isl[by0:by1, bx0:bx1].copy()
        m.footprint_origin = (int(y0 + by0), int(x0 + bx0))
        outline = _contour_around(win, level, sy, sx)
        if outline is not None:
            m.outline = Polygon([(x + x0, y + y0) for x, y in outline.exterior.coords])
            m.area_m2 = float(m.outline.area * res_m * res_m)
            m.col, m.row = m.outline.centroid.x, m.outline.centroid.y
        else:  # the summit cell sits exactly on the contour level; fall back to cells
            m.area_m2 = float(len(ys) * res_m * res_m)
            m.row, m.col = float(y0 + ys.mean()), float(x0 + xs.mean())
        if len(ys) >= 3:
            ev = np.linalg.eigvalsh(np.cov(np.stack([ys, xs]).astype(float)))
            m.elongation = float(math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))
    return m


def detect_mounds(dtm: np.ndarray, res_m: float, settings: MoundSettings = MoundSettings()) -> List[Mound]:
    """Summits with prominence ≥ ``settings.min_prominence_m``, highest first."""
    valid = np.isfinite(dtm)
    z = fill_nodata(dtm.astype(np.float32))
    zs = ndi.gaussian_filter(z, settings.smooth_m / res_m) if settings.smooth_m > 0 else z

    # Summits: local maxima away from the raster edge and from nodata.
    usable = ndi.binary_erosion(valid, iterations=2, border_value=0)
    edge = int(math.ceil(settings.edge_buffer_m / res_m))
    if edge > 0:
        usable[:edge] = usable[-edge:] = False
        usable[:, :edge] = usable[:, -edge:] = False
    summits = np.argwhere((zs == ndi.maximum_filter(zs, size=3)) & usable)

    best, best_scale = strongest_convexity(z, res_m, settings.scales_m)
    quick_half = int(40.0 / res_m)
    found: List[Mound] = []
    seen = set()
    for y, x in summits:
        y, x = int(y), int(x)
        if not rises_at_least(zs, y, x, settings.min_prominence_m, quick_half):
            continue
        m = measure(zs, y, x, res_m, settings.max_search_m, settings.window_m, settings.snap_m)
        key = (m.peak_row, m.peak_col)
        if key in seen or m.prominence_m < settings.min_prominence_m:
            continue
        seen.add(key)
        m.convexity_m = float(best[m.peak_row, m.peak_col])
        m.scale_m = float(best_scale[m.peak_row, m.peak_col])
        found.append(m)
    found.sort(key=lambda m: m.prominence_m, reverse=True)
    return found
