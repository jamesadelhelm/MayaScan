"""Mound detection by topographic prominence and dome fitting.

Every summit of the lightly smoothed DTM is a candidate. Each is measured by
its prominence: how far the ground must drop from its top before it connects
to higher ground. A mound on a terrace or plain has a closed contour and a
prominence close to its height. A bluff spur or ridge nose looks like a bump
in a local relief model, but it connects straight back to higher ground, so
its prominence is near zero. The footprint is the contour at half the
prominence.

Prominence fails on hillslopes and ridge crests: the uphill saddle rises, so
a 1 m mound keeps about 0.65 m of prominence on a 2% grade and 0.3 m on 6%,
and a small mound on steeper ground is not a summit at all. For those, a
second test fits, in a disc 2.5 radii wide around every cell, a quadratic
surface plus a round dome of radius 3-11 m. The quadratic absorbs the slope,
ridge or valley the mound sits on; the dome coefficient is the mound's height
above it. A dome counts only when it fits well: its height must be at least
``min_dome_fit`` times the residual roughness of the fit, which rejects
bluff edges, gullies and rough ground, where the template fits poorly.

Candidates are ranked by score: the larger of prominence and accepted dome
height, both in meters.

``benchmarks/us_mounds.py`` measures this against mapped mounds at 27 US sites, and
``benchmarks/slope_mounds.py`` against mounds planted on slopes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import contourpy
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from shapely.geometry import Point, Polygon

REGULARITY_OFFSET = 1.06  # centring scale of Mound.regularity, chosen on the tuning sites
RETENTION_SMOOTH_M = 2.5  # a bump narrower than about 4 m at half height loses most of its relief at this scale
RETENTION_BACKGROUND_M = 8.0  # local relief is measured against the DTM smoothed at this scale
RIDGE_REACH_M = 15.0  # Mound.through_ridge follows the crest this far past the footprint
RIDGE_ANGLE_DEG = 6.0  # ...allowing it to bend this much either way
RIDGE_DEMOTE_FROM = 0.3  # ridge_demoted() leaves candidates with through_ridge up to this alone...
RIDGE_DEMOTE_SCALE = 0.5  # ...and above it divides their height by e per this much more (chosen on tuning sites)


def ridge_demoted(height_m: float, through_ridge: float) -> float:
    """Height for ranking, lowered when a ridge runs on through the candidate (embankments, levees)."""
    return height_m * math.exp(-max(0.0, through_ridge - RIDGE_DEMOTE_FROM) / RIDGE_DEMOTE_SCALE)
DEFAULT_DOME_RADII_M: Tuple[float, ...] = (3.0, 4.0, 6.0, 8.0, 11.0)
_DOME_MARGIN = 2.5        # the fit window reaches this many dome radii from its center
_MIN_DOME_M = 0.15        # dome heights below this are never reported
_BLOCK_ROWS = 768         # rows per block when fitting large rasters


@dataclass(frozen=True)
class MoundSettings:
    min_prominence_m: float = 0.3      # report candidates scoring at least this (m)
    max_search_m: float = 15.0         # prominence is measured up to this height
    window_m: float = 150.0            # half-width of the area searched for the saddle
    snap_m: float = 10.0               # a summit defers to higher ground this close
    smooth_m: float = 1.0              # Gaussian smoothing before finding summits
    edge_buffer_m: float = 10.0        # ignore summits this close to the raster edge or nodata
    dome_radii_m: Tuple[float, ...] = DEFAULT_DOME_RADII_M
    min_dome_fit: float = 6.0          # dome height / residual roughness needed to accept a dome; 0 disables domes
    dome_merge_m: float = 8.0          # a dome this close to a summit describes the same mound
    min_retention: float = 0.0         # drop candidates keeping less of their local relief at RETENTION_SMOOTH_M; 0 = keep all


@dataclass
class Mound:
    """One candidate. Row/column values are raster pixel coordinates."""

    peak_row: int
    peak_col: int
    prominence_m: float
    z_top: float
    dome_m: float = 0.0                # height of the best-fitting dome above the local quadratic surface
    dome_radius_m: float = 0.0
    dome_fit: float = 0.0              # dome height / residual roughness of the fit
    dome_accepted: bool = False        # dome_fit passed the threshold, so dome_m counts toward the score
    source: str = "summit"             # "summit" (prominence) or "dome" (found only by the dome fit)
    retention: float = 1.0             # share of its local relief the top keeps when smoothed at RETENTION_SMOOTH_M
    through_ridge: float = 0.0         # relief of a ridge running unbroken through the mound and out both sides, / its own
    row: float = 0.0                   # footprint centroid
    col: float = 0.0
    area_m2: float = 0.0
    elongation: float = 1.0            # sqrt of the footprint's principal-axis variance ratio
    footprint_origin: Tuple[int, int] = (0, 0)
    footprint: Optional[np.ndarray] = field(default=None, repr=False)  # cells in the footprint, cropped
    outline: Optional[Polygon] = field(default=None, repr=False)  # half-height contour, x=col, y=row

    @property
    def score_m(self) -> float:
        """Relief: prominence, or the accepted dome height if larger. Detection thresholds apply to this."""
        return max(self.prominence_m, self.dome_m if self.dome_accepted else 0.0)

    def regularity(self, res_m: float) -> float:
        """How regular the half-height footprint is, from 0 to 1: solidity² × centring.

        Built mounds have smooth, convex footprints with the top on their midline; natural
        knolls, spurs and noise bumps are often lobed, notched or lopsided. Solidity is the
        footprint's area over its convex hull's. Centring is exp(-d / 1.06), where d is the
        top's distance from the footprint's centroid across its long axis, in standard
        deviations of the footprint along that direction. Distance along the long axis is
        ignored, because the top of a linear mound can be anywhere along its crest; the
        constant gives a round footprint the same falloff as 0.3 × the square root of its area.
        """
        shape = self.shape_metrics(res_m)
        if self.outline is None or shape["solidity"] <= 0:
            return 1.0  # no outline to judge
        return float(shape["solidity"] ** 2 * math.exp(-self._cross_offset() / REGULARITY_OFFSET))

    def _cross_offset(self) -> float:
        """The top's distance from the footprint centroid across the footprint's long axis, in standard deviations."""
        if self.footprint is None:
            return 0.0
        rows, cols = np.nonzero(self.footprint)
        if len(rows) < 3:
            return 0.0
        rows = rows + self.footprint_origin[0]
        cols = cols + self.footprint_origin[1]
        cov = np.cov(np.vstack([rows, cols])) + np.eye(2) / 12.0  # a cell's own spread keeps it invertible
        var, axes = np.linalg.eigh(cov)  # ascending: axes[:, 0] is the short axis
        d = np.array([self.peak_row - rows.mean(), self.peak_col - cols.mean()])
        return abs(float(axes[:, 0] @ d)) / math.sqrt(var[0])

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


def _correlate(z: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return fftconvolve(z, kernel[::-1, ::-1], mode="same")


def _dome_design(radius_px: float) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """Window mask, regressor images (1, x, y, x², xy, y², dome) and (XᵀX)⁻¹ for one dome radius."""
    rho = int(math.ceil(_DOME_MARGIN * radius_px))
    yy, xx = np.mgrid[-rho:rho + 1, -rho:rho + 1].astype(float)
    d = np.hypot(yy, xx)
    mask = d <= _DOME_MARGIN * radius_px
    dome = np.where(d < radius_px, np.cos(np.pi * d / (2 * radius_px)) ** 2, 0.0)
    x, y = xx / rho, yy / rho
    cols = [np.ones_like(x), x, y, x * x, x * y, y * y, dome]
    X = np.stack([c[mask] for c in cols], 1)
    return mask, cols, np.linalg.inv(X.T @ X)


def dome_fit(z: np.ndarray, radius_px: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares fit of quadratic + dome around every cell: (height, t-statistic, residual sigma).

    ``z`` should have no NaN. Every coefficient is a correlation with a fixed
    kernel, so the whole raster is fitted with seven FFT correlations.
    """
    mask, cols, inv = _dome_design(radius_px)
    n, k = int(mask.sum()), len(cols)
    z = z.astype(np.float64)
    xtz = [_correlate(z, np.where(mask, c, 0.0)) for c in cols]
    rss = _correlate(z * z, mask.astype(float))
    height = None
    for i in range(k):
        beta = sum(inv[i, j] * xtz[j] for j in range(k))
        rss -= beta * xtz[i]
        if i == k - 1:
            height = beta
    sigma = np.sqrt(np.maximum(rss, 1e-12) / (n - k))
    t = height / (sigma * math.sqrt(inv[-1, -1]))
    return height.astype(np.float32), t.astype(np.float32), sigma.astype(np.float32)


def outside_data(valid: np.ndarray) -> np.ndarray:
    """Nodata cells connected to the raster border: beyond the edge of the survey, not gaps within it.

    Treating these like the raster edge makes a place measure the same in one large
    raster as near the edge of a survey tile, where the data ends inside the raster.
    """
    labels, n = ndi.label(~valid)
    if n == 0:
        return np.zeros(valid.shape, bool)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return np.isin(labels, border[border > 0])


def _room(inside: np.ndarray) -> np.ndarray:
    """Distance in cells from each cell to the nearest cell not ``inside``, or to just beyond the raster."""
    return ndi.distance_transform_edt(np.pad(inside, 1, constant_values=False))[1:-1, 1:-1]


def best_dome(
    z: np.ndarray, res_m: float, radii_m: Sequence[float], inside: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per cell, the dome radius with the strongest fit: (height m, height / sigma, radius m).

    Radii under 1.5 cells are skipped. A radius counts at a cell only when its
    whole fitting window lies inside the data (``inside``: the raster, less any
    nodata reaching its border; small interior gaps are filled and allowed), so
    no fit rests on terrain invented past the edge of the data, and a place gets
    the same fit in one large raster as near the edge of a survey tile. Cells
    where no window fits get zeros. (The raster is still extended past its
    edges by point reflection, but only so the FFT has something to correlate.)
    Large rasters are fitted in overlapping row blocks to bound memory.
    """
    radii = [r for r in radii_m if r / res_m >= 1.5]
    h, w = z.shape
    room = _room(np.isfinite(z) if inside is None else inside)
    height = np.zeros(z.shape, np.float32)
    fit = np.zeros(z.shape, np.float32)
    radius = np.zeros(z.shape, np.float32)
    if not radii:
        return height, fit, radius
    pad = int(math.ceil(_DOME_MARGIN * max(radii) / res_m)) + 1
    zp = np.pad(z.astype(np.float64), pad, mode="reflect", reflect_type="odd")  # continues planes exactly
    for r0 in range(0, h, _BLOCK_ROWS):
        r1 = min(h, r0 + _BLOCK_ROWS)
        block = zp[r0:r1 + 2 * pad]  # rows r0 - pad .. r1 + pad of the raster
        block = block - float(block.mean())
        best_t = np.full((r1 - r0, w), -np.inf, np.float32)
        for rm in radii:
            hh, tt, ss = (arr[pad:pad + r1 - r0, pad:pad + w] for arr in dome_fit(block, rm / res_m))
            fits = room[r0:r1] > _DOME_MARGIN * rm / res_m  # the window (cells within 2.5 R) is all data
            better = (tt > best_t) & fits
            best_t[better] = tt[better]
            height[r0:r1][better] = hh[better]
            fit[r0:r1][better] = (hh / ss)[better]
            radius[r0:r1][better] = rm
    return height, fit, radius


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
    outside: Optional[np.ndarray] = None,
) -> Mound:
    """Prominence and half-height footprint of the summit at (row, col).

    The summit first defers to the highest cell within ``snap_m``. Then, lowering
    a water level from the top, the summit's island "escapes" once it joins
    higher ground or reaches the edge of a ``window_m`` half-width window, the
    raster edge, or nodata beyond the edge of the data (``outside``); prominence
    is the drop at that point, found by bisection.
    """
    rows, cols = _window(zs.shape, row, col, int(window_m / res_m))
    y0, x0 = rows.start, cols.start
    win = zs[rows, cols]
    beyond = None if outside is None or not outside[rows, cols].any() else outside[rows, cols]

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
        if not touches_edge and beyond is not None:
            touches_edge = bool((isl & beyond).any())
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
        z_top=z_top, row=float(y0 + sy), col=float(x0 + sx),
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


def _dome_mound(z: np.ndarray, row: int, col: int, height: float, radius_px: float, res_m: float) -> Mound:
    """A mound found only by the dome fit, outlined at half its height above the local quadratic."""
    rows, cols = _window(z.shape, row, col, int(math.ceil(_DOME_MARGIN * radius_px)))
    win = z[rows, cols].astype(np.float64)
    py, px = row - rows.start, col - cols.start
    yy, xx = np.mgrid[0:win.shape[0], 0:win.shape[1]].astype(float)
    d = np.hypot(yy - py, xx - px)
    ring = d >= radius_px
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], -1)
    coef, *_ = np.linalg.lstsq(A[ring], win[ring], rcond=None)
    resid = win - A @ coef
    m = Mound(peak_row=row, peak_col=col, prominence_m=0.0, z_top=float(z[row, col]),
              row=float(row), col=float(col), source="dome")
    level = height / 2.0
    labels, _ = ndi.label(resid >= level)
    lab = labels[py, px]
    if lab == 0:
        return m
    isl = labels == lab
    ys, xs = np.nonzero(isl)
    by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m.footprint = isl[by0:by1, bx0:bx1].copy()
    m.footprint_origin = (int(rows.start + by0), int(cols.start + bx0))
    outline = _contour_around(resid, level, py, px)
    if outline is not None:
        m.outline = Polygon([(x + cols.start, y + rows.start) for x, y in outline.exterior.coords])
        m.area_m2 = float(m.outline.area * res_m * res_m)
        m.col, m.row = m.outline.centroid.x, m.outline.centroid.y
    else:
        m.area_m2 = float(len(ys) * res_m * res_m)
        m.row, m.col = float(rows.start + ys.mean()), float(cols.start + xs.mean())
    if len(ys) >= 3:
        ev = np.linalg.eigvalsh(np.cov(np.stack([ys, xs]).astype(float)))
        m.elongation = float(math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))
    return m


def detect_mounds(dtm: np.ndarray, res_m: float, settings: MoundSettings = MoundSettings()) -> List[Mound]:
    """Mounds scoring at least ``settings.min_prominence_m``, highest score first."""
    valid = np.isfinite(dtm)
    outside = outside_data(valid)
    z = fill_nodata(dtm.astype(np.float32))
    # Edges are extended by their nearest values, as the nodata fill extends the edge of the data.
    zs = ndi.gaussian_filter(z, settings.smooth_m / res_m, mode="nearest") if settings.smooth_m > 0 else z

    # Summits: local maxima away from the edge of the data and from gaps within it.
    usable = ndi.binary_erosion(valid, iterations=2, border_value=0)
    usable &= _room(~outside) > int(math.ceil(settings.edge_buffer_m / res_m))
    summits = np.argwhere((zs == ndi.maximum_filter(zs, size=3)) & usable)

    quick_half = int(40.0 / res_m)
    found: List[Mound] = []
    seen = set()
    for y, x in summits:
        y, x = int(y), int(x)
        if not rises_at_least(zs, y, x, settings.min_prominence_m, quick_half):
            continue
        m = measure(zs, y, x, res_m, settings.max_search_m, settings.window_m, settings.snap_m, outside=outside)
        key = (m.peak_row, m.peak_col)
        if key in seen or m.prominence_m < settings.min_prominence_m:
            continue
        seen.add(key)
        found.append(m)

    height, fit, radius = best_dome(z, res_m, settings.dome_radii_m, ~outside)
    # Describe every summit by the dome fitted at its top.
    for m in found:
        m.dome_m = float(height[m.peak_row, m.peak_col])
        m.dome_fit = float(fit[m.peak_row, m.peak_col])
        m.dome_radius_m = float(radius[m.peak_row, m.peak_col])

    if settings.min_dome_fit > 0 and height.any():
        found += _accept_domes(z, res_m, settings, valid, height, fit, radius, found)
    _measure_retention(z, zs, res_m, found)
    _measure_through_ridge(z, zs, res_m, found, ~outside)
    if settings.min_retention > 0:
        found = [m for m in found if m.retention >= settings.min_retention]
    found.sort(key=lambda m: m.score_m, reverse=True)
    return found


def _measure_retention(z: np.ndarray, zs: np.ndarray, res_m: float, mounds: List[Mound]) -> None:
    """Record how much of its local relief each mound's top keeps when the DTM is smoothed more.

    Local relief is the DTM (as smoothed for summits) minus the DTM smoothed at 8 m.
    Smoothed at 2.5 m, a mound 8 m or more across keeps most of it; a bump a few
    metres across, in rough ground or from a tree throw, loses most of it. A curved
    slope adds about the same to both, so it barely moves the ratio.
    """
    if not mounds:
        return
    back = ndi.gaussian_filter(z, RETENTION_BACKGROUND_M / res_m, mode="nearest")
    mid = ndi.gaussian_filter(z, RETENTION_SMOOTH_M / res_m, mode="nearest")
    for m in mounds:
        r, c = m.peak_row, m.peak_col
        relief = float(zs[r, c] - back[r, c])
        m.retention = float((mid[r, c] - back[r, c]) / relief) if relief > 1e-3 else 0.0


def _measure_through_ridge(
    z: np.ndarray, zs: np.ndarray, res_m: float, mounds: List[Mound], inside: Optional[np.ndarray] = None
) -> None:
    """Record whether a raised crest runs through each mound and on past both ends of its footprint.

    Roads, railways, levees and field banks are long ridges: a summit on one has a footprint
    that is only a short piece of the ridge, which carries on beyond it on two opposite sides.
    A mound, linear mounds included, ends: past its footprint the ground drops to the surrounding
    level, and between mounds in a row it dips. For each direction this takes the lowest local
    relief on the way from inside the footprint to RIDGE_REACH_M beyond it (the crest may bend
    by RIDGE_ANGLE_DEG), pairs opposite directions, and keeps the best pair, as a share of the
    mound's own local relief. Near 0: the mound ends. Near 1 or more: it is part of a longer ridge.

    A direction whose path leaves the data (``inside``: the raster minus nodata joined to its
    border) shows nothing about a ridge and counts as ending. So the value does not depend on where
    a raster or survey tile stops, and a mound at the edge of the data is never ranked lower for it.
    """
    if not mounds:
        return
    data = np.ones(z.shape, np.float32) if inside is None else inside.astype(np.float32)
    back = ndi.gaussian_filter(z, RETENTION_BACKGROUND_M / res_m, mode="nearest")
    relief = zs - back
    step = 2.0
    theta = np.deg2rad(np.arange(0.0, 360.0, step))
    width = 2 * int(round(RIDGE_ANGLE_DEG / step)) + 1
    for m in mounds:
        r, c = m.peak_row, m.peak_col
        own = float(relief[r, c])
        if own <= 1e-3:
            m.through_ridge = 0.0
            continue
        half_px = _half_length_px(m, res_m)
        radii = np.arange(max(2.0, 0.7 * half_px), half_px + RIDGE_REACH_M / res_m + 1e-6, 1.0)
        rad, ang = np.meshgrid(radii, theta, indexing="ij")
        at = [r + rad * np.sin(ang), c + rad * np.cos(ang)]
        ring = ndi.map_coordinates(relief, at, order=1, mode="nearest")
        known = ndi.map_coordinates(data, at, order=1, mode="constant", cval=0.0) > 1.0 - 1e-6
        ring = np.where(known.all(axis=0), ring, -np.inf)  # a path that leaves the data ends
        ring = ndi.maximum_filter1d(ring, width, axis=1, mode="wrap")
        crest = ring.min(axis=0)  # lowest point on the way out, per direction
        both = np.minimum(crest, np.roll(crest, len(theta) // 2))
        m.through_ridge = float(max(0.0, both.max()) / own)


def _half_length_px(m: Mound, res_m: float) -> float:
    """Half the long side of the footprint's bounding box, in pixels (the dome radius without a footprint)."""
    if m.outline is not None and m.outline.area > 0:
        minx, miny, maxx, maxy = m.outline.bounds
        return max(maxx - minx, maxy - miny) / 2.0
    return max(m.dome_radius_m, 3.0) / res_m


def _accept_domes(z, res_m, settings, valid, height, fit, radius, summits: List[Mound]) -> List[Mound]:
    """Merge well-fitting dome peaks into nearby summits; return the rest as new mounds."""
    margin = max(int(math.ceil(settings.edge_buffer_m / res_m)), int(math.ceil(12.0 / res_m)))
    usable = ndi.binary_erosion(valid, iterations=margin, border_value=0)
    usable[:margin] = usable[-margin:] = False
    usable[:, :margin] = usable[:, -margin:] = False
    min_h = max(settings.min_prominence_m, _MIN_DOME_M)
    peaks = (height == ndi.maximum_filter(height, size=7)) & (height >= min_h) & (fit >= settings.min_dome_fit) & usable
    merge_px = settings.dome_merge_m / res_m
    where = np.array([(m.peak_row, m.peak_col) for m in summits], float).reshape(-1, 2)
    new: List[Mound] = []
    for r, c in sorted(np.argwhere(peaks).tolist(), key=lambda p: -height[p[0], p[1]]):
        h = float(height[r, c])
        if len(where):
            d = np.hypot(where[:, 0] - r, where[:, 1] - c)
            i = int(d.argmin())
            if d[i] <= merge_px:
                if i < len(summits):
                    m = summits[i]
                    if not m.dome_accepted or h > m.dome_m:
                        m.dome_m, m.dome_fit, m.dome_radius_m = h, float(fit[r, c]), float(radius[r, c])
                        m.dome_accepted = True
                continue
        m = _dome_mound(z, r, c, h, float(radius[r, c]) / res_m, res_m)
        m.dome_m, m.dome_fit, m.dome_radius_m, m.dome_accepted = h, float(fit[r, c]), float(radius[r, c]), True
        new.append(m)
        where = np.vstack([where, [r, c]])
    return new
