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
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Dict, List, Optional, Sequence, Tuple

import contourpy
import numpy as np
from scipy import fft as sfft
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
STEEP_REACH_M = 8.0  # Mound.flank_slope is the steepest slope this close to the top...
STEEP_GROUND_M = (18.0, 30.0)  # ...less the slope of a plane fitted to the ground this far out
STEEP_DEMOTE_FROM = 0.4  # steep_demoted() leaves flanks up to this much steeper than the ground alone (about 22°)...
STEEP_DEMOTE_SCALE = 0.25  # ...and above it divides their height by e per this much more (chosen on tuning sites)
STEEP_DEMOTE_FLOOR = 0.3  # ...but keeps at least this share of it: tall tumuli and cairns with built, steep faces
# Mound.likeness: a logistic model of how likely a candidate is to be a registered or mapped mound, from what the
# detector measures of it. Fitted on the tuning sites of the US, Dutch, Scottish, Welsh and Norwegian benchmarks,
# each weighted equally (benchmarks/fit_likeness.py); see likeness_terms() for each term.
LIKENESS_INTERCEPT = -4.1017
LIKENESS_COEF = {
    "log_height": 0.7779,
    "log_area": -0.1706,
    "log_area_sq": 0.0157,
    "shape_fit": 1.4768,
    "retention": 2.3137,
    "flank_slope": -2.5024,
    "regularity": 0.6157,
    "ground_roughness": -0.0179,
    "through_ridge": 0.1365,
}


def ridge_demoted(height_m: float, through_ridge: float) -> float:
    """Height for ranking, lowered when a ridge runs on through the candidate (embankments, levees)."""
    return height_m * math.exp(-max(0.0, through_ridge - RIDGE_DEMOTE_FROM) / RIDGE_DEMOTE_SCALE)


def steep_demoted(height_m: float, flank_slope: float) -> float:
    """Height for ranking, lowered when the top has a face far steeper than the ground around it:
    bedrock knolls, boulders and cut edges stand steeper than any earth mound. The height is never cut
    below STEEP_DEMOTE_FLOOR of itself, so a tall tumulus or cairn with a built, steep face stays near the top."""
    factor = math.exp(-max(0.0, flank_slope - STEEP_DEMOTE_FROM) / STEEP_DEMOTE_SCALE)
    return height_m * max(STEEP_DEMOTE_FLOOR, factor)


def _finite(v: float, default: float = 0.0) -> float:
    return float(v) if v is not None and math.isfinite(v) else default


def likeness_terms(m: "Mound", res_m: float) -> Dict[str, float]:
    """The measurements Mound.likeness is computed from, transformed as the model was fitted."""
    log_area = math.log(max(_finite(m.area_m2, 1.0), 1.0))
    return {
        "log_height": math.log(max(_finite(m.score_m), 0.05)),  # relief (m)
        "log_area": log_area,  # footprint at half height (m²): mid-sized footprints are likelier mounds
        "log_area_sq": log_area * log_area,
        # how cleanly a mound template fits the top: a dome, or a straight ridge for long mounds
        "shape_fit": min(max(_finite(m.dome_fit), _finite(m.ridge_fit), 0.0), 20.0) / 10.0,
        "retention": min(max(_finite(m.retention, 1.0), -1.0), 2.0),  # relief kept when smoothed at 2.5 m
        "flank_slope": _finite(m.flank_slope),  # steepest flank less the slope of the ground around
        "regularity": _finite(m.regularity(res_m), 1.0),  # convex footprint, top on its midline
        "ground_roughness": math.log1p(max(_finite(m.ground_roughness), 0.0)),  # RMS of the ground 18–30 m out
        "through_ridge": math.log1p(max(_finite(m.through_ridge), 0.0)),
    }


def mound_likeness(m: "Mound", res_m: float) -> float:
    """How likely the candidate is to be a mound, from 0 to 1, by the logistic model LIKENESS_COEF."""
    t = LIKENESS_INTERCEPT + sum(LIKENESS_COEF[k] * v for k, v in likeness_terms(m, res_m).items())
    return 1.0 / (1.0 + math.exp(-min(max(t, -50.0), 50.0)))


def rank_height(m: "Mound", ridge_demotion: bool = True, steep_demotion: bool = True, likeness: bool = True) -> float:
    """The score a candidate is ranked by: its relief, lowered for humps on longer ridges (unless
    ``ridge_demotion`` is off) and for tops with faces much steeper than the ground around them (unless
    ``steep_demotion`` is off), times its likeness of being a mound (unless ``likeness`` is off), and
    for linear candidates, a less certain kind found by the ridge fit, times LINEAR_RANK_FACTOR."""
    h = ridge_demoted(m.score_m, m.through_ridge) if ridge_demotion else m.score_m
    if steep_demotion:
        h = steep_demoted(h, m.flank_slope)
    if likeness:
        h *= m.likeness
    return h * LINEAR_RANK_FACTOR if m.source == "linear" else h
DEFAULT_DOME_RADII_M: Tuple[float, ...] = (3.0, 4.0, 6.0, 8.0, 11.0)
_DOME_MARGIN = 2.5        # the fit window reaches this many dome radii from its center
_MIN_DOME_M = 0.15        # dome heights below this are never reported
_MAX_DOME_STEEPNESS = 0.5  # dome height / radius: steeper flanks (over about 38°) are boulders, stumps or void edges, not earth
_BLOCK_ROWS = 768         # rows per block when fitting large rasters

# Linear mounds: a straight ridge piece (cos² across, level along) fitted on a quadratic surface.
LINEAR_RADII_M: Tuple[float, ...] = (3.0, 5.0, 7.0)  # half-widths of the ridge template
LINEAR_ALONG_M = 10.0          # the fit window reaches this far each way along the crest
LINEAR_THETAS = 8              # orientations fitted, 22.5° apart
LINEAR_MAX_LENGTH_M = 70.0     # a longer crest is a road, levee, bank or natural ridge, not a mound
LINEAR_END_FRACTION = 0.4      # the crest ends where the ridge height falls below this share of its peak
LINEAR_WANDER_DEG = 12.0       # ...following it up to this far off the fitted orientation
LINEAR_SPACING_M = 15.0        # one linear candidate per crest piece this long
LINEAR_MAX_HEIGHT_M = 2.0      # taller short ridges are terrace edges, spurs and banks; built linear mounds are low
LINEAR_RANK_FACTOR = 0.3       # linear candidates rank as if this much of their height (chosen on tuning sites)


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
    min_linear_fit: float = 6.0        # ridge height / residual roughness for a linear candidate; 0 disables them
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
    source: str = "summit"             # "summit" (prominence), "dome" or "linear" (found only by those fits)
    linear_m: float = 0.0              # linear candidates: height of the fitted ridge above the local quadratic surface
    linear_fit: float = 0.0            # ...that height / residual roughness of the fit
    ridge_fit: float = 0.0             # fit of the straight-ridge template at the top (linear_fit for linear candidates)
    crest_length_m: float = 0.0        # ...length of the crest until it falls below LINEAR_END_FRACTION of its height
    retention: float = 1.0             # share of its local relief the top keeps when smoothed at RETENTION_SMOOTH_M
    through_ridge: float = 0.0         # relief of a ridge running unbroken through the mound and out both sides, / its own
    flank_slope: float = 0.0           # steepest slope within STEEP_REACH_M of the top, less the surrounding ground's slope
    ground_roughness: float = 0.0      # RMS (m) of the ground STEEP_GROUND_M away about the plane fitted to it
    likeness: float = 1.0              # mound_likeness(): how likely it is to be a mound, 0 to 1
    row: float = 0.0                   # footprint centroid
    col: float = 0.0
    area_m2: float = 0.0
    elongation: float = 1.0            # sqrt of the footprint's principal-axis variance ratio
    footprint_origin: Tuple[int, int] = (0, 0)
    footprint: Optional[np.ndarray] = field(default=None, repr=False)  # cells in the footprint, cropped
    outline: Optional[Polygon] = field(default=None, repr=False)  # half-height contour, x=col, y=row

    @property
    def score_m(self) -> float:
        """Relief: prominence, or the accepted dome or linear ridge height if larger. Thresholds apply to this."""
        return max(self.prominence_m, self.dome_m if self.dome_accepted else 0.0, self.linear_m)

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
    return _template_fit(z, *_dome_design(radius_px))


def _ridge_design(radius_px: float, theta: float, along_px: float) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """Window mask, regressors (1, u, v, u², uv, v², ridge) and (XᵀX)⁻¹ for a ridge piece along angle theta.

    u runs along the crest (theta from the column axis toward increasing rows) and v across it. The ridge
    is level along u and cos² across, so the window holds a piece of a longer crest; the quadratic takes
    up the slope or curvature of the ground it lies on.
    """
    reach = int(math.ceil(math.hypot(along_px, _DOME_MARGIN * radius_px))) + 1
    yy, xx = np.mgrid[-reach:reach + 1, -reach:reach + 1].astype(float)
    u = xx * math.cos(theta) + yy * math.sin(theta)
    v = -xx * math.sin(theta) + yy * math.cos(theta)
    mask = (np.abs(u) <= along_px) & (np.abs(v) <= _DOME_MARGIN * radius_px)
    ridge = np.where(np.abs(v) < radius_px, np.cos(np.pi * v / (2 * radius_px)) ** 2, 0.0)
    un, vn = u / along_px, v / (_DOME_MARGIN * radius_px)
    cols = [np.ones_like(un), un, vn, un * un, un * vn, vn * vn, ridge]
    X = np.stack([c[mask] for c in cols], 1)
    return mask, cols, np.linalg.inv(X.T @ X)


def _orthonormal(mask: np.ndarray, cols: List[np.ndarray]) -> Tuple[List[np.ndarray], float]:
    """Regressors made orthonormal over ``mask`` (QR, template last) and R's last diagonal entry.

    With orthonormal kernels q_i, the fit's coefficients in that basis are plain correlations
    c_i = corr(z, q_i), the residual sum of squares is corr(z², mask) - Σ c_i², and the template's
    height is c_last / R_last. That is the same least-squares fit as _template_fit, with far fewer
    whole-raster operations.
    """
    X = np.stack([c[mask] for c in cols], 1)
    q, r = np.linalg.qr(X)
    kernels = []
    for i in range(q.shape[1]):
        k = np.zeros(mask.shape)
        k[mask] = q[:, i]
        kernels.append(k)
    return kernels, float(r[-1, -1])


def _orthonormal_fit(spectra: "_Spectra", mask: np.ndarray, kernels: List[np.ndarray], r_last: float):
    """(height, t-statistic, residual sigma) of the template, as _template_fit, from the kept transforms
    and _orthonormal kernels. (QR may return a negative R_last; the height takes its sign, the t-statistic
    its size.)"""
    n, k = int(mask.sum()), len(kernels)
    rss = spectra.correlate(mask.astype(float), squared=True)
    c = None
    for q in kernels:
        c = spectra.correlate(q)
        rss -= c * c
    sigma = np.sqrt(np.maximum(rss, 1e-12) / (n - k))
    height = c / r_last
    return height.astype(np.float32), (height * abs(r_last) / sigma).astype(np.float32), sigma.astype(np.float32)


def _ridge_reach_px(radius_px: float, along_px: float) -> float:
    """How far the ridge fit window reaches from its center."""
    return math.hypot(along_px, _DOME_MARGIN * radius_px)


class _Spectra:
    """A raster's Fourier transforms, kept so that many kernels can be correlated with it cheaply."""

    def __init__(self, z: np.ndarray, max_half: int):
        z = z.astype(np.float64)
        self.n = z.shape
        self.size = [sfft.next_fast_len(n + 2 * max_half + 1, real=True) for n in z.shape]
        self.z = sfft.rfft2(z, self.size)
        self.z2 = sfft.rfft2(z * z, self.size)

    def correlate(self, kernel: np.ndarray, squared: bool = False) -> np.ndarray:
        """As _correlate(z, kernel) (or of z²) for an odd-sized kernel, from the kept transform."""
        hr, hc = kernel.shape[0] // 2, kernel.shape[1] // 2
        k = sfft.rfft2(kernel[::-1, ::-1], self.size)
        full = sfft.irfft2((self.z2 if squared else self.z) * k, self.size)
        return full[hr:hr + self.n[0], hc:hc + self.n[1]]


def _template_fit(
    z: np.ndarray, mask: np.ndarray, cols: List[np.ndarray], inv: np.ndarray, spectra: Optional[_Spectra] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares fit of the regressors ``cols`` (last one: the template) in ``mask`` around every cell.

    With ``spectra`` (of the same ``z``) the correlations reuse its transforms instead of recomputing them.
    """
    n, k = int(mask.sum()), len(cols)
    if spectra is None:
        z = z.astype(np.float64)
        xtz = [_correlate(z, np.where(mask, c, 0.0)) for c in cols]
        rss = _correlate(z * z, mask.astype(float))
    else:
        xtz = [spectra.correlate(np.where(mask, c, 0.0)) for c in cols]
        rss = spectra.correlate(mask.astype(float), squared=True)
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


def best_ridge(
    z: np.ndarray, res_m: float, inside: Optional[np.ndarray] = None,
    radii_m: Sequence[float] = LINEAR_RADII_M, thetas: int = LINEAR_THETAS, along_m: float = LINEAR_ALONG_M,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per cell, the best-fitting straight ridge piece over orientations and widths.

    Returns (height m, height / sigma, orientation index, radius m, per-orientation height). The last
    is float16, one plane per orientation (0 to π in ``thetas`` steps), NaN where no window fits; the
    others are zero there. As in best_dome, a window counts only when it lies wholly inside the data.
    """
    radii = [r for r in radii_m if r / res_m >= 1.5]
    h, w = z.shape
    room = _room(np.isfinite(z) if inside is None else inside)
    height = np.zeros(z.shape, np.float32)
    fit = np.zeros(z.shape, np.float32)
    orient = np.zeros(z.shape, np.int8)
    radius = np.zeros(z.shape, np.float32)
    per_theta = np.full((thetas,) + z.shape, np.nan, np.float16)
    if not radii:
        return height, fit, orient, radius, per_theta
    along = along_m / res_m
    pad = int(math.ceil(_ridge_reach_px(max(radii) / res_m, along))) + 2
    zp = np.pad(z.astype(np.float64), pad, mode="reflect", reflect_type="odd")
    for r0 in range(0, h, _BLOCK_ROWS):
        r1 = min(h, r0 + _BLOCK_ROWS)
        block = zp[r0:r1 + 2 * pad]
        block = block - float(block.mean())
        spectra = _Spectra(block, pad)
        block_room = room[r0:r1]

        with ThreadPoolExecutor(max_workers=max(1, min(thetas, _threads()))) as pool:
            per_k = list(pool.map(partial(_ridge_orientation, spectra, block_room, thetas=thetas, radii=radii,
                                          res_m=res_m, along=along, pad=pad), range(thetas)))
        best_t = np.full((r1 - r0, w), -np.inf, np.float32)
        for k, (tt, hh, ff, rr) in enumerate(per_k):  # in order, so ties go to the first orientation as before
            fits = np.isfinite(tt)
            per_theta[k, r0:r1][fits] = hh[fits]
            better = tt > best_t
            best_t[better] = tt[better]
            height[r0:r1][better], fit[r0:r1][better], radius[r0:r1][better] = hh[better], ff[better], rr[better]
            orient[r0:r1][better] = k
    return height, fit, orient, radius, per_theta



def _ridge_orientation(spectra: "_Spectra", room: np.ndarray, k: int, thetas: int, radii: Sequence[float],
                       res_m: float, along: float, pad: int):
    """The best width at orientation k over one block: (t, height, height / sigma, radius); t is -inf where
    no window fits. ``room`` is the block's distance to the edge of the data."""
    theta = math.pi * k / thetas
    n, w = room.shape
    best = (np.full((n, w), -np.inf, np.float32), np.zeros((n, w), np.float32),
            np.zeros((n, w), np.float32), np.zeros((n, w), np.float32))
    for rm in radii:
        mask, cols, _ = _ridge_design(rm / res_m, theta, along)
        hh, tt, ss = (a[pad:pad + n, pad:pad + w] for a in _orthonormal_fit(spectra, mask, *_orthonormal(mask, cols)))
        here = (tt > best[0]) & (room > _ridge_reach_px(rm / res_m, along))
        best[0][here], best[1][here], best[2][here], best[3][here] = tt[here], hh[here], (hh / ss)[here], rm
    return best


_THREAD_LIMIT: Optional[int] = None


def set_threads(n: Optional[int]) -> None:
    """Cap the threads the ridge fit uses (None: one per CPU). Survey workers share the CPUs this way."""
    global _THREAD_LIMIT
    _THREAD_LIMIT = n


def _threads() -> int:
    return _THREAD_LIMIT or os.cpu_count() or 1


def _crest_ends(per_theta: np.ndarray, k: int, row: int, col: int, peak_m: float, res_m: float) -> Tuple[float, float]:
    """Distance (cells) along the crest from (row, col) to where it ends, each way; inf if it runs on.

    The crest ends where the ridge fitted at its orientation falls below LINEAR_END_FRACTION of its
    peak height, followed up to LINEAR_WANDER_DEG off that orientation. A place with no fit (near
    the edge of the data) counts as the crest running on, so a ridge cut off by the data is not taken
    for one that ends.
    """
    thetas = per_theta.shape[0]
    theta = math.pi * k / thetas
    reach = LINEAR_MAX_LENGTH_M / res_m
    span = int(math.ceil(reach * (1 + math.tan(math.radians(LINEAR_WANDER_DEG))))) + 4
    rows, cols = _window(per_theta.shape[1:], row, col, span)
    plane = per_theta[k, rows, cols].astype(np.float32)
    plane = np.where(np.isnan(plane), np.inf, plane)
    r0, c0 = row - rows.start, col - cols.start
    dist = np.arange(1.0, reach + 1.0)
    ends = []
    for sign in (1.0, -1.0):
        rr = r0 + sign * dist * math.sin(theta)
        cc = c0 + sign * dist * math.cos(theta)
        best = np.full(dist.shape, -np.inf)
        for f in np.linspace(-1.0, 1.0, 9):
            off = f * (2.0 + dist * math.tan(math.radians(LINEAR_WANDER_DEG)))
            v = ndi.map_coordinates(plane, [rr - off * math.cos(theta), cc + off * math.sin(theta)],
                                    order=1, mode="constant", cval=np.inf)
            best = np.maximum(best, np.where(np.isnan(v), np.inf, v))  # next to no fit: runs on
        below = np.nonzero(best < LINEAR_END_FRACTION * peak_m)[0]
        ends.append(float(dist[below[0]]) if len(below) else math.inf)
    return ends[0], ends[1]


def _segment_distance(pts: np.ndarray, a: Tuple[float, float], b: Tuple[float, float]) -> np.ndarray:
    """Distance from (row, col) points to the segment a-b."""
    p, a_, b_ = pts.reshape(-1, 2), np.asarray(a, float), np.asarray(b, float)
    ab = b_ - a_
    t = np.clip(((p - a_) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.hypot(*(p - (a_ + t[:, None] * ab)).T)


def _accept_linear(z, res_m, settings, valid, inside, existing: List[Mound]) -> List[Mound]:
    """Linear candidates: crests of fitted ridge pieces that end within LINEAR_MAX_LENGTH_M, away from other candidates."""
    height, fit, orient, radius, per_theta = best_ridge(z, res_m, inside)
    for m in existing:  # describe every summit and dome by the ridge fitted at its top, too
        m.ridge_fit = float(fit[m.peak_row, m.peak_col])
    margin = max(int(math.ceil(settings.edge_buffer_m / res_m)), int(math.ceil(12.0 / res_m)))
    usable = ndi.binary_erosion(valid, iterations=margin, border_value=0)
    usable[:margin] = usable[-margin:] = False
    usable[:, :margin] = usable[:, -margin:] = False
    min_h = max(settings.min_prominence_m, _MIN_DOME_M)
    score = np.where((height >= min_h) & (height <= LINEAR_MAX_HEIGHT_M) & (fit >= settings.min_linear_fit) & usable,
                     height, 0.0)
    size = 2 * int(round(LINEAR_SPACING_M / res_m)) + 1
    peaks = (score > 0) & (score == ndi.maximum_filter(score, size=size))
    where = np.array([(m.peak_row, m.peak_col) for m in existing], float).reshape(-1, 2)
    merge_px = settings.dome_merge_m / res_m
    new: List[Mound] = []
    for r, c in sorted(np.argwhere(peaks).tolist(), key=lambda p: (-height[p[0], p[1]], p[0], p[1])):
        h, k = float(height[r, c]), int(orient[r, c])
        ahead, behind = _crest_ends(per_theta, k, r, c, h, res_m)
        if ahead + behind > LINEAR_MAX_LENGTH_M / res_m:
            continue  # it runs on: a road, levee, bank or natural ridge
        theta = math.pi * k / per_theta.shape[0]
        step = (math.sin(theta), math.cos(theta))
        end_a = (r + ahead * step[0], c + ahead * step[1])
        end_b = (r - behind * step[0], c - behind * step[1])
        if len(where) and _segment_distance(where, end_a, end_b).min() <= merge_px:
            continue  # a summit or dome already marks this crest
        m = _linear_mound(z, r, c, h, end_a, end_b, float(radius[r, c]) / res_m, res_m)
        m.linear_m, m.linear_fit, m.crest_length_m = h, float(fit[r, c]), (ahead + behind) * res_m
        m.ridge_fit = m.linear_fit
        new.append(m)
        where = np.vstack([where, [r, c]])
    return new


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
    yy, xx = np.mgrid[rows, cols].astype(float)
    return _outlined(z, row, col, height, rows, cols, np.hypot(yy - row, xx - col) >= radius_px, "dome", res_m)


def _linear_mound(z, row: int, col: int, height: float, end_a, end_b, radius_px: float, res_m: float) -> Mound:
    """A linear mound found only by the ridge fit, outlined at half its height above the local quadratic."""
    half = int(math.ceil(max(math.hypot(end_a[0] - row, end_a[1] - col), math.hypot(end_b[0] - row, end_b[1] - col))
                         + _DOME_MARGIN * radius_px))
    rows, cols = _window(z.shape, row, col, half)
    yy, xx = np.mgrid[rows, cols].astype(float)
    d = _segment_distance(np.stack([yy.ravel(), xx.ravel()], 1), end_a, end_b).reshape(yy.shape)
    # Outline only along the fitted crest, so neighbouring mounds and slopes do not join the footprint.
    return _outlined(z, row, col, height, rows, cols, d >= radius_px, "linear", res_m, within=d <= 1.5 * radius_px + 1)


def _outlined(z, row: int, col: int, height: float, rows: slice, cols: slice, ground: np.ndarray, source: str,
              res_m: float, within: Optional[np.ndarray] = None) -> Mound:
    """A mound at (row, col) outlined at half ``height`` above a quadratic fitted to the ``ground`` cells
    (and, if given, only ``within`` those cells)."""
    win = z[rows, cols].astype(np.float64)
    py, px = row - rows.start, col - cols.start
    yy, xx = np.mgrid[0:win.shape[0], 0:win.shape[1]].astype(float)
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], -1)
    coef, *_ = np.linalg.lstsq(A[ground], win[ground], rcond=None)
    resid = win - A @ coef
    m = Mound(peak_row=row, peak_col=col, prominence_m=0.0, z_top=float(z[row, col]),
              row=float(row), col=float(col), source=source)
    level = height / 2.0
    if within is not None:
        resid = np.where(within, resid, level - 1.0)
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
    if settings.min_linear_fit > 0:
        found += _accept_linear(z, res_m, settings, valid, ~outside, found)
    _measure_retention(z, zs, res_m, found)
    _measure_through_ridge(z, zs, res_m, found, ~outside)
    _measure_flank_slope(z, zs, res_m, found, valid)
    for m in found:
        m.likeness = mound_likeness(m, res_m)
    if settings.min_retention > 0:
        found = [m for m in found if m.retention >= settings.min_retention]
    found.sort(key=lambda m: m.score_m, reverse=True)
    return found


def _measure_flank_slope(z: np.ndarray, zs: np.ndarray, res_m: float, mounds: List[Mound], valid: np.ndarray) -> None:
    """Record how much steeper than the surrounding ground each mound's top gets.

    The steepest slope of the smoothed DTM within STEEP_REACH_M of the top, less the slope of a plane
    fitted to the valid ground STEEP_GROUND_M away. A barrow or cairn, even on a hillside, rises
    gently from its ground; a bedrock knoll, a boulder or a cut edge has a face far steeper.
    """
    if not mounds:
        return
    gy, gx = np.gradient(zs, res_m)
    slope = np.hypot(gx, gy)
    reach = int(math.ceil(STEEP_REACH_M / res_m))
    outer = int(math.ceil(STEEP_GROUND_M[1] / res_m))
    h, w = z.shape
    for m in mounds:
        r, c = m.peak_row, m.peak_col
        rows, cols = _window(z.shape, r, c, reach)
        yy, xx = np.mgrid[rows, cols]
        near = np.hypot(yy - r, xx - c) * res_m <= STEEP_REACH_M
        steepest = float(slope[rows, cols][near].max())
        rows, cols = _window(z.shape, r, c, outer)
        yy, xx = np.mgrid[rows, cols]
        d = np.hypot(yy - r, xx - c) * res_m
        ring = (d >= STEEP_GROUND_M[0]) & (d <= STEEP_GROUND_M[1]) & valid[rows, cols]
        ground = rough = 0.0
        if ring.sum() >= 10:
            A = np.stack([np.ones(ring.sum()), (xx[ring] - c) * res_m, (yy[ring] - r) * res_m], 1)
            zr = z[rows, cols][ring].astype(np.float64)
            coef, *_ = np.linalg.lstsq(A, zr, rcond=None)
            ground = float(math.hypot(coef[1], coef[2]))
            rough = float(np.sqrt(np.mean((zr - A @ coef) ** 2)))
        m.flank_slope = max(0.0, steepest - ground)
        m.ground_roughness = rough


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
    peaks = ((height == ndi.maximum_filter(height, size=7)) & (height >= min_h) & (fit >= settings.min_dome_fit) & usable
             & (height <= _MAX_DOME_STEEPNESS * radius))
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
