"""Raster I/O and terrain derivatives: slope, TPI, hillshade, LRM."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter

from mayascan.params import Params


def load_raster(path: Path) -> Tuple[np.ndarray, rasterio.profiles.Profile]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        profile = src.profile
        nodata = src.nodata
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    return arr, profile


def res_m_from_profile(profile: Dict[str, Any]) -> float:
    t = profile["transform"]
    resx = float(abs(t.a))
    resy = float(abs(t.e))
    return float((resx + resy) / 2.0)


def write_float_geotiff(path: Path, arr: np.ndarray, base_profile: Dict[str, Any], nodata: Optional[float] = None) -> None:
    prof = dict(base_profile)
    prof.update(
        dtype="float32",
        count=1,
        nodata=nodata,
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        predictor=2,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype("float32"), 1)


def compute_slope_degrees(dtm: np.ndarray, res_m: float) -> np.ndarray:
    fill = np.nanmedian(dtm)
    dtm_f = np.where(np.isnan(dtm), fill, dtm)
    dz_dy, dz_dx = np.gradient(dtm_f, res_m, res_m)
    slope_rad = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
    return np.degrees(slope_rad).astype("float32")


def compute_tpi(dtm: np.ndarray, radius_m: float, res_m: float) -> np.ndarray:
    """Topographic Position Index = DTM − mean(DTM within radius_m neighbourhood).

    Positive TPI identifies ridge crests and hilltops; near-zero identifies flat
    terrain and midslopes; negative identifies valley bottoms.

    Uses a Gaussian-weighted neighbourhood (sigma = radius_m / 2) rather than a
    hard disk so the filter stays separable and fast on large rasters.
    """
    sigma_pix = max(1.0, (radius_m / res_m) / 2.0)
    valid = np.isfinite(dtm)
    filled = np.where(valid, dtm, 0.0).astype("float32")
    weight = valid.astype("float32")
    smoothed = gaussian_filter(filled, sigma=sigma_pix, mode="nearest")
    weight_sm = gaussian_filter(weight, sigma=sigma_pix, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_surround = np.where(weight_sm > 0.1, smoothed / weight_sm, np.nan)
    return np.where(valid, (dtm - mean_surround), np.nan).astype("float32")


def check_dtm_coverage(dtm: np.ndarray) -> Tuple[int, int, float]:
    """Return (valid_pixels, total_pixels, coverage_fraction) for the DTM."""
    total = int(dtm.size)
    valid = int(np.sum(np.isfinite(dtm)))
    frac = float(valid) / max(1, total)
    return valid, total, frac


def looks_height_normalized(dtm: np.ndarray) -> bool:
    """
    Heuristic: does this DTM hold height-above-ground instead of elevation?

    Some public archives distribute point clouds whose Z values have already had
    the ground surface subtracted.  Such tiles contain no topography, so an LRM
    built from them only measures normalization residuals.  Their ground surface
    sits within a few centimeters to decimeters of 0 m: the normalized Belize
    tiles checked had medians of -0.2 to -0.05 m and 1st-99th percentile spreads
    of 0.7-1.3 m.  Real coastal terrain usually sits higher and spans more (the
    Crystal River, Florida benchmark site: median 0.4 m, spread 2.7 m), but very
    flat ground at sea level can still match, so callers should warn rather
    than abort.
    """
    vals = dtm[np.isfinite(dtm)]
    if vals.size == 0:
        return False
    p1, p50, p99 = np.percentile(vals, [1, 50, 99])
    return bool(abs(p50) < 0.25 and (p99 - p1) < 2.0)


def hillshade(dtm: np.ndarray, res_m: float, azimuth_deg: float = 315.0, altitude_deg: float = 45.0) -> np.ndarray:
    return shade(*surface_angles(dtm, res_m), azimuth_deg, altitude_deg)


def surface_angles(dtm: np.ndarray, res_m: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What hillshading needs of the surface, computed once for any number of lights: (sin, cos of the
    angle of the surface's normal above the horizon, and aspect). Gaps take the DTM's median."""
    fill = np.nanmedian(dtm)
    z = np.where(np.isnan(dtm), fill, dtm).astype("float32")
    dy, dx = np.gradient(z, res_m, res_m)
    slope = np.pi / 2.0 - np.arctan(np.sqrt(dx * dx + dy * dy))
    return np.sin(slope), np.cos(slope), np.arctan2(-dx, dy)


def shade(sin_slope: np.ndarray, cos_slope: np.ndarray, aspect: np.ndarray, azimuth_deg: float,
          altitude_deg: float) -> np.ndarray:
    """Hillshade (0..1) from surface_angles for one light."""
    az = np.deg2rad(azimuth_deg)
    alt = np.deg2rad(altitude_deg)
    hs = np.sin(alt) * sin_slope + np.cos(alt) * cos_slope * np.cos(az - aspect)
    return np.clip(hs, 0, 1).astype("float32")


def build_multiscale_lrm(dtm: np.ndarray, params: Params) -> np.ndarray:
    # Each (small, large) sigma pair computes a Gaussian-difference bandpass that
    # isolates surface variation at a specific spatial scale.  At 1 m/px the
    # defaults (small: 1–2 px, large: 8–16 px) target features whose footprints
    # span roughly 5–200 m² — consistent with Maya platform and low-mound sizes
    # (Chase et al. 2010; Evans et al. 2013).  Small sigma preserves sharp edges;
    # large sigma provides a regional background estimate that removes broad slopes.
    #
    # The maximum across all pairs is retained at each pixel so that each location
    # is represented by whichever scale produces the strongest relief contrast.
    # This is a novel fusion strategy without peer-reviewed validation; users
    # should sanity-check results against known features before drawing conclusions.
    nodata_mask = ~np.isfinite(dtm)
    fill = np.nanmedian(dtm)
    dtm_f = np.where(nodata_mask, fill, dtm).astype("float32")

    lrms: List[np.ndarray] = []
    for s_small in params.lrm_sigmas_small:
        # mode='nearest' extends edge values outward instead of reflecting the
        # raster back inward, which prevents mirror-image artifacts in the LRM
        # near tile boundaries — a common false-positive source in low-relief terrain.
        small = gaussian_filter(dtm_f, sigma=s_small, mode="nearest")
        for s_large in params.lrm_sigmas_large:
            if s_large <= s_small:
                continue
            large = gaussian_filter(dtm_f, sigma=s_large, mode="nearest")
            lrms.append(small - large)

    if not lrms:
        raise RuntimeError("No valid sigma pairs for LRM")
    result = np.maximum.reduce(lrms).astype("float32")
    # Restore NoData mask so the LRM GeoTiff carries proper NaN coverage
    # and GIS tools handle data-gap areas correctly.
    result[nodata_mask] = np.nan
    return result

