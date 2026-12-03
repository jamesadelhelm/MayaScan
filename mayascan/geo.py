"""Coordinate systems and distances."""
from __future__ import annotations

import math
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pyproj import CRS, Transformer

from mayascan.log import LOG


def _utm_epsg_from_lonlat(lon: float, lat: float) -> int:
    zone = int(math.floor((lon + 180.0) / 6.0) + 1)
    zone = max(1, min(60, zone))
    return (32600 + zone) if lat >= 0 else (32700 + zone)


def check_utm_zone_boundary(dtm: np.ndarray, dtm_prof: Dict[str, Any], src_crs: CRS) -> None:
    """Warn when the DTM footprint crosses a UTM zone boundary or the equator.

    Both conditions mean that a single UTM zone cannot represent all corners of
    the tile without metric distortion.  The DBSCAN clustering step and the
    centroid coordinates in CSV/KML outputs will be slightly off near the seam.
    """
    H, W = dtm.shape
    t = dtm_prof["transform"]
    corners_src = [
        (t.c,               t.f),
        (t.c + W * t.a,     t.f),
        (t.c,               t.f + H * t.e),
        (t.c + W * t.a,     t.f + H * t.e),
    ]
    to_ll = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
    lons = []
    lats = []
    for cx, cy in corners_src:
        lon, lat = to_ll.transform(cx, cy)
        lons.append(lon)
        lats.append(lat)

    zone_nums = {int(math.floor((lon + 180.0) / 6.0)) for lon in lons}
    if len(zone_nums) > 1:
        msg = (
            f"DTM footprint spans a UTM zone boundary "
            f"(lon {min(lons):.3f}° to {max(lons):.3f}°, zones {sorted(zone_nums)}). "
            "DBSCAN clustering distances and metric coordinate exports may be "
            "inaccurate near the boundary. Consider splitting the tile or using "
            "a custom equal-area CRS."
        )
        LOG.warning(msg)
        print(f"WARNING: {msg}", file=sys.stderr)

    if min(lats) < 0.0 < max(lats):
        msg = (
            "DTM footprint crosses the equator "
            f"(lat {min(lats):.3f}° to {max(lats):.3f}°). "
            "UTM hemisphere codes differ across the equator; verify that output "
            "coordinates near lat=0 are correct."
        )
        LOG.warning(msg)
        print(f"WARNING: {msg}", file=sys.stderr)


def _projected_unit_factor_to_meters(src_crs: CRS) -> Optional[float]:
    factors: List[float] = []
    for axis in src_crs.axis_info:
        fac = getattr(axis, "unit_conversion_factor", None)
        if fac is None:
            continue
        try:
            val = float(fac)
        except (TypeError, ValueError):
            continue
        if val > 0:
            factors.append(val)

    if not factors:
        return None

    first = factors[0]
    for val in factors[1:]:
        if not math.isclose(first, val, rel_tol=1e-9, abs_tol=1e-12):
            LOG.warning(
                "Projected CRS has mixed axis conversion factors; using first factor %.12g.",
                first,
            )
            break
    return first


def project_points_to_meters(
    src_crs: CRS,
    xs: np.ndarray,
    ys: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, CRS]:
    """
    Ensure we have meter-based coords for clustering/distances.
    If src_crs is projected (meters-ish), pass through.
    If geographic (degrees), convert to EPSG:4326 then to UTM based on centroid.
    """
    xs64 = xs.astype("float64")
    ys64 = ys.astype("float64")

    if src_crs.is_projected:
        factor = _projected_unit_factor_to_meters(src_crs)
        if factor is not None:
            if math.isclose(factor, 1.0, rel_tol=1e-9, abs_tol=1e-12):
                return xs64, ys64, src_crs
            LOG.info("Projected CRS units converted to meters (factor=%.12g).", factor)
            return xs64 * factor, ys64 * factor, src_crs
        LOG.warning("Projected CRS unit conversion factor unavailable; reprojecting to UTM for meter distances.")

    lon = xs64
    lat = ys64
    if src_crs.to_epsg() != 4326:
        to_ll = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        lon, lat = to_ll.transform(lon, lat)

    clon = float(np.mean(lon))
    clat = float(np.mean(lat))
    utm_epsg = _utm_epsg_from_lonlat(clon, clat)
    utm_crs = CRS.from_epsg(utm_epsg)
    to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    x_m, y_m = to_utm.transform(lon, lat)
    return np.array(x_m, dtype="float64"), np.array(y_m, dtype="float64"), utm_crs


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 points."""
    R = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2.0 * R * math.asin(min(1.0, math.sqrt(a)))

