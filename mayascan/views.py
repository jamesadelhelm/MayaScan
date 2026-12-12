"""Terrain visualizations that archaeologists read by eye.

These are the standard relief views used in LiDAR prospection (see Kokalj & Hesse,
"Airborne laser scanning raster data visualization", 2017, and the Relief
Visualization Toolbox). They are written as GeoTIFFs so they open directly in QGIS
or ArcGIS, and they stay useful where automatic detection misses features.

All functions take a DTM in metres with NaN for no data and return float32 arrays
with NaN where the DTM has no data.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mayascan.log import LOG
from mayascan.mounds import _threads
from mayascan.terrain import compute_slope_degrees, hillshade, shade, surface_angles, write_float_geotiff


@dataclass(frozen=True)
class ViewSettings:
    directions: int = 16
    radius_m: float = 10.0
    sun_altitude_deg: float = 35.0


def multi_hillshade(dtm: np.ndarray, res_m: float, directions: int = 16, altitude_deg: float = 35.0) -> np.ndarray:
    """Mean of hillshades lit from evenly spaced azimuths; avoids hiding features aligned with one light."""
    total = np.zeros(dtm.shape, dtype="float64")
    angles = surface_angles(dtm, res_m)  # the surface once, then each light
    for i in range(directions):
        total += shade(*angles, azimuth_deg=360.0 * i / directions, altitude_deg=altitude_deg)
    out = (total / directions).astype("float32")
    out[~np.isfinite(dtm)] = np.nan
    return out


def _direction_offsets(angle_rad: float, max_steps: int) -> list[tuple[int, int, float]]:
    """Unique pixel offsets (drow, dcol, distance in pixels) along one direction."""
    seen: set[tuple[int, int]] = set()
    offsets: list[tuple[int, int, float]] = []
    for k in range(1, max_steps + 1):
        dcol = int(round(k * math.sin(angle_rad)))
        drow = int(round(-k * math.cos(angle_rad)))  # 0 rad = north = up
        if (drow, dcol) in seen or (drow, dcol) == (0, 0):
            continue
        dist = math.hypot(drow, dcol)
        if dist > max_steps + 0.5:
            continue
        seen.add((drow, dcol))
        offsets.append((drow, dcol, dist))
    return offsets


def _horizon_angle(z: np.ndarray, padded: np.ndarray, steps: int, res_m: float, angle_rad: float) -> np.ndarray:
    """Highest elevation angle (radians) towards the horizon in one direction; NaN if no valid neighbour."""
    rows, cols = z.shape
    best = np.full(z.shape, -np.inf)  # the steepest rise (tangent of the angle); arctan keeps the order
    with np.errstate(invalid="ignore"):
        for drow, dcol, dist in _direction_offsets(angle_rad, steps):
            neighbour = padded[steps + drow : steps + drow + rows, steps + dcol : steps + dcol + cols]
            np.fmax(best, (neighbour - z) / (dist * res_m), out=best)
    best[np.isinf(best)] = np.nan
    return np.arctan(best)


def sky_view_and_openness(
    dtm: np.ndarray, res_m: float, radius_m: float = 10.0, directions: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Sky-view factor (0..1, 1 = open flat ground) and openness (degrees, 90 on a plane).

    Openness above 90 marks convex features such as mounds. For negative openness,
    pass the negated DTM. Directions are searched a few at a time in parallel (one per
    thread the detector may use) and summed in order, so memory stays at a few copies
    of the DTM per thread and the result does not depend on the number of threads.
    """
    steps = max(1, int(math.ceil(radius_m / res_m)))
    z = dtm.astype("float64")
    padded = np.pad(z, steps, mode="constant", constant_values=np.nan)
    sin_sum = np.zeros(z.shape)
    zenith_sum = np.zeros(z.shape)
    count = np.zeros(z.shape)
    angles = [2.0 * math.pi * d / directions for d in range(directions)]
    batch = max(1, min(directions, _threads()))
    with ThreadPoolExecutor(max_workers=batch) as pool:
        for b0 in range(0, directions, batch):
            for angle in pool.map(lambda a: _horizon_angle(z, padded, steps, res_m, a), angles[b0:b0 + batch]):
                ok = np.isfinite(angle)
                sin_sum += np.where(ok, np.sin(np.clip(angle, 0.0, None)), 0.0)
                zenith_sum += np.where(ok, 90.0 - np.degrees(angle), 0.0)
                count += ok

    valid = (count > 0) & np.isfinite(dtm)
    denom = np.maximum(count, 1.0)
    svf = np.where(valid, 1.0 - sin_sum / denom, np.nan).astype("float32")
    open_deg = np.where(valid, zenith_sum / denom, np.nan).astype("float32")
    return svf, open_deg


@dataclass
class TerrainViews:
    hillshade: np.ndarray
    multi_hillshade: np.ndarray
    slope_deg: np.ndarray
    sky_view_factor: np.ndarray
    positive_openness: np.ndarray
    negative_openness: np.ndarray

    def items(self) -> list[tuple[str, np.ndarray]]:
        return [
            ("hillshade", self.hillshade),
            ("hillshade_multi", self.multi_hillshade),
            ("slope", self.slope_deg),
            ("sky_view_factor", self.sky_view_factor),
            ("openness_positive", self.positive_openness),
            ("openness_negative", self.negative_openness),
        ]


def compute_views(dtm: np.ndarray, res_m: float, settings: ViewSettings | None = None) -> TerrainViews:
    s = settings or ViewSettings()
    svf, pos_open = sky_view_and_openness(dtm, res_m, s.radius_m, s.directions)
    _, neg_open = sky_view_and_openness(-dtm, res_m, s.radius_m, s.directions)
    single = hillshade(dtm, res_m, azimuth_deg=315.0, altitude_deg=s.sun_altitude_deg)
    single[~np.isfinite(dtm)] = np.nan
    slope = compute_slope_degrees(dtm, res_m).astype("float32")
    slope[~np.isfinite(dtm)] = np.nan
    return TerrainViews(
        hillshade=single,
        multi_hillshade=multi_hillshade(dtm, res_m, s.directions, s.sun_altitude_deg),
        slope_deg=slope,
        sky_view_factor=svf,
        positive_openness=pos_open,
        negative_openness=neg_open,
    )


def write_views(
    dtm: np.ndarray, res_m: float, profile: dict[str, Any], out_dir: Path, settings: ViewSettings | None = None
) -> list[Path]:
    """Compute every view and write each as a GeoTIFF under out_dir. Returns the paths."""
    views = compute_views(dtm, res_m, settings)
    paths = []
    for name, arr in views.items():
        path = out_dir / f"{name}.tif"
        write_float_geotiff(path, arr, profile, nodata=float("nan"))
        paths.append(path)
    LOG.info("Wrote %d terrain views to %s", len(paths), out_dir)
    return paths
