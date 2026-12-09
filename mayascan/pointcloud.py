"""Point cloud QC and DTM construction with PDAL."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mayascan.log import LOG, run_cmd


def pdal_version() -> str:
    try:
        proc = subprocess.run(["pdal", "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return (proc.stdout or "").strip()
    except Exception:
        return "pdal (unknown)"


def query_point_cloud_info(laz_path: Path) -> Dict[str, Any]:
    """Run pdal info --summary and return parsed JSON, or {} on failure."""
    try:
        proc = subprocess.run(
            ["pdal", "info", "--summary", str(laz_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            return {}
        return json.loads(proc.stdout or "{}")
    except Exception:
        return {}


def check_point_cloud_density(laz_path: Path, dtm_resolution_m: float, ground_only: bool = False) -> Optional[float]:
    """
    Return approximate point density (pts/m²) or None if unavailable.
    Warns if density is too low for the chosen DTM resolution.
    Assumes the source CRS is metric (typical for pre-processed LAZ tiles).
    """
    info = query_point_cloud_info(laz_path)
    summary = info.get("summary", {})
    num_points = summary.get("num_points") or summary.get("numPoints")
    bounds = summary.get("bounds", {})

    if num_points is None or not bounds:
        LOG.info("Point cloud density check skipped (pdal info returned no summary data)")
        return None

    try:
        dx = float(bounds.get("maxx", 0)) - float(bounds.get("minx", 0))
        dy = float(bounds.get("maxy", 0)) - float(bounds.get("miny", 0))
        area_m2 = dx * dy
    except (TypeError, ValueError):
        return None

    if area_m2 <= 0:
        return None

    density = float(num_points) / area_m2
    LOG.info(
        "Point cloud: %d points | tile area ~%.0f m² | density ~%.2f pts/m²",
        int(num_points), area_m2, density,
    )

    # Thresholds: all returns need about 4 pts/m² for a 1 m DTM; ground-only data needs
    # about one ground point per DTM cell. Both scale with cell area.
    cell_m2 = float(dtm_resolution_m) ** 2
    kind = "ground points" if ground_only else "points"
    very_low, marginal = ((0.25, 1.0) if ground_only else (1.0, 4.0))
    very_low, marginal = very_low / cell_m2, marginal / cell_m2

    if density < very_low:
        msg = (
            f"Point density is very low ({density:.2f} {kind}/m²). "
            f"A reliable {dtm_resolution_m:.1f} m DTM typically needs ≥{marginal:g} {kind}/m². "
            "Results are likely unreliable — consider a coarser resolution or "
            "a better-covered tile."
        )
        LOG.warning(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
    elif density < marginal:
        msg = (
            f"Point density is marginal ({density:.2f} {kind}/m²) for a "
            f"{dtm_resolution_m:.1f} m DTM. Consider a coarser --resolution-m or "
            "verify point coverage before interpreting results."
        )
        LOG.warning(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
    else:
        LOG.info("Point density adequate for %.1f m resolution (%.2f %s/m²)", dtm_resolution_m, density, kind)

    return density


def build_dtm_from_laz(
    laz_path: Path,
    out_dtm_tif: Path,
    tmp_dir: Path,
    resolution_m: float,
    try_smrf: bool,
    smrf_scalar: float = 1.25,
    smrf_slope: float = 0.15,
    smrf_threshold: float = 0.5,
    smrf_window: float = 16.0,
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> None:
    """
    Robust PDAL approach:
    - optionally classify ground with SMRF into temp LAS
    - write DTM via writers.gdal using gdalopts

    ``bounds`` (min_x, min_y, max_x, max_y), multiples of the resolution, fixes
    the grid: the raster then covers exactly that rectangle, so DTMs of
    neighbouring tiles line up cell for cell.
    """
    if not laz_path.exists():
        raise FileNotFoundError(
            f"Input LAZ/LAS not found: {laz_path}\n"
            f"Tip: pass the real tile path."
        )

    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_path = laz_path

    if try_smrf:
        smrf_out = tmp_dir / "ground_smrf.las"
        LOG.info(
            "SMRF params: scalar=%.3f slope=%.3f threshold=%.3f window=%.1f",
            smrf_scalar, smrf_slope, smrf_threshold, smrf_window,
        )
        smrf_json = {
            "pipeline": [
                {"type": "readers.las", "filename": str(in_path)},
                {
                    "type": "filters.smrf",
                    "ignore": "Classification[7:7]",
                    "scalar": float(smrf_scalar),
                    "slope": float(smrf_slope),
                    "threshold": float(smrf_threshold),
                    "window": float(smrf_window),
                },
                {"type": "writers.las", "filename": str(smrf_out)},
            ]
        }
        smrf_path = tmp_dir / "pdal_smrf.json"
        smrf_path.write_text(json.dumps(smrf_json, indent=2), encoding="utf-8")
        LOG.info("Running: pdal pipeline %s", smrf_path)
        run_cmd(["pdal", "pipeline", str(smrf_path)])
        in_path = smrf_out

    pipeline: List[Dict[str, Any]] = [{"type": "readers.las", "filename": str(in_path)}]
    if try_smrf:
        pipeline.append({"type": "filters.range", "limits": "Classification[2:2]"})

    pipeline.append(
        {
            "type": "writers.gdal",
            "filename": str(out_dtm_tif),
            "resolution": float(resolution_m),
            "output_type": "min",
            "dimension": "Z",
            "data_type": "float32",
            "nodata": -9999.0,
            **(
                {}
                if bounds is None
                # PDAL places cells from min to max inclusive; stop one cell short.
                else {"bounds": f"([{bounds[0]},{bounds[2] - resolution_m}],[{bounds[1]},{bounds[3] - resolution_m}])"}
            ),
            "gdaldriver": "GTiff",
            "gdalopts": [
                "TILED=YES",
                "BLOCKXSIZE=256",
                "BLOCKYSIZE=256",
                "COMPRESS=DEFLATE",
                "PREDICTOR=2",
                "BIGTIFF=IF_SAFER",
            ],
        }
    )

    dtm_json = {"pipeline": pipeline}
    dtm_path = tmp_dir / "pdal_dtm.json"
    dtm_path.write_text(json.dumps(dtm_json, indent=2), encoding="utf-8")
    LOG.info("Running: pdal pipeline %s", dtm_path)
    run_cmd(["pdal", "pipeline", str(dtm_path)])

    if not out_dtm_tif.exists():
        raise RuntimeError(f"DTM did not get written (expected {out_dtm_tif})")



def point_cloud_extent(path: Path) -> Tuple[Tuple[float, float, float, float], Optional[str], int]:
    """A LAS/LAZ file's header extent (min_x, min_y, max_x, max_y), horizontal CRS as WKT, and point count.

    Reads only the header, so it is fast on large files.
    """
    proc = subprocess.run(
        ["pdal", "info", "--metadata", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Could not read the header of {path}: {(proc.stderr or '').strip()[:300]}")
    meta = json.loads(proc.stdout or "{}").get("metadata", {})
    try:
        rect = (float(meta["minx"]), float(meta["miny"]), float(meta["maxx"]), float(meta["maxy"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{path} has no extent in its header") from exc
    srs = meta.get("srs") or {}
    wkt = srs.get("horizontal") or srs.get("wkt") or None
    return rect, wkt, int(meta.get("count") or 0)


def crop_point_clouds(paths: List[Path], rect: Tuple[float, float, float, float], out_path: Path) -> int:
    """Write the points of several LAS/LAZ files that fall inside ``rect`` to one LAZ file.

    Returns the number of points written.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = rect
    pipeline: List[Dict[str, Any]] = [{"type": "readers.las", "filename": str(p)} for p in paths]
    pipeline += [
        {"type": "filters.merge"},
        {"type": "filters.crop", "bounds": f"([{x0},{x1}],[{y0},{y1}])"},
        {"type": "writers.las", "filename": str(out_path), "compression": "laszip", "minor_version": 4},
    ]
    spec = out_path.with_suffix(".json")
    spec.write_text(json.dumps({"pipeline": pipeline}, indent=2), encoding="utf-8")
    run_cmd(["pdal", "pipeline", str(spec)])
    if not out_path.exists():
        raise RuntimeError(f"Cropped point cloud was not written ({out_path})")
    _, _, count = point_cloud_extent(out_path)
    return count
