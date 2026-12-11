"""Finding and downloading USGS 3DEP LiDAR for an area of interest.

USGS publishes every 3DEP point cloud as an Entwine Point Tile (EPT) dataset in the
public ``usgs-lidar-public`` bucket. An index of dataset boundaries is maintained at
https://github.com/hobuinc/usgs-lidar. MayaScan downloads that index (cached), picks
the dataset that best covers the requested box, and streams only the points inside
it with PDAL.
"""
from __future__ import annotations

import json
import os
import re
import struct
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pyproj import Geod, Transformer
from shapely.geometry import box, shape

from mayascan.geo import _utm_epsg_from_lonlat
from mayascan.log import LOG, run_cmd

INDEX_URL = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
INDEX_MAX_AGE_S = 30 * 24 * 3600
EPT_SRS = "EPSG:3857"
_GEOD = Geod(ellps="WGS84")
_YEAR_RE = re.compile(r"(?<!\d)(19[89]\d|20[0-4]\d)(?!\d)")
# Newer USGS work units end in a letter and a two-digit fiscal year, e.g. OH_StatewideP3_7_B21.
_FY_SUFFIX_RE = re.compile(r"_[A-Z](\d{2})$")


@dataclass(frozen=True)
class BBox:
    """Area of interest in WGS84 degrees."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    @classmethod
    def parse(cls, text: str) -> BBox:
        """Parse ``min_lon,min_lat,max_lon,max_lat``."""
        parts = [p.strip() for p in str(text).split(",")]
        if len(parts) != 4:
            raise ValueError("Bounding box must be min_lon,min_lat,max_lon,max_lat (4 numbers).")
        try:
            min_lon, min_lat, max_lon, max_lat = (float(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"Bounding box values must be numbers, got {text!r}.") from exc
        bbox = cls(min_lon, min_lat, max_lon, max_lat)
        bbox.validate()
        return bbox

    def validate(self) -> None:
        if not (-180.0 <= self.min_lon < self.max_lon <= 180.0):
            raise ValueError("Bounding box longitudes must satisfy -180 <= min_lon < max_lon <= 180.")
        if not (-90.0 <= self.min_lat < self.max_lat <= 90.0):
            raise ValueError("Bounding box latitudes must satisfy -90 <= min_lat < max_lat <= 90.")

    @property
    def center(self) -> tuple[float, float]:
        return (self.min_lon + self.max_lon) / 2.0, (self.min_lat + self.max_lat) / 2.0

    @property
    def area_km2(self) -> float:
        area_m2, _ = _GEOD.geometry_area_perimeter(self.polygon())
        return abs(area_m2) / 1e6

    def polygon(self) -> Any:
        return box(self.min_lon, self.min_lat, self.max_lon, self.max_lat)

    def as_text(self) -> str:
        return f"{self.min_lon:.6f},{self.min_lat:.6f},{self.max_lon:.6f},{self.max_lat:.6f}"


@dataclass(frozen=True)
class Dataset:
    """One 3DEP point cloud dataset and how well it covers the area of interest."""

    name: str
    url: str
    points: int
    year: int | None
    coverage: float  # fraction of the bbox inside the dataset boundary
    density_per_m2: float  # average over the whole dataset

    def estimated_points(self, bbox: BBox) -> int:
        return int(self.density_per_m2 * bbox.area_km2 * 1e6 * self.coverage)


def default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "mayascan"


def load_index(cache_dir: Path | None = None, url: str = INDEX_URL, max_age_s: float = INDEX_MAX_AGE_S) -> dict:
    """Return the 3DEP boundary index, downloading it when the cached copy is missing or old."""
    cache_dir = cache_dir or default_cache_dir()
    path = cache_dir / "3dep_resources.geojson"
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < max_age_s
    if not fresh:
        LOG.info("Downloading 3DEP dataset index: %s", url)
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed https URL
                data = resp.read()
            json.loads(data)  # refuse to cache a truncated or error page
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        except (OSError, ValueError) as exc:
            if not path.exists():
                raise RuntimeError(f"Could not download the 3DEP index from {url}: {exc}") from exc
            LOG.warning("Could not refresh the 3DEP index (%s); using the cached copy.", exc)
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_year(name: str) -> int | None:
    years = [int(y) for y in _YEAR_RE.findall(name)]
    if years:
        return max(years)
    m = _FY_SUFFIX_RE.search(name)
    return 2000 + int(m.group(1)) if m else None


def find_datasets(bbox: BBox, index: dict) -> list[Dataset]:
    """Datasets that overlap bbox, best first: most coverage, then newest, then densest."""
    aoi = bbox.polygon()
    found: list[Dataset] = []
    for feat in index.get("features", []):
        geom = feat.get("geometry")
        props = feat.get("properties") or {}
        if not geom or "url" not in props:
            continue
        boundary = shape(geom)
        if not boundary.intersects(aoi):
            continue
        coverage = boundary.intersection(aoi).area / aoi.area
        area_m2, _ = _GEOD.geometry_area_perimeter(boundary)
        points = int(props.get("count") or 0)
        density = points / abs(area_m2) if area_m2 else 0.0
        name = str(props.get("name", ""))
        found.append(Dataset(name, str(props["url"]), points, dataset_year(name), coverage, density))

    found.sort(key=lambda d: (round(d.coverage, 3), d.year or 0, d.density_per_m2), reverse=True)
    return found


def choose_dataset(bbox: BBox, index: dict, name: str | None = None) -> Dataset:
    datasets = find_datasets(bbox, index)
    if not datasets:
        raise RuntimeError(
            f"No USGS 3DEP point cloud covers {bbox.as_text()}. "
            "3DEP covers the United States and its territories; check the order (lon before lat)."
        )
    if name:
        for d in datasets:
            if d.name == name:
                return d
        names = ", ".join(d.name for d in datasets)
        raise RuntimeError(f"Dataset {name!r} does not overlap this box. Overlapping datasets: {names}")
    best = datasets[0]
    if best.coverage < 0.98:
        LOG.warning(
            "Best 3DEP dataset %s covers only %.0f%% of the box; the rest will be empty.",
            best.name, best.coverage * 100.0,
        )
    return best


def ept_pipeline(bbox: BBox, dataset: Dataset, out_path: Path, out_epsg: int, ground_only: bool = True) -> dict:
    """PDAL pipeline that streams the box from the EPT dataset into a LAZ in UTM."""
    to_ept = Transformer.from_crs("EPSG:4326", EPT_SRS, always_xy=True)
    xs, ys = to_ept.transform(
        [bbox.min_lon, bbox.max_lon, bbox.min_lon, bbox.max_lon],
        [bbox.min_lat, bbox.min_lat, bbox.max_lat, bbox.max_lat],
    )
    bounds = f"([{min(xs):.2f},{max(xs):.2f}],[{min(ys):.2f},{max(ys):.2f}])"

    stages: list[dict[str, Any]] = [{"type": "readers.ept", "filename": dataset.url, "bounds": bounds}]
    if ground_only:
        stages.append({"type": "filters.range", "limits": "Classification[2:2]"})
    else:
        # Drop low and high noise; keep everything else for ground classification.
        # One negated range per stage: within one filters.range, ranges of a dimension are ORed.
        stages.extend({"type": "filters.range", "limits": f"Classification![{c}:{c}]"} for c in (7, 18))
    stages += [
        {"type": "filters.reprojection", "in_srs": EPT_SRS, "out_srs": f"EPSG:{out_epsg}"},
        {"type": "writers.las", "filename": str(out_path), "compression": "laszip", "a_srs": f"EPSG:{out_epsg}"},
    ]
    return {"pipeline": stages}


class EmptyDownload(RuntimeError):
    """The dataset holds no points in the box, though its outline covers it."""


def las_point_count(path: Path) -> int:
    """Number of points recorded in a LAS/LAZ header (0 for an unreadable file)."""
    try:
        with open(path, "rb") as f:
            header = f.read(255)
    except OSError:
        return 0
    if len(header) < 111 or header[:4] != b"LASF":
        return 0
    legacy = struct.unpack_from("<I", header, 107)[0]
    if header[25] >= 4 and len(header) >= 255:  # LAS 1.4 keeps a 64-bit count
        return int(struct.unpack_from("<Q", header, 247)[0] or legacy)
    return int(legacy)


def fetch_point_cloud(
    bbox: BBox,
    dataset: Dataset,
    out_path: Path,
    ground_only: bool = True,
    epsg: int | None = None,
) -> Path:
    """Stream the points inside bbox to out_path (LAZ). Reuses an existing download.

    Points are reprojected to ``epsg``, by default the UTM zone of the box center.
    Raises EmptyDownload when the dataset returns no points for the box.
    """
    if out_path.exists():
        if las_point_count(out_path) > 0:
            LOG.info("Using cached download: %s", out_path)
            return out_path
        out_path.unlink()  # an empty or truncated file from an earlier run

    epsg = epsg or _utm_epsg_from_lonlat(*bbox.center)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.stem + ".partial.laz")
    pipe_path = out_path.with_name(out_path.stem + ".pipeline.json")
    pipe_path.write_text(json.dumps(ept_pipeline(bbox, dataset, partial, epsg, ground_only), indent=2), encoding="utf-8")

    LOG.info(
        "Streaming %s (%s) for %s -> EPSG:%d, about %s points",
        dataset.name, "ground only" if ground_only else "all classes", bbox.as_text(), epsg,
        f"{dataset.estimated_points(bbox):,}",
    )
    t0 = time.perf_counter()
    try:
        run_cmd(["pdal", "pipeline", str(pipe_path)])
    finally:
        pipe_path.unlink(missing_ok=True)
    if las_point_count(partial) == 0:
        partial.unlink(missing_ok=True)
        kind = "ground-classified points" if ground_only else "points"
        raise EmptyDownload(f"{dataset.name} returned no {kind} for {bbox.as_text()}.")
    partial.replace(out_path)
    LOG.info(
        "Downloaded %.1f MB in %.0f s: %s",
        out_path.stat().st_size / 1e6, time.perf_counter() - t0, out_path,
    )
    return out_path


def download_name(bbox: BBox, dataset: Dataset, ground_only: bool, epsg: int | None = None) -> str:
    """Stable file name so repeated runs on the same box reuse the download."""
    box_part = "_".join(f"{v:.5f}" for v in (bbox.min_lon, bbox.min_lat, bbox.max_lon, bbox.max_lat))
    box_part = box_part.replace("-", "m").replace(".", "p")
    crs_part = "" if epsg is None or epsg == _utm_epsg_from_lonlat(*bbox.center) else f"__epsg{epsg}"
    return f"{dataset.name}__{box_part}__{'ground' if ground_only else 'all'}{crs_part}.laz"


THREEDEP_LICENCE = "U.S. Geological Survey 3D Elevation Program (3DEP) LiDAR, public domain"


def source_metadata(bbox: BBox, dataset: Dataset, ground_only: bool) -> dict[str, Any]:
    """Provenance written into run_params.json."""
    return {
        "provider": "USGS 3DEP (usgs-lidar-public EPT)",
        "dataset": dataset.name,
        "url": dataset.url,
        "dataset_year": dataset.year,
        "bbox_wgs84": [bbox.min_lon, bbox.min_lat, bbox.max_lon, bbox.max_lat],
        "bbox_area_km2": round(bbox.area_km2, 4),
        "coverage_fraction": round(dataset.coverage, 4),
        "classes": "ground (2)" if ground_only else "all except noise (7, 18)",
        "licence": THREEDEP_LICENCE,
    }


@dataclass(frozen=True)
class AreaRequest:
    """A request to run on 3DEP data for a bounding box instead of a local file."""

    bbox: BBox
    dataset: str | None = None
    ground_only: bool = True
    cache_dir: Path = field(default_factory=default_cache_dir)
    epsg: int | None = None  # output CRS; default: UTM zone of the box center
    prefer: str | None = None  # use this dataset when it covers at least half the box (keeps survey tiles consistent)

    def fetch(self) -> tuple[Path, dict[str, Any]]:
        """Download (or reuse) the point cloud. Returns its path and provenance metadata."""
        index = load_index(self.cache_dir)
        first = choose_dataset(self.bbox, index, self.dataset)
        if self.dataset is None and self.prefer and first.name != self.prefer:
            preferred = [d for d in find_datasets(self.bbox, index) if d.name == self.prefer and d.coverage >= 0.5]
            first = preferred[0] if preferred else first
        # Index outlines are approximate: a dataset can claim a box and hold no points
        # there. Unless one was named, fall back to the next dataset that covers the box.
        candidates = [first] if self.dataset else [first] + [
            d for d in find_datasets(self.bbox, index) if d.name != first.name and d.coverage >= 0.5
        ]
        tried = []
        for dataset in candidates:
            path = self.cache_dir / "3dep" / download_name(self.bbox, dataset, self.ground_only, self.epsg)
            try:
                fetch_point_cloud(self.bbox, dataset, path, self.ground_only, self.epsg)
            except EmptyDownload as exc:
                LOG.warning("%s", exc)
                tried.append(dataset.name)
                continue
            return path, source_metadata(self.bbox, dataset, self.ground_only)
        hint = "" if not self.ground_only else " If the data is not ground-classified, retry with --all-classes."
        raise RuntimeError(f"No points found in {self.bbox.as_text()} (tried {', '.join(tried)}).{hint}")
