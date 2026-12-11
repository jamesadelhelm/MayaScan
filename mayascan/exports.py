"""GIS exports: GeoJSON, KML, and CSV."""
from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pyproj import Transformer
from rasterio.transform import xy as pix2map_xy

from mayascan.candidate import Candidate
from mayascan.gpkg import Layer, write_gpkg
from mayascan.review import REVIEW_COLUMNS


def point_features(candidates: List[Candidate]) -> List[Dict[str, Any]]:
    """Candidate positions as GeoJSON Point features (WGS84): the highest point of a mound, or an LRM region's centroid."""
    feats = []
    for c in candidates:
        feats.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [c.lon, c.lat]},
                "properties": {
                    "cand_id": c.cand_id,
                    "score": c.score,
                    "density": c.density,
                    "peak_relief_m": c.peak_relief_m,
                    "mean_relief_m": c.mean_relief_m,
                    "area_m2": c.area_m2,
                    "extent": c.extent,
                    "aspect": c.aspect,
                    "consensus_support": c.consensus_support,
                    "prominence_m": c.prominence_m,
                    "compactness": c.compactness,
                    "solidity": c.solidity,
                    "peak_offset_ratio": c.peak_offset_ratio,
                    "width_m": c.width_m,
                    "height_m": c.height_m,
                    "dome_m": c.dome_m,
                    "dome_radius_m": c.dome_radius_m,
                    "detected_by": c.detected_by,
                    "relief_m": c.relief_m,
                    "regularity": c.regularity,
                    "retention": c.retention,
                    "through_ridge": c.through_ridge,
                    "flank_slope": c.flank_slope,
                    "likeness": c.likeness,
                    "linear_m": c.linear_m,
                    "crest_length_m": c.crest_length_m,
                    "point_density": c.point_density,
                    "cluster_id": c.cluster_id,
                    "dist_to_core_km": c.dist_to_core_km,
                    "feature_type": c.feature_type,
                },
            }
        )
    return feats


def write_geojson(candidates: List[Candidate], out_path: Path) -> None:
    feats = point_features(candidates)
    out_path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, indent=2), encoding="utf-8")


def footprint_features(
    candidates: List[Candidate],
    dtm_transform: Any,
    transformer_ll: Transformer,
) -> List[Dict[str, Any]]:
    """
    Candidate footprints as WGS84 Polygon features.

    Uses the detected outline when the detector produced one (the prominence
    detector's half-height contour), and otherwise the bounding box of the
    detected region.
    """
    feats = []
    for c in candidates:
        if c.footprint_rc:
            edge_rc = c.footprint_rc  # pixel-center coordinates, as pix2map_xy expects
        else:
            x0, y0, x1, y1 = c.bbox_px_x0, c.bbox_px_y0, c.bbox_px_x1, c.bbox_px_y1
            edge_rc = [(y0 - 0.5, x0 - 0.5), (y0 - 0.5, x1 + 0.5), (y1 + 0.5, x1 + 0.5), (y1 + 0.5, x0 - 0.5)]
        ring = []
        for (row, col) in edge_rc:
            x_map, y_map = pix2map_xy(dtm_transform, row, col)
            lon, lat = transformer_ll.transform(x_map, y_map)
            ring.append([round(float(lon), 8), round(float(lat), 8)])
        if ring[0] != ring[-1]:
            ring.append(ring[0])

        feats.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "cand_id": c.cand_id,
                    "score": c.score,
                    "density": c.density,
                    "peak_relief_m": c.peak_relief_m,
                    "area_m2": c.area_m2,
                    "width_m": c.width_m,
                    "height_m": c.height_m,
                    "extent": c.extent,
                    "aspect": c.aspect,
                    "compactness": c.compactness,
                    "solidity": c.solidity,
                    "peak_offset_ratio": c.peak_offset_ratio,
                    "prominence_m": c.prominence_m,
                    "consensus_support": c.consensus_support,
                    "cluster_id": c.cluster_id,
                    "dist_to_core_km": c.dist_to_core_km,
                    "feature_type": c.feature_type,
                    "centroid_lon": c.lon,
                    "centroid_lat": c.lat,
                },
            }
        )
    return feats


def write_regions_geojson(
    candidates: List[Candidate],
    dtm_transform: Any,
    transformer_ll: Transformer,
    out_path: Path,
) -> None:
    feats = footprint_features(candidates, dtm_transform, transformer_ll)
    out_path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, indent=2), encoding="utf-8")


def write_candidates_gpkg(
    candidates: List[Candidate],
    dtm_transform: Any,
    transformer_ll: Transformer,
    out_path: Path,
) -> Path:
    """GeoPackage with a point layer (candidate positions) and a footprint layer, for QGIS or ArcGIS.

    The point layer has empty review columns (see mayascan.review) for a reviewer to fill in.
    """
    points = point_features(candidates)
    for f in points:
        f["properties"].update({name: None for name, _ in REVIEW_COLUMNS})
    return write_gpkg(
        out_path,
        [
            Layer("candidates", "Point", points, "MayaScan candidate positions"),
            Layer(
                "candidate_footprints",
                "Polygon",
                footprint_features(candidates, dtm_transform, transformer_ll),
                "Bounding boxes of the detected regions",
            ),
        ],
    )


LIKENESS_FEATURES_FILE = "likeness_features.json"


def write_likeness_features(candidates: List[Candidate], out_path: Path) -> Optional[Path]:
    """What the likeness model read about each candidate, for re-ranking from a reviewer's verdicts
    (mayascan.review.adapted_scores). Nothing is written when no candidate carries them."""
    have = [c for c in candidates if c.likeness_features]
    if not have:
        return None
    names = sorted({k for c in have for k in c.likeness_features})

    def num(v: Any) -> Optional[float]:
        return float(v) if v is not None and math.isfinite(float(v)) else None

    doc = {"version": 1, "features": names, "candidates": [
        {"cand_id": c.cand_id, "rank_height_m": num(c.rank_height_m), "likeness": num(c.likeness),
         "x": [num(c.likeness_features.get(k)) for k in names]} for c in have]}
    out_path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return out_path


def write_csv(candidates: List[Candidate], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cand_id",
                "score",
                "density",
                "peak_relief_m",
                "mean_relief_m",
                "area_m2",
                "extent",
                "aspect",
                "consensus_support",
                "prominence_m",
                "compactness",
                "solidity",
                "peak_offset_ratio",
                "width_m",
                "height_m",
                "dome_m",
                "dome_radius_m",
                "detected_by",
                "relief_m",
                "regularity",
                "retention",
                "through_ridge",
                "flank_slope",
                "likeness",
                "linear_m",
                "crest_length_m",
                "point_density",
                "lon",
                "lat",
                "cluster_id",
                "dist_to_core_km",
                "feature_type",
            ]
        )
        for c in candidates:
            w.writerow(
                [
                    c.cand_id,
                    f"{c.score:.6f}",
                    f"{c.density:.6f}",
                    f"{c.peak_relief_m:.4f}",
                    f"{c.mean_relief_m:.4f}",
                    f"{c.area_m2:.2f}",
                    f"{c.extent:.4f}",
                    f"{c.aspect:.3f}",
                    c.consensus_support,
                    f"{c.prominence_m:.4f}",
                    f"{c.compactness:.4f}",
                    f"{c.solidity:.4f}",
                    f"{c.peak_offset_ratio:.4f}",
                    f"{c.width_m:.2f}",
                    f"{c.height_m:.2f}",
                    "" if c.dome_m is None else f"{c.dome_m:.4f}",
                    "" if c.dome_radius_m is None else f"{c.dome_radius_m:g}",
                    c.detected_by or "",
                    "" if c.relief_m is None else f"{c.relief_m:.4f}",
                    "" if c.regularity is None else f"{c.regularity:.4f}",
                    "" if c.retention is None else f"{c.retention:.4f}",
                    "" if c.through_ridge is None else f"{c.through_ridge:.4f}",
                    "" if c.flank_slope is None else f"{c.flank_slope:.4f}",
                    "" if c.likeness is None else f"{c.likeness:.4f}",
                    "" if c.linear_m is None else f"{c.linear_m:.4f}",
                    "" if c.crest_length_m is None else f"{c.crest_length_m:.1f}",
                    "" if c.point_density is None else f"{c.point_density:.2f}",
                    f"{c.lon:.8f}",
                    f"{c.lat:.8f}",
                    c.cluster_id,
                    "" if c.dist_to_core_km is None else f"{c.dist_to_core_km:.4f}",
                    c.feature_type,
                ]
            )


def write_clusters_csv(candidates: List[Candidate], out_path: Path) -> None:
    clusters: Dict[int, List[Candidate]] = {}
    for c in candidates:
        if c.cluster_id == -1:
            continue
        clusters.setdefault(c.cluster_id, []).append(c)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cluster_id", "n", "mean_score", "mean_density", "centroid_lon", "centroid_lat"])
        for cid in sorted(clusters.keys()):
            pts = clusters[cid]
            n = len(pts)
            mean_score = float(np.mean([p.score for p in pts])) if n else 0.0
            mean_dens = float(np.mean([p.density for p in pts])) if n else 0.0
            clon = float(np.mean([p.lon for p in pts])) if n else 0.0
            clat = float(np.mean([p.lat for p in pts])) if n else 0.0
            w.writerow([cid, n, f"{mean_score:.6f}", f"{mean_dens:.6f}", f"{clon:.8f}", f"{clat:.8f}"])


def _kml_escape(s: str) -> str:
    return html.escape(s)


def write_kml(candidates: List[Candidate], out_path: Path, label_top_n: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_c = sorted(candidates, key=lambda c: c.score, reverse=True)
    top = sorted_c[: max(0, int(label_top_n))]
    rest = sorted_c[max(0, int(label_top_n)) :]

    kml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "<Document>",
        "<name>MayaScan Candidates</name>",
        '<Style id="topPin">',
        "<IconStyle><scale>1.1</scale><Icon><href>http://maps.google.com/mapfiles/kml/pushpin/ylw-pushpin.png</href></Icon></IconStyle>",
        "<LabelStyle><scale>1.0</scale></LabelStyle>",
        "</Style>",
        '<Style id="dot">',
        "<IconStyle><scale>0.35</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon></IconStyle>",
        "<LabelStyle><scale>0</scale></LabelStyle>",
        "</Style>",
    ]

    def placemark(c: Candidate, labeled: bool, style: str) -> List[str]:
        desc = (
            f"cand_id={c.cand_id}<br/>"
            f"score={c.score:.4f}<br/>"
            f"density={c.density:.4f}<br/>"
            f"peak_relief_m={c.peak_relief_m:.3f}<br/>"
            f"area_m2={c.area_m2:.0f}<br/>"
            f"extent={c.extent:.3f}<br/>"
            f"aspect={c.aspect:.2f}<br/>"
            f"consensus_support={c.consensus_support}<br/>"
            f"prominence_m={c.prominence_m:.3f}<br/>"
            f"compactness={c.compactness:.3f}<br/>"
            f"solidity={c.solidity:.3f}<br/>"
            f"cluster_id={c.cluster_id}"
        )
        if c.dist_to_core_km is not None:
            desc += f"<br/>dist_to_core_km={c.dist_to_core_km:.3f}"

        name = f"Candidate {c.cand_id} (score={c.score:.2f})" if labeled else ""

        return [
            "<Placemark>",
            f"<name>{_kml_escape(name)}</name>",
            f"<styleUrl>#{style}</styleUrl>",
            f"<description><![CDATA[{desc}]]></description>",
            f"<Point><coordinates>{c.lon:.8f},{c.lat:.8f},0</coordinates></Point>",
            "</Placemark>",
        ]

    kml.append("<Folder><name>Top Ranked (labeled)</name>")
    for c in top:
        kml.extend(placemark(c, labeled=True, style="topPin"))
    kml.append("</Folder>")

    kml.append("<Folder><name>All Candidates (unlabeled)</name>")
    for c in rest:
        kml.extend(placemark(c, labeled=False, style="dot"))
    kml.append("</Folder>")

    kml.append("</Document></kml>")
    out_path.write_text("\n".join(kml), encoding="utf-8")

