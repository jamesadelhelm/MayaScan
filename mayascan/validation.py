"""Scoring against known sites, with a chance baseline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.ndimage import distance_transform_edt

from mayascan.candidate import Candidate
from mayascan.geo import haversine_m


def load_known_sites(path: Path) -> List[Dict[str, Any]]:
    """
    Load known archaeological site locations from a CSV or GeoJSON file.

    CSV format (minimum columns required: lat, lon; name is optional):
        name,lat,lon
        Structure A,17.123,-89.456

    GeoJSON format: FeatureCollection of Point features.  The 'name'
    property (or 'id') is used as the site label if present.

    Returns a list of dicts with keys: name (str), lat (float), lon (float).
    """
    suffix = path.suffix.lower()
    sites: List[Dict[str, Any]] = []

    if suffix == ".geojson" or suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        features = data.get("features", [])
        for i, feat in enumerate(features):
            geom = feat.get("geometry", {})
            if geom.get("type") != "Point":
                continue
            coords = geom.get("coordinates", [])
            if len(coords) < 2:
                continue
            lon_s, lat_s = float(coords[0]), float(coords[1])
            props = feat.get("properties") or {}
            name = str(props.get("name") or props.get("id") or props.get("Name") or f"site_{i+1}")
            sites.append({"name": name, "lat": lat_s, "lon": lon_s})
    else:
        import csv as _csv
        with path.open(newline="", encoding="utf-8") as f:
            reader = _csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"Empty or header-less CSV: {path}")
            fields_lower = [h.lower().strip() for h in reader.fieldnames]
            if "lat" not in fields_lower or "lon" not in fields_lower:
                raise ValueError(
                    f"Validation CSV must have 'lat' and 'lon' columns. Found: {list(reader.fieldnames)}"
                )
            lat_col = reader.fieldnames[fields_lower.index("lat")]
            lon_col = reader.fieldnames[fields_lower.index("lon")]
            name_col = None
            for candidate_name in ("name", "Name", "NAME", "site", "id"):
                if candidate_name in reader.fieldnames:
                    name_col = candidate_name
                    break
            for i, row in enumerate(reader):
                try:
                    lat_s = float(row[lat_col])
                    lon_s = float(row[lon_col])
                except (TypeError, ValueError):
                    continue
                name = str(row[name_col]) if name_col and row.get(name_col) else f"site_{i+1}"
                sites.append({"name": name, "lat": lat_s, "lon": lon_s})

    return sites


def chance_hit_rate(
    candidates: List[Candidate],
    valid_mask: np.ndarray,
    match_radius_m: float,
    res_m: float,
) -> float:
    """
    Probability that a uniformly random point on valid terrain lies within
    match_radius_m of some candidate.

    This is the recall a set of meaningless reference points would be expected
    to score.  Recall is only evidence of detection when it clearly exceeds it.
    """
    n_valid = int(np.count_nonzero(valid_mask))
    if not candidates or n_valid == 0:
        return 0.0
    h, w = valid_mask.shape
    away = np.ones((h, w), dtype=bool)
    for c in candidates:
        row = min(h - 1, max(0, int(round(c.px_y))))
        col = min(w - 1, max(0, int(round(c.px_x))))
        away[row, col] = False
    dist_m = distance_transform_edt(away) * float(res_m)
    return float(np.count_nonzero((dist_m <= match_radius_m) & valid_mask) / n_valid)


def validate_candidates(
    candidates: List[Candidate],
    known_sites: List[Dict[str, Any]],
    match_radius_m: float,
) -> Dict[str, Any]:
    """
    For each known site, find the closest candidate within match_radius_m.
    Returns a dict with hit-rate metrics and per-site results.
    """
    sorted_c = sorted(candidates, key=lambda c: c.score, reverse=True)
    rank_map = {c.cand_id: (rank + 1) for rank, c in enumerate(sorted_c)}

    per_site: List[Dict[str, Any]] = []
    hits_by_rank: Dict[int, int] = {}

    for site in known_sites:
        slat, slon = float(site["lat"]), float(site["lon"])
        best_dist = float("inf")
        best_cand = None
        for c in candidates:
            d = haversine_m(slat, slon, c.lat, c.lon)
            if d < best_dist:
                best_dist = d
                best_cand = c

        hit = best_cand is not None and best_dist <= match_radius_m
        rank = rank_map.get(best_cand.cand_id) if best_cand else None
        per_site.append(
            {
                "name": site["name"],
                "lat": slat,
                "lon": slon,
                "hit": hit,
                "matched_cand_id": best_cand.cand_id if best_cand and hit else None,
                "matched_rank": rank if hit else None,
                "dist_m": round(best_dist, 1) if best_cand else None,
                "matched_score": round(best_cand.score, 4) if best_cand and hit else None,
            }
        )
        if hit and rank is not None:
            hits_by_rank[rank] = hits_by_rank.get(rank, 0) + 1

    n_sites = len(known_sites)
    n_hits = sum(1 for s in per_site if s["hit"])
    recall = float(n_hits) / max(1, n_sites)

    hit_ranks = [s["matched_rank"] for s in per_site if s["hit"] and s["matched_rank"] is not None]
    mean_rank = float(sum(hit_ranks)) / len(hit_ranks) if hit_ranks else None
    median_rank = float(sorted(hit_ranks)[len(hit_ranks) // 2]) if hit_ranks else None

    cutoffs = [10, 25, 50, 100]
    hits_at = {}
    for k in cutoffs:
        hits_at[f"hits_top_{k}"] = sum(1 for r in hit_ranks if r <= k) if hit_ranks else 0

    return {
        "known_sites": n_sites,
        "hits": n_hits,
        "recall": round(recall, 4),
        "match_radius_m": match_radius_m,
        "mean_rank_of_hits": round(mean_rank, 1) if mean_rank is not None else None,
        "median_rank_of_hits": median_rank,
        "total_candidates": len(candidates),
        **hits_at,
        "per_site": per_site,
    }


def write_validation_json(results: Dict[str, Any], out_path: Path) -> None:
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

