"""Minimal OGC GeoPackage writer for point and polygon layers in WGS84.

GeoPackage is a SQLite file that QGIS and ArcGIS open directly, so writing it with
the standard library avoids a GDAL Python dependency. Only what MayaScan needs is
implemented: 2D Point and Polygon features in EPSG:4326 with scalar attributes.
Spec: https://www.geopackage.org/spec/
"""
from __future__ import annotations

import sqlite3
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pyproj import CRS

_APPLICATION_ID = 0x47504B47  # "GPKG"
_USER_VERSION = 10200  # GeoPackage 1.2
_SRS_ID = 4326
_WKB_TYPES = {"Point": 1, "Polygon": 3}


@dataclass
class Layer:
    """One feature table. Features are GeoJSON-style dicts with geometry and properties."""

    name: str
    geometry_type: str  # "Point" or "Polygon"
    features: Sequence[dict[str, Any]]
    description: str = ""


def _wkb(geometry: dict[str, Any]) -> bytes:
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    if gtype == "Point":
        return struct.pack("<BIdd", 1, _WKB_TYPES["Point"], float(coords[0]), float(coords[1]))
    if gtype == "Polygon":
        out = [struct.pack("<BII", 1, _WKB_TYPES["Polygon"], len(coords))]
        for ring in coords:
            out.append(struct.pack("<I", len(ring)))
            out.extend(struct.pack("<dd", float(x), float(y)) for x, y in ring)
        return b"".join(out)
    raise ValueError(f"Unsupported geometry type: {gtype}")


def _envelope(geometry: dict[str, Any]) -> tuple[float, float, float, float]:
    if geometry["type"] == "Point":
        x, y = geometry["coordinates"]
        return x, x, y, y
    pts = [p for ring in geometry["coordinates"] for p in ring]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), max(xs), min(ys), max(ys)


def gpkg_geometry(geometry: dict[str, Any]) -> bytes:
    """GeoPackage binary: header (magic, version, flags, srs id, envelope) followed by WKB."""
    if geometry["type"] == "Point":
        flags, env = 0b00000001, b""  # little-endian, no envelope
    else:
        flags = 0b00000011  # little-endian, envelope [minx, maxx, miny, maxy]
        env = struct.pack("<dddd", *_envelope(geometry))
    return b"GP" + struct.pack("<BBi", 0, flags, _SRS_ID) + env + _wkb(geometry)


def _sql_type(values: list[Any]) -> str:
    present = [v for v in values if v is not None]
    if present and all(isinstance(v, bool) for v in present):
        return "BOOLEAN"
    if present and all(isinstance(v, int) and not isinstance(v, bool) for v in present):
        return "INTEGER"
    if present and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
        return "REAL"
    return "TEXT"


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _create_metadata_tables(con: sqlite3.Connection) -> None:
    con.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
    con.execute(f"PRAGMA user_version = {_USER_VERSION}")
    con.execute(
        """CREATE TABLE gpkg_spatial_ref_sys (
            srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY, organization TEXT NOT NULL,
            organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL, description TEXT)"""
    )
    con.executemany(
        "INSERT INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("Undefined cartesian SRS", -1, "NONE", -1, "undefined", "undefined cartesian coordinate reference system"),
            ("Undefined geographic SRS", 0, "NONE", 0, "undefined", "undefined geographic coordinate reference system"),
            ("WGS 84 geodetic", 4326, "EPSG", 4326, CRS.from_epsg(4326).to_wkt("WKT1_GDAL"), "longitude/latitude"),
        ],
    )
    con.execute(
        """CREATE TABLE gpkg_contents (
            table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, identifier TEXT UNIQUE,
            description TEXT DEFAULT '', last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE,
            srs_id INTEGER, CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id))"""
    )
    con.execute(
        """CREATE TABLE gpkg_geometry_columns (
            table_name TEXT NOT NULL, column_name TEXT NOT NULL, geometry_type_name TEXT NOT NULL,
            srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL,
            CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
            CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
            CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id))"""
    )


def _write_layer(con: sqlite3.Connection, layer: Layer) -> None:
    columns: list[str] = []
    for feat in layer.features:
        for key in feat.get("properties", {}):
            if key not in columns:
                columns.append(key)
    types = {c: _sql_type([f.get("properties", {}).get(c) for f in layer.features]) for c in columns}

    col_sql = "".join(f", {_quote(c)} {types[c]}" for c in columns)
    con.execute(
        f"CREATE TABLE {_quote(layer.name)} (fid INTEGER PRIMARY KEY AUTOINCREMENT, "
        f"geom {layer.geometry_type.upper()}{col_sql})"
    )
    placeholders = ", ".join(["?"] * (len(columns) + 1))
    names = ", ".join(["geom"] + [_quote(c) for c in columns])
    rows = []
    for feat in layer.features:
        props = feat.get("properties", {})
        rows.append([gpkg_geometry(feat["geometry"])] + [props.get(c) for c in columns])
    con.executemany(f"INSERT INTO {_quote(layer.name)} ({names}) VALUES ({placeholders})", rows)

    envs = [_envelope(f["geometry"]) for f in layer.features]
    bounds = (
        (min(e[0] for e in envs), min(e[2] for e in envs), max(e[1] for e in envs), max(e[3] for e in envs))
        if envs
        else (None, None, None, None)
    )
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    con.execute(
        "INSERT INTO gpkg_contents (table_name, data_type, identifier, description, last_change, "
        "min_x, min_y, max_x, max_y, srs_id) VALUES (?, 'features', ?, ?, ?, ?, ?, ?, ?, ?)",
        (layer.name, layer.name, layer.description, now, *bounds, _SRS_ID),
    )
    con.execute(
        "INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', ?, ?, 0, 0)",
        (layer.name, layer.geometry_type.upper(), _SRS_ID),
    )


def write_gpkg(path: Path, layers: Sequence[Layer]) -> Path:
    """Write layers to a new GeoPackage at path, replacing any existing file."""
    for layer in layers:
        if layer.geometry_type not in _WKB_TYPES:
            raise ValueError(f"Unsupported geometry type: {layer.geometry_type}")
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    try:
        with con:
            _create_metadata_tables(con)
            for layer in layers:
                _write_layer(con, layer)
    finally:
        con.close()
    return path
