"""A QGIS project for a run: terrain views, candidates and the answer key, styled.

Opening `<run>.qgs` in QGIS loads the run's rasters and candidate layers with
styles chosen for spotting mounds, so nobody has to load and stretch a dozen
files by hand. Paths in the project are relative, so the run folder can be moved
or zipped. Only the standard library, rasterio and pyproj are needed: the project
is plain XML in the QGIS 3 format.

    python -m mayascan.qgis_project RUN_DIR [--answer-key KEY.geojson]
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
from pyproj import CRS

from mayascan.review import VERDICT_LABELS, ensure_review_columns

WGS84 = CRS.from_epsg(4326)
LABEL_TOP_N = 50  # candidates labelled with their rank
POINTS_SHOWN_BELOW = 2.0  # ground points per m²: denser ground is left transparent

# (file stem, layer name, visible, style). Order is bottom to top within the group.
TERRAIN = (
    ("dtm", "Elevation (DTM)", False, "elevation"),
    ("point_density", "Ground points per m² (thin data in red)", False, "points"),
    ("slope", "Slope (degrees)", False, "slope"),
    ("openness_negative", "Negative openness", False, "grey_inverted"),
    ("openness_positive", "Positive openness", False, "grey"),
    ("sky_view_factor", "Sky-view factor", False, "grey"),
    ("hillshade", "Hillshade (one light)", False, "grey"),
    ("hillshade_multi", "Hillshade (16 directions)", True, "grey"),
    ("lrm", "Local relief", True, "relief"),
    ("mound_density", "Mound density", False, "density"),
)


@dataclass
class _Raster:
    path: Path
    name: str
    visible: bool
    style: str
    crs: CRS
    stats: Tuple[float, float]


@dataclass
class _Vector:
    source: str  # relative, may carry |layername=
    path: Path
    name: str
    geometry: str  # Point, Polygon
    visible: bool
    style: str
    crs: CRS = field(default_factory=lambda: WGS84)


def _raster_file(run_dir: Path, stem: str) -> Optional[Path]:
    for folder in (run_dir, run_dir / "views"):
        for ext in (".tif", ".vrt"):
            p = folder / f"{stem}{ext}"
            if p.exists():
                return p
    return None


def _stats(path: Path, style: str) -> Tuple[float, float]:
    """Display range from a decimated read: cheap even for a survey mosaic."""
    with rasterio.open(path) as src:
        scale = max(1, int(max(src.width, src.height) // 1500))
        a = src.read(1, masked=True, out_shape=(max(1, src.height // scale), max(1, src.width // scale)))
    v = np.asarray(a.astype("float64").filled(np.nan))
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0
    if style == "relief":
        m = max(0.3, float(np.percentile(np.abs(v), 99)))
        return -m, m
    if style == "density":
        return 0.0, max(1e-6, float(np.percentile(v, 99.5)))
    if style == "points":  # fixed: under about 1 point per m² the DTM is thin, over 2 it is not shown
        return 0.0, POINTS_SHOWN_BELOW
    lo, hi = (float(x) for x in np.percentile(v, [1, 99] if style == "elevation" else [0.5, 99.5]))
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi


def _crs_of(path: Path) -> Optional[CRS]:
    with rasterio.open(path) as src:
        return CRS.from_wkt(src.crs.to_wkt()) if src.crs else None


def _extent(paths: Sequence[Path]) -> Optional[Tuple[float, float, float, float]]:
    for p in paths:
        with rasterio.open(p) as src:
            b = src.bounds
            return b.left, b.bottom, b.right, b.top
    return None


def default_answer_key(run_dir: Path) -> Path:
    return run_dir.parent / "answer_keys" / f"{run_dir.name}.geojson"


def project_path(run_dir: Path) -> Path:
    return run_dir / f"{run_dir.name}.qgs"


def layer_definition_path(run_dir: Path) -> Path:
    return run_dir / f"{run_dir.name}.qlr"


# --- XML helpers -----------------------------------------------------------

def _sub(parent: ET.Element, tag: str, text: Optional[str] = None, **attrs: str) -> ET.Element:
    el = ET.SubElement(parent, tag, {k.rstrip("_"): str(v) for k, v in attrs.items()})
    if text is not None:
        el.text = text
    return el


def _srs(parent: ET.Element, crs: CRS, wrap: bool = True) -> None:
    """A CRS element: map layers wrap it in <srs>, project and canvas settings do not."""
    sr = _sub(_sub(parent, "srs") if wrap else parent, "spatialrefsys", nativeFormat="Wkt")
    _sub(sr, "wkt", crs.to_wkt())
    epsg = crs.to_epsg()
    _sub(sr, "authid", f"EPSG:{epsg}" if epsg else "")
    _sub(sr, "description", crs.name)


def _options(parent: ET.Element, values: Dict[str, str]) -> None:
    opt = _sub(parent, "Option", type="Map")
    for k, v in values.items():
        _sub(opt, "Option", name=k, value=v, type="QString")


def _symbol(parent: ET.Element, kind: str, layer_class: str, props: Dict[str, str], name: str = "0") -> None:
    sym = _sub(parent, "symbol", type=kind, name=name, alpha="1", clip_to_extent="1", force_rhr="0")
    _options(_sub(sym, "layer", class_=layer_class, enabled="1", pass_="0", locked="0"), props)


def _color_ramp_shader(parent: ET.Element, lo: float, hi: float, stops: Sequence[Tuple[float, str]],
                       clip: bool = False) -> None:
    shader = _sub(_sub(parent, "rastershader"), "colorrampshader", colorRampType="INTERPOLATED",
                  classificationMode="2", clip="1" if clip else "0", minimumValue=f"{lo:g}", maximumValue=f"{hi:g}")
    for t, color in stops:
        value = lo + t * (hi - lo)
        alpha = "0" if color == "none" else "255"
        _sub(shader, "item", value=f"{value:.6g}", color="#ffffff" if color == "none" else color,
             alpha=alpha, label=f"{value:.3g}")


def _raster_renderer(pipe: ET.Element, r: _Raster) -> None:
    lo, hi = r.stats
    if r.style in ("grey", "grey_inverted"):
        rr = _sub(pipe, "rasterrenderer", type="singlebandgray", grayBand="1", opacity="1", alphaBand="-1",
                  gradient="WhiteToBlack" if r.style == "grey_inverted" else "BlackToWhite", nodataColor="")
        ce = _sub(rr, "contrastEnhancement")
        _sub(ce, "minValue", f"{lo:.6g}")
        _sub(ce, "maxValue", f"{hi:.6g}")
        _sub(ce, "algorithm", "StretchToMinimumMaximum")
        return
    if r.style == "relief":  # diverging, transparent near zero so the hillshade shows through
        stops = [(0.0, "#2166ac"), (0.3, "#92c5de"), (0.5, "#f7f7f7"), (0.7, "#f4a582"), (1.0, "#b2182b")]
        opacity = "0.55"
    elif r.style == "density":
        stops = [(0.0, "none"), (0.05, "#fee8c8"), (0.5, "#fdbb84"), (1.0, "#e34a33")]
        opacity = "0.6"
    elif r.style == "points":  # red where ground points are thin, transparent from POINTS_SHOWN_BELOW up
        stops = [(0.0, "#b30000"), (0.25, "#e34a33"), (0.5, "#fdbb84"), (0.999, "#fee8c8"), (1.0, "none")]
        opacity = "0.6"
    elif r.style == "slope":
        stops = [(0.0, "#ffffff"), (0.5, "#bdbdbd"), (1.0, "#252525")]
        opacity = "1"
    else:  # elevation
        stops = [(0.0, "#2b83ba"), (0.25, "#abdda4"), (0.5, "#ffffbf"), (0.75, "#fdae61"), (1.0, "#d7191c")]
        opacity = "1"
    rr = _sub(pipe, "rasterrenderer", type="singlebandpseudocolor", band="1", opacity=opacity, alphaBand="-1",
              classificationMin=f"{lo:.6g}", classificationMax=f"{hi:.6g}", nodataColor="")
    _color_ramp_shader(rr, lo, hi, stops)


_VERDICT = "lower(replace(\"verdict\", ' ', '_'))"  # as mayascan.review reads it: "Not mound" counts
_NULL = "{2839923C-8B7D-419E-B84B-CA2FE9B80EC7}"  # how QGIS's value map stores NULL


def _verdict_editor(layer: ET.Element) -> None:
    """A drop-down for the verdict column, so a reviewer can fill it in QGIS's attribute form."""
    field = _sub(_sub(layer, "fieldConfiguration"), "field", name="verdict", configurationFlags="NoFlag")
    opts = _sub(_sub(_sub(field, "editWidget", type="ValueMap"), "config"), "Option", type="Map")
    values = _sub(opts, "Option", type="List", name="map")
    for name, value in (("(not reviewed)", _NULL), *((label, key) for key, label in VERDICT_LABELS.items())):
        _sub(_sub(values, "Option", type="Map"), "Option", type="QString", name=name, value=value)
    aliases = _sub(layer, "aliases")
    for i, (name, alias) in enumerate((("verdict", "Verdict"), ("verdict_note", "Reviewer's note"))):
        _sub(aliases, "alias", field=name, index=str(i), name=alias)


def _vector_renderer(layer: ET.Element, v: _Vector) -> None:
    if v.style == "candidates":
        # rule based: mounds red, depressions blue; outline marks how they were found
        rend = _sub(layer, "renderer-v2", type="RuleRenderer", symbollevels="0", enableorderby="1",
                    forceraster="0")
        rules = _sub(rend, "rules", key="root")
        syms = _sub(rend, "symbols")
        todo = f"coalesce({_VERDICT}, '') NOT IN ('mound', 'not_mound', 'unsure') AND "
        for i, (label, expr, shape, fill, size) in enumerate((
            ("Depression", todo + "\"feature_type\" = 'depression'", "circle", "#2c7bb6", "2.2"),
            (f"Mound, rank 1–{LABEL_TOP_N}", todo + f"\"feature_type\" != 'depression' AND \"cand_id\" <= {LABEL_TOP_N}",
             "circle", "#d7191c", "3.2"),
            ("Mound", todo + f"\"feature_type\" != 'depression' AND \"cand_id\" > {LABEL_TOP_N}", "circle",
             "#fdae61", "2.4"),
            ("Reviewed: mound", f"{_VERDICT} = 'mound'", "star", "#1a9641", "4.2"),
            ("Reviewed: unsure", f"{_VERDICT} = 'unsure'", "diamond", "#ffff33", "3.2"),
            ("Reviewed: not a mound", f"{_VERDICT} = 'not_mound'", "cross2", "#636363", "2.4"),
        )):
            _sub(rules, "rule", key=f"r{i}", symbol=str(i), label=label, filter=expr)
            _symbol(syms, "marker", "SimpleMarker", {
                "name": shape, "color": fill, "outline_color": fill if shape == "cross2" else "#000000",
                "outline_width": "0.5" if shape == "cross2" else "0.2",
                "outline_width_unit": "MM", "size": size, "size_unit": "MM",
            }, name=str(i))
        order = _sub(rend, "orderby")
        _sub(order, "orderByClause", "\"cand_id\"", asc="0", nullsFirst="0")
    else:
        rend = _sub(layer, "renderer-v2", type="singleSymbol", symbollevels="0", forceraster="0")
        syms = _sub(rend, "symbols")
        if v.style == "footprints":
            _symbol(syms, "fill", "SimpleFill", {
                "style": "no", "color": "0,0,0,0", "outline_color": "#ffff00", "outline_width": "0.4",
                "outline_width_unit": "MM", "outline_style": "solid",
            })
        elif v.style == "reviewed":
            _symbol(syms, "fill", "SimpleFill", {
                "style": "no", "color": "0,0,0,0", "outline_color": "#00a0ff", "outline_width": "0.3",
                "outline_width_unit": "MM", "outline_style": "dash",
            })
        else:  # answer key structures
            _symbol(syms, "marker", "SimpleMarker", {
                "name": "cross2", "color": "#00e5ff", "outline_color": "#00e5ff", "outline_width": "0.6",
                "outline_width_unit": "MM", "size": "3.5", "size_unit": "MM",
            })
    if v.style == "candidates":
        lab = _sub(layer, "labeling", type="simple")
        st = _sub(lab, "settings", calloutType="simple")
        _sub(st, "text-style", fieldName=f"if(\"cand_id\" <= {LABEL_TOP_N}, to_string(\"cand_id\"), '')",
             isExpression="1", fontSize="9", textColor="0,0,0,255", fontWeight="75", namedStyle="Bold",
             fontFamily="", textOpacity="1")
        tf = st.find("text-style")
        assert tf is not None
        _sub(tf, "text-buffer", bufferDraw="1", bufferSize="0.8", bufferColor="255,255,255,255",
             bufferSizeUnits="MM", bufferOpacity="1")
        _sub(st, "placement", placement="0", dist="1", distUnits="MM", quadOffset="2")
        _sub(st, "rendering", obstacle="1", scaleVisibility="0", drawLabels="1", limitNumLabels="0")
        layer.set("labelsEnabled", "1")


def _rel(path: Path, base: Path) -> str:
    rel = os.path.relpath(path, base).replace(os.sep, "/")
    return rel if rel.startswith("../") else f"./{rel}"


def build_project(run_dir: Path, answer_key: Optional[Path] = None) -> ET.ElementTree:
    run_dir = Path(run_dir)
    rasters: List[_Raster] = []
    for stem, name, visible, style in TERRAIN:
        p = _raster_file(run_dir, stem)
        if p is None:
            continue
        crs = _crs_of(p)
        if crs is None:
            continue
        rasters.append(_Raster(p, name, visible, style, crs, _stats(p, style)))
    if not rasters:
        raise FileNotFoundError(f"No terrain rasters (dtm.tif or dtm.vrt) in {run_dir}")
    crs = rasters[0].crs

    vectors: List[_Vector] = []
    key = answer_key if answer_key is not None else default_answer_key(run_dir)
    if key.exists():
        vectors.append(_Vector(f"{_rel(key, run_dir)}|geometrytype=Polygon", key, "Answer key: reviewed cells",
                               "Polygon", True, "reviewed"))
        vectors.append(_Vector(f"{_rel(key, run_dir)}|geometrytype=Point", key, "Answer key: structures",
                               "Point", True, "structures"))
    gpkg = run_dir / "candidates.gpkg"
    if gpkg.exists():
        try:
            ensure_review_columns(gpkg)  # runs from before 0.5: the styling reads the verdict column
        except (sqlite3.Error, ValueError) as exc:
            raise ValueError(f"{gpkg} could not be read: {exc}") from exc
        vectors.append(_Vector("./candidates.gpkg|layername=candidate_footprints", gpkg, "Candidate footprints",
                               "Polygon", False, "footprints"))
        vectors.append(_Vector("./candidates.gpkg|layername=candidates", gpkg, "Candidates", "Point", True,
                               "candidates"))

    root = ET.Element("qgis", projectname=run_dir.name, version="3.34.0-Prizren")
    _sub(root, "homePath", path="")
    _sub(root, "title", f"MayaScan: {run_dir.name}")
    pc = _sub(root, "projectCrs")
    _srs(pc, crs, wrap=False)

    ids: Dict[int, str] = {}
    layers: List[object] = [*rasters, *vectors]
    for i, lyr in enumerate(layers):
        stem = Path(str(lyr.path)).stem  # type: ignore[attr-defined]
        ids[i] = f"mayascan_{i:02d}_{''.join(ch if ch.isalnum() else '_' for ch in stem)}"

    tree = _sub(root, "layer-tree-group")
    _sub(tree, "customproperties")
    order = list(range(len(layers)))[::-1]  # the tree lists the top layer first
    groups = (("Candidates and answer key", [i for i in order if i >= len(rasters)]),
              ("Terrain", [i for i in order if i < len(rasters)]))
    for gname, members in groups:
        if not members:
            continue
        g = _sub(tree, "layer-tree-group", name=gname, checked="Qt::Checked", expanded="1")
        _sub(g, "customproperties")
        for i in members:
            lyr = layers[i]
            src = _rel(lyr.path, run_dir) if isinstance(lyr, _Raster) else lyr.source  # type: ignore[union-attr]
            _sub(g, "layer-tree-layer", id=ids[i], name=lyr.name,  # type: ignore[union-attr]
                 checked="Qt::Checked" if lyr.visible else "Qt::Unchecked",  # type: ignore[union-attr]
                 expanded="0", source=src, providerKey="gdal" if isinstance(lyr, _Raster) else "ogr")
    custom = _sub(tree, "custom-order", enabled="0")
    for i in order:
        _sub(custom, "item", ids[i])

    ext = _extent([r.path for r in rasters])
    canvas = _sub(root, "mapcanvas", name="theMapCanvas", annotationsVisible="1")
    _sub(canvas, "units", "meters")
    if ext:
        e = _sub(canvas, "extent")
        for k, val in zip(("xmin", "ymin", "xmax", "ymax"), ext):
            _sub(e, k, f"{val:.3f}")
    _sub(canvas, "rotation", "0")
    _srs(_sub(canvas, "destinationsrs"), crs, wrap=False)

    proj_layers = _sub(root, "projectlayers")
    for i, lyr in enumerate(layers):
        if isinstance(lyr, _Raster):
            ml = _sub(proj_layers, "maplayer", type="raster", refreshOnNotifyEnabled="0", autoRefreshEnabled="0",
                      hasScaleBasedVisibilityFlag="0", styleCategories="AllStyleCategories")
            _sub(ml, "id", ids[i])
            _sub(ml, "datasource", _rel(lyr.path, run_dir))
            _sub(ml, "layername", lyr.name)
            _srs(ml, lyr.crs)
            _sub(ml, "provider", "gdal")
            pipe = _sub(ml, "pipe")
            _raster_renderer(pipe, lyr)
            _sub(pipe, "brightnesscontrast", brightness="0", contrast="0", gamma="1")
            _sub(pipe, "huesaturation", saturation="0", grayscaleMode="0", colorizeOn="0")
            _sub(pipe, "rasterresampler", maxOversampling="2")
            _sub(ml, "blendMode", "0")
        else:
            ml = _sub(proj_layers, "maplayer", type="vector", geometry=lyr.geometry, wkbType=lyr.geometry,
                      refreshOnNotifyEnabled="0", autoRefreshEnabled="0", hasScaleBasedVisibilityFlag="0",
                      simplifyDrawingHints="0", labelsEnabled="0", styleCategories="AllStyleCategories")
            _sub(ml, "id", ids[i])
            _sub(ml, "datasource", lyr.source)
            _sub(ml, "layername", lyr.name)
            _srs(ml, lyr.crs)
            _sub(ml, "provider", "ogr", encoding="UTF-8")
            _vector_renderer(ml, lyr)
            if lyr.style == "candidates":
                _verdict_editor(ml)
            _sub(ml, "blendMode", "0")
            _sub(ml, "featureBlendMode", "0")

    if ext:
        pvs = _sub(root, "ProjectViewSettings", UseProjectScales="0", rotation="0")
        _sub(pvs, "Scales")
        dve = _sub(pvs, "DefaultViewExtent", xmin=f"{ext[0]:.3f}", ymin=f"{ext[1]:.3f}",
                   xmax=f"{ext[2]:.3f}", ymax=f"{ext[3]:.3f}")
        _srs(dve, crs, wrap=False)

    props = _sub(root, "properties")
    # QGIS ignores <projectCrs> unless this legacy flag is set
    _sub(_sub(props, "SpatialRefSys"), "ProjectionsEnabled", "1", type="int")
    _sub(_sub(props, "Paths"), "Absolute", "false", type="bool")
    ET.indent(root)
    return ET.ElementTree(root)


def build_layer_definition(project: ET.ElementTree, title: str) -> ET.ElementTree:
    """A QGIS layer definition (.qlr) with the project's layers in one group named title.

    Opening a .qgs replaces the open project; dropping a .qlr into one adds the run to it,
    styles included. Relative paths resolve against the .qlr file, as in the project.
    """
    proj = project.getroot()
    qlr = ET.Element("qlr")
    outer = _sub(qlr, "layer-tree-group", name="", checked="Qt::Checked", expanded="1")
    _sub(outer, "customproperties")
    run_group = _sub(outer, "layer-tree-group", name=title, checked="Qt::Checked", expanded="1")
    _sub(run_group, "customproperties")
    tree = proj.find("layer-tree-group")
    assert tree is not None
    for group in tree.findall("layer-tree-group"):
        run_group.append(group)
    maplayers = _sub(qlr, "maplayers")
    layers = proj.find("projectlayers")
    assert layers is not None
    for ml in layers.findall("maplayer"):
        maplayers.append(ml)
    ET.indent(qlr)
    return ET.ElementTree(qlr)


def _write_xml(tree: ET.ElementTree, out: Path, doctype: bytes) -> None:
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(doctype)
        tree.write(fh, encoding="utf-8", xml_declaration=False)
    os.replace(tmp, out)


def write_qgis_project(run_dir: Path, answer_key: Optional[Path] = None, out_path: Optional[Path] = None) -> Path:
    """Write `<run>.qgs` (a project) and `<run>.qlr` (the same layers, to add to an open project).

    Returns the project's path.
    """
    run_dir = Path(run_dir)
    out = Path(out_path) if out_path else project_path(run_dir)
    _write_xml(build_project(run_dir, answer_key), out, b"<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n")
    qlr = build_layer_definition(build_project(run_dir, answer_key), f"MayaScan: {run_dir.name}")
    _write_xml(qlr, out.with_suffix(".qlr"), b"<!DOCTYPE qgis-layer-definition>\n")
    return out


def try_write_qgis_project(run_dir: Path, log: Any, answer_key: Optional[Path] = None) -> Optional[Path]:
    """Write the project at the end of a run; a failure here must not fail the run."""
    try:
        out = write_qgis_project(run_dir, answer_key)
    except Exception as exc:  # noqa: BLE001 - optional output
        log.warning("Could not write the QGIS project: %s", exc)
        return None
    log.info("Wrote QGIS project: %s", out)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mayascan.qgis_project",
                                 description="Write a styled QGIS project into a MayaScan run folder.")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--answer-key", type=Path, default=None,
                    help="Answer key GeoJSON to include (default: ../answer_keys/<run>.geojson if it exists)")
    args = ap.parse_args(argv)
    try:
        out = write_qgis_project(args.run_dir, args.answer_key)
    except (FileNotFoundError, rasterio.errors.RasterioIOError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
