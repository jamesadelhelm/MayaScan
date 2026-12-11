"""Embedded map and report HTML."""
from __future__ import annotations

import base64
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from mayascan.html_report import json_for_script
from webapp.runs import read_text_safely


@st.cache_data(show_spinner=False)
def inline_report_images_and_basemap(report_html_path_str: str, run_dir_str: str, report_mtime_ns: int) -> str:
    """
    1) Inline html/img/*.png as data URIs so embedded report shows images.
    2) Add Street/Satellite basemap toggle to the Leaflet map in report.html (if applicable).
    """
    # report_mtime_ns is included for cache invalidation when report.html changes
    _ = report_mtime_ns
    report_html_path = Path(report_html_path_str)
    run_dir = Path(run_dir_str)
    html = read_text_safely(report_html_path)
    if not html.strip():
        return ""

    # Inline local PNGs
    pattern = re.compile(r"""src=(['"])(html/img/[^'"]+)\1""", re.IGNORECASE)

    def repl(match):
        rel = match.group(2)
        img_path = run_dir / rel
        if not img_path.exists():
            return match.group(0)
        try:
            b = img_path.read_bytes()
            b64 = base64.b64encode(b).decode("ascii")
            return f'''src="data:image/png;base64,{b64}"'''
        except Exception:
            return match.group(0)

    html2 = pattern.sub(repl, html)

    # Make embedded map taller
    html2 = html2.replace("#map { height: 520px;", "#map { height: 680px;")

    # Replace the single OSM layer with a Street/Satellite basemap control (best-effort)
    tilelayer_re = re.compile(
        r"""L\.tileLayer\(\s*['"]https://\{s\}\.tile\.openstreetmap\.org/\{z\}/\{x\}/\{y\}\.png['"]\s*,\s*\{.*?\}\s*\)\.addTo\(map\);""",
        re.DOTALL,
    )

    replacement = """
// Basemaps
const street = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 19,
  attribution: '&copy; OpenStreetMap contributors'
});

const satellite = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  { maxZoom: 19, attribution: 'Tiles &copy; Esri' }
);

// Default basemap
street.addTo(map);

// Layer control
L.control.layers(
  { "Street": street, "Satellite": satellite },
  {},
  { collapsed: true, position: 'topright' }
).addTo(map);
""".strip()

    if tilelayer_re.search(html2):
        html2 = tilelayer_re.sub(replacement, html2)

    # Align report-tab map framing with Results map tab:
    # fit all candidates with adaptive padding/zoom, plus single-point fallback.
    fit_bounds_re = re.compile(
        r"""if\s*\(\s*bounds\.length\s*>\s*0\s*\)\s*\{\s*map\.fitBounds\(\s*bounds\s*,\s*\{\s*padding\s*:\s*\[[^\]]+\]\s*\}\s*\)\s*;\s*\}""",
        re.DOTALL,
    )

    fit_bounds_replacement = """
if (bounds.length > 1) {
  const latLngBounds = L.latLngBounds(bounds);
  const lats = bounds.map(b => Number(b[0]));
  const lons = bounds.map(b => Number(b[1]));
  const minLat = Math.min(...lats);
  const maxLat = Math.max(...lats);
  const minLon = Math.min(...lons);
  const maxLon = Math.max(...lons);
  const meanLatRad = ((minLat + maxLat) / 2.0) * Math.PI / 180.0;

  // Approximate bbox perimeter in kilometers to tune initial zoom/padding.
  const latKm = Math.abs(maxLat - minLat) * 111.32;
  const lonKm = Math.abs(maxLon - minLon) * 111.32 * Math.max(0.1, Math.cos(meanLatRad));
  const perimeterKm = 2.0 * (latKm + lonKm);

  let padFrac = 0.04;
  let maxZoom = 15;
  if (perimeterKm >= 150) {
    padFrac = 0.12;
    maxZoom = 11;
  } else if (perimeterKm >= 80) {
    padFrac = 0.09;
    maxZoom = 12;
  } else if (perimeterKm >= 35) {
    padFrac = 0.07;
    maxZoom = 13;
  } else if (perimeterKm >= 15) {
    padFrac = 0.05;
    maxZoom = 14;
  } else if (perimeterKm >= 6) {
    padFrac = 0.04;
    maxZoom = 15;
  } else if (perimeterKm >= 2) {
    padFrac = 0.03;
    maxZoom = 16;
  } else {
    padFrac = 0.02;
    maxZoom = 17;
  }

  map.fitBounds(latLngBounds.pad(padFrac), { padding: [12, 12], maxZoom: maxZoom });
} else if (bounds.length === 1) {
  // Single-point runs should still open with context around the candidate.
  map.setView(bounds[0], 16);
}
""".strip()

    if fit_bounds_re.search(html2):
        html2 = fit_bounds_re.sub(fit_bounds_replacement, html2)

    return html2


def leaflet_map_html(df: pd.DataFrame) -> str:
    """
    A reliable, no-API-key map:
    - Street + Satellite basemap toggle
    - Fits to all candidate points
    - Click a point to see key metrics
    """
    # Keep only what we need (prevents gigantic HTML)
    cols = [c for c in ["cand_id", "score", "relief_m", "likeness", "flank_slope", "regularity", "through_ridge", "peak_relief_m", "consensus_support", "prominence_m", "area_m2", "extent", "aspect", "compactness", "solidity", "cluster_id", "analyst_label", "lat", "lon"] if c in df.columns]
    pts = df[cols].copy()
    has_analyst_label = "analyst_label" in pts.columns

    # Ensure numeric for JS formatting
    for c in ["score", "relief_m", "likeness", "flank_slope", "regularity", "through_ridge", "peak_relief_m", "consensus_support", "prominence_m", "area_m2", "extent", "aspect", "compactness", "solidity", "lat", "lon"]:
        if c in pts.columns:
            pts[c] = pd.to_numeric(pts[c], errors="coerce")

    pts = pts.dropna(subset=["lat", "lon"]).to_dict(orient="records")
    data_json = json_for_script(pts)

    return f"""
<div id="map" style="height:720px; border-radius:12px; overflow:hidden;"></div>

<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

<script>
const data = {data_json};

const map = L.map('map', {{
  zoomControl: true
}});

const street = L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
  maxZoom: 19,
  attribution: '&copy; OpenStreetMap contributors'
}});

const satellite = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{
    maxZoom: 19,
    attribution: 'Tiles &copy; Esri'
  }}
);

street.addTo(map);
L.control.layers({{ "Street": street, "Satellite": satellite }}, {{}}, {{ collapsed: true, position: 'topright' }}).addTo(map);

const bounds = [];
const clusterCounts = {{}};
const palette = [
  "#c0392b", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e",
  "#17becf", "#8c564b", "#e377c2", "#bcbd22", "#7f7f7f"
];

function fmt(v, digits=3) {{
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toFixed(digits);
}}

function clusterColor(cid) {{
  if (cid === -1) return "#666";
  const idx = Math.abs(cid - 1) % palette.length;
  return palette[idx];
}}

data.forEach(p => {{
  const lat = Number(p.lat);
  const lon = Number(p.lon);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;

  const cid = (p.cluster_id === null || p.cluster_id === undefined) ? -1 : Number(p.cluster_id);
  const color = clusterColor(cid);
  clusterCounts[cid] = (clusterCounts[cid] || 0) + 1;

  const marker = L.circleMarker([lat, lon], {{
    radius: 6,
    color: color,
    weight: 2,
    fillOpacity: 0.7
  }});

    const popup = `
      <b>Candidate ${"{p.cand_id}"}</b><br/>
      Score: ${"{fmt(p.score, 3)}"}<br/>
      ${"{p.relief_m == null ? '' : `Height (m): ${fmt(p.relief_m, 2)}<br/>${p.likeness == null ? '' : `Likeness of a mound: ${fmt(p.likeness, 2)}<br/>`}${p.flank_slope == null ? '' : `Flank slope: ${fmt(p.flank_slope, 2)}${p.flank_slope > 0.4 ? ' (rock or cut edge?)' : ''}<br/>`}Regularity: ${fmt(p.regularity, 2)}<br/>${p.through_ridge == null ? '' : `Ridge through it: ${fmt(p.through_ridge, 2)}${p.through_ridge > 0.5 ? ' (road or bank?)' : ''}<br/>`}`}"}
      Peak relief (m): ${"{fmt(p.peak_relief_m, 2)}"}<br/>
      Consensus support: ${"{fmt(p.consensus_support, 0)}"}<br/>
      Prominence (m): ${"{fmt(p.prominence_m, 2)}"}<br/>
      Area (m²): ${"{fmt(p.area_m2, 1)}"}<br/>
      Extent: ${"{fmt(p.extent, 3)}"}<br/>
      Compactness: ${"{fmt(p.compactness, 3)}"}<br/>
      Solidity: ${"{fmt(p.solidity, 3)}"}<br/>
      Elongation: ${"{fmt(p.aspect, 2)}"}<br/>
      Cluster: ${"{cid}"}<br/>
      {"Analyst label: ${p.analyst_label ?? 'unknown'}" if has_analyst_label else ""}
    `;

  marker.bindPopup(popup);
  marker.addTo(map);
  bounds.push([lat, lon]);
}});

if (Object.keys(clusterCounts).length > 0) {{
  const legend = L.control({{ position: "bottomright" }});
  legend.onAdd = function() {{
    const div = L.DomUtil.create("div");
    div.style.background = "rgba(255,255,255,0.92)";
    div.style.padding = "8px 10px";
    div.style.border = "1px solid #ddd";
    div.style.borderRadius = "8px";
    div.style.boxShadow = "0 1px 4px rgba(0,0,0,0.15)";
    div.style.fontSize = "12px";
    div.style.lineHeight = "1.3";
    div.style.maxHeight = "180px";
    div.style.overflowY = "auto";

    const ids = Object.keys(clusterCounts)
      .map(v => Number(v))
      .sort((a, b) => (a === -1 ? -999 : a) - (b === -1 ? -999 : b));

    let rows = '<div style="font-weight:600; margin-bottom:6px;">Clusters</div>';
    ids.forEach(cid => {{
      const color = clusterColor(cid);
      const label = (cid === -1) ? "Noise (-1)" : "Cluster " + cid;
      const count = clusterCounts[cid] || 0;
      rows += '<div style="display:flex; align-items:center; margin:2px 0;">'
        + '<span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:' + color + '; margin-right:8px;"></span>'
        + '<span>' + label + " (" + count + ")" + "</span>"
        + "</div>";
    }});

    div.innerHTML = rows;
    return div;
  }};
  legend.addTo(map);
}}

if (bounds.length > 1) {{
  const latLngBounds = L.latLngBounds(bounds);
  const lats = bounds.map(b => Number(b[0]));
  const lons = bounds.map(b => Number(b[1]));
  const minLat = Math.min(...lats);
  const maxLat = Math.max(...lats);
  const minLon = Math.min(...lons);
  const maxLon = Math.max(...lons);
  const meanLatRad = ((minLat + maxLat) / 2.0) * Math.PI / 180.0;

  // Approximate bbox perimeter in kilometers to tune initial zoom/padding.
  const latKm = Math.abs(maxLat - minLat) * 111.32;
  const lonKm = Math.abs(maxLon - minLon) * 111.32 * Math.max(0.1, Math.cos(meanLatRad));
  const perimeterKm = 2.0 * (latKm + lonKm);

  let padFrac = 0.04;
  let maxZoom = 15;
  if (perimeterKm >= 150) {{
    padFrac = 0.12;
    maxZoom = 11;
  }} else if (perimeterKm >= 80) {{
    padFrac = 0.09;
    maxZoom = 12;
  }} else if (perimeterKm >= 35) {{
    padFrac = 0.07;
    maxZoom = 13;
  }} else if (perimeterKm >= 15) {{
    padFrac = 0.05;
    maxZoom = 14;
  }} else if (perimeterKm >= 6) {{
    padFrac = 0.04;
    maxZoom = 15;
  }} else if (perimeterKm >= 2) {{
    padFrac = 0.03;
    maxZoom = 16;
  }} else {{
    padFrac = 0.02;
    maxZoom = 17;
  }}

  map.fitBounds(latLngBounds.pad(padFrac), {{ padding: [12, 12], maxZoom: maxZoom }});
}} else if (bounds.length === 1) {{
  // Single-point runs should still open with context around the candidate.
  map.setView(bounds[0], 16);
}} else {{
  map.setView([17.0, -89.0], 10);
}}
</script>
"""

