"""Interactive Leaflet HTML report."""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from mayascan.candidate import Candidate
from mayascan.params import Params

# Characters that could end a <script> element or start an HTML comment inside one.
_SCRIPT_UNSAFE = str.maketrans({"<": "\\u003c", ">": "\\u003e", "&": "\\u0026", "\u2028": "\\u2028", "\u2029": "\\u2029"})


def json_for_script(obj: Any) -> str:
    """Serialize obj as JSON that is safe to place inside an inline <script> element."""
    return json.dumps(obj).translate(_SCRIPT_UNSAFE)


def write_html_report(
    out_dir: Path,
    run_name: str,
    input_path: Path,
    candidates: List[Candidate],
    params: Params,
    pos_thresh: float,
    min_density: float,
    validation_results: Optional[Dict[str, Any]] = None,
    attribution: Optional[str] = None,
) -> Path:
    """Write report.html. ``attribution`` credits the terrain data (its licence may require it)."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    if not candidates:
        center_lat, center_lon = 0.0, 0.0
    else:
        center_lat = float(np.mean([c.lat for c in candidates]))
        center_lon = float(np.mean([c.lon for c in candidates]))

    terrain_credit = f" &nbsp;|&nbsp; Terrain data: {html.escape(attribution)}" if attribution else ""
    map_credit = " | Terrain: " + html.escape(attribution).replace("\\", "\\\\").replace("'", "\\'") if attribution else ""
    sorted_c = sorted(candidates, key=lambda c: c.score, reverse=True)
    top = sorted_c[: params.report_top_n]
    n_clusters = len({c.cluster_id for c in candidates if c.cluster_id != -1})
    n_noise = sum(1 for c in candidates if c.cluster_id == -1)
    top_score = float(sorted_c[0].score) if sorted_c else 0.0
    median_score = float(np.median([c.score for c in sorted_c])) if sorted_c else 0.0
    if params.detector == "prominence":
        kpi_label, kpi_value = "Prominence ≥ 1 m", str(sum(1 for c in sorted_c if c.prominence_m >= 1.0))
    else:
        mean_support = float(np.mean([c.consensus_support for c in sorted_c])) if sorted_c else 0.0
        kpi_label, kpi_value = "Mean support", f"{mean_support:.2f}"

    points = []
    for c in sorted_c:
        points.append(
            {
                "cand_id": c.cand_id,
                "score": c.score,
                "density": c.density,
                "peak": c.peak_relief_m,
                "support": c.consensus_support,
                "prominence": c.prominence_m,
                "area": c.area_m2,
                "extent": c.extent,
                "aspect": c.aspect,
                "compactness": c.compactness,
                "solidity": c.solidity,
                "cluster": c.cluster_id,
                "lat": c.lat,
                "lon": c.lon,
                "img": c.img_relpath or "",
                "feature_type": c.feature_type,
            }
        )

    html_path = out_dir / "report.html"
    s_points = json_for_script(points)

    # Serialize known-site data for Leaflet overlay
    known_site_js: List[Dict[str, Any]] = []
    if validation_results:
        for s in validation_results.get("per_site", []):
            known_site_js.append({
                "name": html.escape(str(s["name"])),  # shown in popup HTML
                "lat": s["lat"],
                "lon": s["lon"],
                "hit": s["hit"],
                "matched_rank": s.get("matched_rank"),
                "dist_m": s.get("dist_m"),
            })
    s_known = json_for_script(known_site_js)

    if params.detector == "prominence":
        settings_note = (
            f"detector: <b>prominence</b> &nbsp;|&nbsp; min height: <b>{params.mound_min_prominence_m:.2f} m</b>"
            f" &nbsp;|&nbsp; dome fit: <b>{'off' if params.mound_dome_fit <= 0 else f'{params.mound_dome_fit:g}'}</b>"
            f" &nbsp;|&nbsp; linear fit: <b>{'off' if params.mound_linear_fit <= 0 else f'{params.mound_linear_fit:g}'}</b>"
        )
        rank_note = (
            "<b>Score</b> = height &times; <i>regularity</i>, which orders the list. Regularity (0&ndash;1) is the footprint's"
            " solidity&sup2; &times; how near the top sits to its midline: built mounds, round or linear, have convex"
            " footprints, while knolls, spurs and noise bumps are often lobed or lopsided. Effigy mounds with limbs rank lower."
            if params.mound_shape_ranking else
            "<b>Score</b> = height. Each candidate's footprint <i>regularity</i> (0&ndash;1: solidity&sup2; &times; how near"
            " the top sits to its midline) is listed too; <code>--rank-by-shape</code> ranks by height &times; regularity."
        )
        if params.mound_ridge_demotion or params.mound_steep_demotion:
            rank_note += (
                " Candidates that are humps on a longer ridge (a road or rail embankment, levee or field bank: high"
                " <i>through_ridge</i>), and tops with a face much steeper than the ground around them (bedrock knolls,"
                " boulders, cut edges: high <i>flank_slope</i>), are ranked lower but still listed;"
                " <code>--rank-by-height</code> turns this off."
            )
        if params.mound_likeness_ranking:
            rank_note += (
                " The height is also multiplied by each candidate's <i>likeness</i> of being a mound (0&ndash;1), from a"
                " learned model of its shape (dome or ridge fit, retention, flank slope, regularity, footprint size) and"
                " the terrain within 30&nbsp;m, fitted on the benchmarks' tuning sites; it orders the list and is not a"
                " calibrated probability."
            )
        if params.mound_linear_fit > 0:
            rank_note += (
                " Linear candidates (found only by the ridge fit) count 0.3 of their height, so they are listed after"
                " summits and domes of similar height."
            )
        score_card = f"""<details class='card' style='margin-top:14px'>
  <summary>Score</summary>
  <p class='small' style='margin:10px 0 4px 0'>
    <b>Height (m)</b> = the largest of three heights. <i>Prominence</i>: how far the ground drops from the feature's top
    before it joins higher ground; a mound on level ground scores close to its height, and bluff spurs and ridge
    noses score near zero. <i>Dome height</i>: the height of a round dome fitted above the slope or ridge around it,
    counted only when the dome stands out cleanly from the ground; it finds mounds on hillslopes, where prominence is small.
    <i>Linear height</i>: the height of a straight ridge fitted the same way, for candidates found as linear mounds
    (<i>detected_by</i> = linear), whose crest must end within 70 m so that roads and levees are not taken.
    Candidates are kept when their height reaches the minimum.
  </p>
  <p class='small'>{rank_note}</p>
  <p class='small'>
    Every summit of the DTM is measured. On mapped mounds at 26 US sites this found several times as many
    as the LRM detector at the same number of candidates (see docs/VALIDATION.md).
    Many high-scoring candidates will still be natural knolls, spoil piles, or building pads.
  </p>
</details>"""
    else:
        settings_note = (
            f"pos_relief_threshold: <b>{pos_thresh:.4f} m</b> ({html.escape(params.pos_relief_threshold_spec)}) "
            f"&nbsp;|&nbsp; min_density: <b>{min_density:.4f}</b> ({html.escape(params.min_density_spec)})"
        )
        score_card = f"""<details class='card' style='margin-top:14px'>
  <summary>Score formula</summary>
  <p class='small' style='margin:10px 0 4px 0'>
    <code>Score = density<sup>{params.score_density_exp:g}</sup>
    &times; peak_relief<sup>{params.score_peak_exp:g}</sup>
    &times; extent<sup>{params.score_extent_exp:g}</sup>
    &times; consensus_support<sup>{params.score_consensus_exp:g}</sup>
    &times; prominence<sup>{params.score_prominence_exp:g}</sup>
    &times; compactness<sup>{params.score_compactness_exp:g}</sup>
    &times; solidity<sup>{params.score_solidity_exp:g}</sup>
    &times; area_m2<sup>{params.score_area_exp:g}</sup></code>
  </p>
  <p class='small'>
    Scores are <b>relative within this run only</b> — not calibrated probabilities.
    Exponents are heuristic and have not been formally validated against archaeological ground truth.
    Use scores for triage ordering, not as a measure of archaeological significance.
  </p>
</details>"""

    doc = f"""<!doctype html>
<html><head><meta charset='utf-8'/>
<title>MayaScan Report — {html.escape(run_name)}</title>
<meta name='viewport' content='width=device-width, initial-scale=1'/>
<link rel='stylesheet' href='https://unpkg.com/leaflet@1.9.4/dist/leaflet.css'/>
<script src='https://unpkg.com/leaflet@1.9.4/dist/leaflet.js'></script>

<style>
:root {{
  --ink: #111827;
  --muted: #4b5563;
  --border: #e5e7eb;
  --bg: #f7f8fa;
  --card: #ffffff;
  --accent: #0b63ce;
}}
body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 0; color: var(--ink); background: var(--bg); }}
.wrap {{ max-width: 1240px; margin: 0 auto; padding: 18px; }}
h1 {{ margin: 0 0 8px 0; }}
h2 {{ margin: 16px 0 8px 0; }}
h3 {{ margin: 0 0 8px 0; }}
.small {{ color: var(--muted); }}
#map {{ height: 520px; border: 1px solid var(--border); border-radius: 12px; margin: 14px 0; background: #fff; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
.card {{ border: 1px solid var(--border); border-radius: 12px; padding: 12px; background: var(--card); }}
.hr {{ border-top: 1px solid var(--border); margin: 18px 0; }}
a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
img {{ max-width: 100%; border: 1px solid var(--border); border-radius: 10px; }}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ padding: 8px; border-bottom: 1px solid var(--border); font-size: 14px; }}
th {{ text-align: left; background: #fafafa; position: sticky; top: 0; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: #eef2f7; font-size: 12px; }}
.topnote {{ margin-top: 8px; }}
.kpis {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin-top: 12px; }}
.kpi {{ border: 1px solid var(--border); border-radius: 10px; background: #fff; padding: 10px; }}
.kpi .k {{ display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }}
.kpi .v {{ display: block; font-size: 22px; font-weight: 700; }}
.candidate-card {{ border: 1px solid var(--border); border-radius: 12px; padding: 12px; background: #fff; margin: 0 0 14px 0; }}
.metric-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; margin: 10px 0; }}
.metric-chip {{ border: 1px solid var(--border); border-radius: 10px; padding: 8px; background: #fafafa; }}
.metric-chip .mk {{ display: block; font-size: 11px; color: var(--muted); }}
.metric-chip .mv {{ display: block; font-size: 15px; font-weight: 600; }}
details.card summary {{ cursor: pointer; font-weight: 600; }}

@media (max-width: 1000px) {{
  .grid {{ grid-template-columns: 1fr; }}
  .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .metric-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  #map {{ height: 460px; }}
}}
</style>

</head><body><div class='wrap'>
<h1>MayaScan Report — {html.escape(run_name)}</h1>
<div class='small'>Timestamp: <b>{ts}</b> &nbsp;|&nbsp; Input: <code>{html.escape(input_path.name)}</code>{terrain_credit}</div>
<div style='background:#fef3c7;border:1px solid #d97706;border-radius:6px;padding:10px 14px;margin:10px 0;font-size:0.82em;color:#78350f'>
  <strong>Triage aid — not confirmed sites.</strong>
  Candidates are terrain anomalies ranked by geomorphic metrics. Scores rank candidates; they are not probabilities.
  Archaeological interpretation and field verification are required before any candidate can be treated as a confirmed feature.
  False-positive rates are unknown and may be high in disturbed or karst terrain.
</div>
<div class='topnote small'>
{settings_note} &nbsp;|&nbsp;
KML labels: top <b>{params.kml_label_top_n}</b>
</div>

<div class='kpis'>
  <div class='kpi'><span class='k'>Candidates</span><span class='v'>{len(candidates)}</span></div>
  <div class='kpi'><span class='k'>Clusters</span><span class='v'>{n_clusters}</span></div>
  <div class='kpi'><span class='k'>Noise points</span><span class='v'>{n_noise}</span></div>
  <div class='kpi'><span class='k'>Top score</span><span class='v'>{top_score:.3f}</span></div>
  <div class='kpi'><span class='k'>Median score</span><span class='v'>{median_score:.3f}</span></div>
  <div class='kpi'><span class='k'>{kpi_label}</span><span class='v'>{kpi_value}</span></div>
</div>

<div id='map'></div>

<div class='grid'>
  <details class='card' open>
    <summary>How to triage</summary>
    <ol class='small'>
      <li>Scan the map for clusters and repeated platform-like forms.</li>
      <li>Click markers to review score, shape metrics, and cutout panel.</li>
      <li>Start review from top score, then confirm with LRM and hillshade texture.</li>
      <li>Use GIS exports + report assets for deeper interpretation workflow.</li>
    </ol>
  </details>
  <details class='card'>
    <summary>Files in this run</summary>
    <ul class='small'>
      <li><code>candidates.csv</code>, <code>candidates.geojson</code>, <code>candidates.kml</code></li>
      <li><code>dtm.tif</code>, <code>lrm.tif</code>, <code>mound_density.tif</code></li>
      <li><code>run_params.json</code> (resolved settings + thresholds)</li>
      <li><code>plots/</code> (density, overlay, histograms)</li>
      <li><code>html/img/</code> (candidate cutouts)</li>
    </ul>
  </details>
</div>

{score_card}

<div class='hr'></div>
<h2>Top candidates</h2>
<div class='small'>
  Coordinates: <b>WGS84 (EPSG:4326)</b>.
  Reported positions are each candidate's highest point (mound prominence detector) or region centroid
  (LRM detector); horizontal accuracy is typically <b>±2–5&times; the input resolution</b>.
  Do not use for sub-meter field navigation.
  Click a coordinate link to open in Google Maps.
  Images show LRM + hillshade panels when available.
</div>
<div class='hr'></div>
"""

    if not top:
        doc += """
<div style='background:#fef9c3;border:1px solid #fde047;border-radius:12px;padding:16px 20px;margin:12px 0;'>
  <b>No candidates passed all filters.</b>
  This is usually a parameter issue, not an empty landscape. Try one or more of:
  <ul style='margin:8px 0 0 0;line-height:1.8;'>
    <li>Lower <code>--pos-thresh</code> (e.g. <code>auto:p94</code> or <code>auto:p93</code>)</li>
    <li>Lower <code>--min-density</code> (e.g. <code>auto:p50</code>)</li>
    <li>Lower <code>--min-peak</code> (e.g. <code>0.30</code>)</li>
    <li>Reduce <code>--consensus-min-support</code> to <code>1</code> or pass <code>--no-consensus</code></li>
    <li>Reduce <code>--min-area-m2</code> or <code>--min-extent</code></li>
    <li>Verify the point cloud is ground-classified (consider <code>--try-smrf</code>)</li>
    <li>Check <code>run_params.json</code> for per-stage drop counts to find the tightest filter</li>
  </ul>
</div>
"""

    for rank, c in enumerate(top, start=1):
        gmaps = f"https://www.google.com/maps?q={c.lat:.8f},{c.lon:.8f}"
        img_tag = ""
        if c.img_relpath:
            img_tag = f"<img src='{html.escape(c.img_relpath)}' alt='candidate {c.cand_id} cutout'/>"
        doc += f"""
<div class='candidate-card'>
  <h3>Candidate {c.cand_id} <span class='badge'>rank {rank}</span> — score {c.score:.3f}</h3>
  <div class='metric-grid'>
    <div class='metric-chip'><span class='mk'>density</span><span class='mv'>{c.density:.3f}</span></div>
    <div class='metric-chip'><span class='mk'>peak (m)</span><span class='mv'>{c.peak_relief_m:.2f}</span></div>
    <div class='metric-chip'><span class='mk'>support</span><span class='mv'>{c.consensus_support}</span></div>
    <div class='metric-chip'><span class='mk'>prominence (m)</span><span class='mv'>{c.prominence_m:.2f}</span></div>
    {"" if c.dome_m is None else f"<div class='metric-chip'><span class='mk'>dome (m)</span><span class='mv'>{c.dome_m:.2f}</span></div>"}
    {"" if c.likeness is None else f"<div class='metric-chip'><span class='mk'>likeness</span><span class='mv'>{c.likeness:.2f}</span></div>"}
    {"" if c.flank_slope is None else f"<div class='metric-chip'><span class='mk'>flank slope</span><span class='mv'>{c.flank_slope:.2f}</span></div>"}
    {"" if c.regularity is None else f"<div class='metric-chip'><span class='mk'>regularity</span><span class='mv'>{c.regularity:.2f}</span></div>"}
    <div class='metric-chip'><span class='mk'>area (m²)</span><span class='mv'>{c.area_m2:.0f}</span></div>
    <div class='metric-chip'><span class='mk'>extent</span><span class='mv'>{c.extent:.2f}</span></div>
    <div class='metric-chip'><span class='mk'>aspect</span><span class='mv'>{c.aspect:.2f}</span></div>
    <div class='metric-chip'><span class='mk'>compactness</span><span class='mv'>{c.compactness:.2f}</span></div>
    <div class='metric-chip'><span class='mk'>solidity</span><span class='mv'>{c.solidity:.2f}</span></div>
    <div class='metric-chip'><span class='mk'>cluster</span><span class='mv'>{c.cluster_id}</span></div>
  </div>
  <p class='small'><a href='{gmaps}' target='_blank'>{c.lat:.6f}, {c.lon:.6f}</a></p>
  {img_tag}
</div>
"""

    doc += """
<h2>All candidates</h2>
<details class='card' open>
<summary>Full candidate table (sorted by score)</summary>
<div class='small' style='margin:8px 0 10px 0;'>Map includes all points. Use this table for exhaustive review and exports.</div>
<div style='max-height:520px; overflow:auto;'>
<table>
<thead>
<tr>
<th>rank</th><th>cand_id</th><th>type</th><th>score</th><th>dens</th><th>peak(m)</th><th>support</th><th>prom(m)</th><th>area(m²)</th><th>extent</th><th>aspect</th><th>compact</th><th>solidity</th><th>cluster</th><th>lat</th><th>lon</th>
</tr>
</thead>
<tbody>
"""
    for rank, c in enumerate(sorted_c, start=1):
        gmaps = f"https://www.google.com/maps?q={c.lat:.8f},{c.lon:.8f}"
        doc += (
            "<tr>"
            f"<td>{rank}</td>"
            f"<td>{c.cand_id}</td>"
            f"<td>{'▼ dep' if c.feature_type == 'depression' else '▲ mnd'}</td>"
            f"<td>{c.score:.3f}</td>"
            f"<td>{c.density:.3f}</td>"
            f"<td>{c.peak_relief_m:.2f}</td>"
            f"<td>{c.consensus_support}</td>"
            f"<td>{c.prominence_m:.2f}</td>"
            f"<td>{c.area_m2:.0f}</td>"
            f"<td>{c.extent:.2f}</td>"
            f"<td>{c.aspect:.2f}</td>"
            f"<td>{c.compactness:.2f}</td>"
            f"<td>{c.solidity:.2f}</td>"
            f"<td>{c.cluster_id}</td>"
            f"<td><a href='{gmaps}' target='_blank'>{c.lat:.6f}</a></td>"
            f"<td><a href='{gmaps}' target='_blank'>{c.lon:.6f}</a></td>"
            "</tr>\n"
        )

    doc += f"""
</tbody></table></div></details>

<script>
const points = {s_points};

const map = L.map('map').setView([{center_lat:.8f}, {center_lon:.8f}], 14);
L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
  maxZoom: 19,
  attribution: '&copy; OpenStreetMap contributors | Coordinates: WGS84 (EPSG:4326){map_credit}'
}}).addTo(map);

function radiusFromScore(score) {{
  const r = 4 + Math.min(18, Math.sqrt(Math.max(0, score)) * 3.0);
  return r;
}}

function colorFromCluster(cid) {{
  if (cid === -1) return '#555';
  const palette = ['#b91c1c','#1d4ed8','#047857','#7c3aed','#c2410c','#0f766e','#a21caf','#4338ca'];
  return palette[(cid-1) % palette.length];
}}

const bounds = [];
points.forEach(p => {{
  const r = radiusFromScore(p.score);
  const isDepression = p.feature_type === 'depression';
  const col = isDepression ? '#0369a1' : colorFromCluster(p.cluster);
  const typeLabel = isDepression ? '▼ Depression' : '▲ Mound candidate';
  const gmaps = `https://www.google.com/maps?q=${{p.lat}},${{p.lon}}`;

  let imgHtml = '';
  if (p.img && p.img.length > 0) {{
    imgHtml = `<div style="margin-top:8px"><img src="${{p.img}}" style="max-width:260px; border:1px solid #ddd; border-radius:8px"/></div>`;
  }}

  const popup = `
    <div style="font-size:14px">
      <b>Candidate ${{p.cand_id}}</b> <span style="color:${{col}}">${{typeLabel}}</span><br/>
      score <b>${{p.score.toFixed(3)}}</b> | dens ${{p.density.toFixed(3)}}<br/>
      peak ${{p.peak.toFixed(2)}}m | support ${{p.support}} | prom ${{p.prominence.toFixed(2)}}m | area ${{Math.round(p.area)}} m²<br/>
      extent ${{p.extent.toFixed(2)}} | aspect ${{p.aspect.toFixed(2)}}<br/>
      compactness ${{p.compactness.toFixed(2)}} | solidity ${{p.solidity.toFixed(2)}}<br/>
      cluster ${{p.cluster}}<br/>
      <a href="${{gmaps}}" target="_blank">Open in Google Maps</a>
      ${{imgHtml}}
    </div>
  `;

  const marker = L.circleMarker([p.lat, p.lon], {{
    radius: r,
    color: col,
    weight: isDepression ? 2.5 : 2,
    fillColor: col,
    fillOpacity: isDepression ? 0.35 : 0.55,
    dashArray: isDepression ? '4,3' : null,
  }}).addTo(map);
  marker.bindPopup(popup);
  bounds.push([p.lat, p.lon]);
}});

if (bounds.length > 0) {{
  map.fitBounds(bounds, {{padding:[20,20]}});
}}

// Known-site markers (from --validate-against)
const knownSites = {s_known};
knownSites.forEach(s => {{
  const col = s.hit ? '#16a34a' : '#dc2626';
  const label = s.hit
    ? `<b>${{s.name}}</b><br/>✓ Hit — rank ${{s.matched_rank}}, ${{s.dist_m}}m away`
    : `<b>${{s.name}}</b><br/>✗ Not matched within radius`;
  L.circleMarker([s.lat, s.lon], {{
    radius: 8,
    color: col,
    weight: 2.5,
    fillColor: col,
    fillOpacity: 0.25,
    dashArray: '4,3',
  }}).addTo(map).bindPopup(`<div style="font-size:13px">${{label}}</div>`);
}});
</script>
"""

    # Validation results section
    if validation_results:
        vr = validation_results
        recall_pct = float(vr["recall"]) * 100.0
        chance = vr.get("chance_hit_rate")
        chance_txt = "—" if chance is None else f"{float(chance) * 100.0:.1f}%"
        badge_color = "#16a34a" if recall_pct >= 70 else "#d97706" if recall_pct >= 40 else "#dc2626"
        doc += f"""
<div class='hr'></div>
<h2>Validation results</h2>
<div class='small' style='margin-bottom:10px'>
  Known-site locations loaded from <code>--validate-against</code>.
  A candidate within <b>{vr['match_radius_m']:.0f} m</b> of a site counts as a hit.
  Chance baseline is how often a random point would also count as a hit.
  Green/red dashed circles on the map show hit/miss status.
</div>
<div class='kpis'>
  <div class='kpi'><span class='k'>Known sites</span><span class='v'>{vr['known_sites']}</span></div>
  <div class='kpi'><span class='k'>Hits</span><span class='v' style='color:{badge_color}'>{vr['hits']}</span></div>
  <div class='kpi'><span class='k'>Recall</span><span class='v' style='color:{badge_color}'>{recall_pct:.1f}%</span></div>
  <div class='kpi'><span class='k'>Chance baseline</span><span class='v'>{chance_txt}</span></div>
  <div class='kpi'><span class='k'>Mean hit rank</span><span class='v'>{vr['mean_rank_of_hits'] or '—'}</span></div>
  <div class='kpi'><span class='k'>Median hit rank</span><span class='v'>{vr['median_rank_of_hits'] or '—'}</span></div>
</div>
<div style='margin-top:10px' class='small'>
  Hits in top-10: <b>{vr.get('hits_top_10', 0)}</b> &nbsp;|&nbsp;
  top-25: <b>{vr.get('hits_top_25', 0)}</b> &nbsp;|&nbsp;
  top-50: <b>{vr.get('hits_top_50', 0)}</b> &nbsp;|&nbsp;
  top-100: <b>{vr.get('hits_top_100', 0)}</b>
</div>
<details class='card' style='margin-top:14px'>
  <summary>Per-site match table</summary>
  <div style='max-height:400px;overflow:auto;margin-top:8px'>
  <table>
  <thead><tr><th>site</th><th>hit</th><th>rank</th><th>dist (m)</th><th>score</th><th>lat</th><th>lon</th></tr></thead>
  <tbody>
"""
        for s in vr.get("per_site", []):
            hit_str = "✓" if s["hit"] else "✗"
            hit_color = "#16a34a" if s["hit"] else "#dc2626"
            doc += (
                f"<tr>"
                f"<td>{html.escape(str(s['name']))}</td>"
                f"<td style='color:{hit_color};font-weight:600'>{hit_str}</td>"
                f"<td>{s['matched_rank'] or '—'}</td>"
                f"<td>{s['dist_m'] if s['dist_m'] is not None else '—'}</td>"
                f"<td>{s['matched_score'] or '—'}</td>"
                f"<td>{s['lat']:.6f}</td>"
                f"<td>{s['lon']:.6f}</td>"
                f"</tr>\n"
            )
        doc += "</tbody></table></div></details>\n"

    doc += "\n</div></body></html>\n"
    html_path.write_text(doc, encoding="utf-8")
    return html_path

