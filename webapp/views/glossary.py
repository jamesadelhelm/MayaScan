"""Glossary tab."""
from __future__ import annotations

import streamlit as st


def render_glossary() -> None:
    st.markdown("### Glossary (plain-English)")
    st.markdown(
        """
**DTM (Digital Terrain Model)**  
A “bare earth” elevation raster derived from the point cloud.  
Units: meters above datum.

**LRM (Local Relief Model)**  
A terrain-enhancement layer that highlights subtle bumps/edges by subtracting a smoothed terrain from a less-smoothed terrain.

**Relief threshold**  
How strong a bump must be in the LRM to become a candidate region.  
`auto:p96` means “use the 96th percentile of positive relief values” for that tile.

**Candidate region**  
A connected patch of pixels above threshold (after cleanup and region-slope q75 filtering).

**Neighborhood density**  
A smoothed “how many candidates are nearby” signal. Helps emphasize settlement-like zones and suppress isolated noise.
Unitless (normalized 0-1).

**Extent (bbox fill, 0–1)**  
How filled-in a region is: area / bounding-box-area.  
Higher = more coherent; lower often = thin/noisy ridges.
Unitless.

**Compactness (0–1)**  
Defined as `4*pi*Area / Perimeter^2`.  
Lower values are more line-like and often correspond to drainage/ridge artifacts.
Unitless.

**Solidity (0–1)**  
Defined as `Area / ConvexHullArea`.  
Lower values indicate fragmented/irregular shapes; higher values are more solid footprints.
Unitless.

**Local prominence (m)**  
Region mean relief minus mean relief of a surrounding ring.  
Higher values indicate stand-out terrain features against local background.

**Edge buffer (m)**  
Excludes regions near raster boundaries to reduce tile-cut artifacts.

**Spacing de-dup (m)**  
Keeps the highest-scoring candidate within a local radius to reduce duplicate nearby points.

**Elongation (aspect ratio, ≥1)**  
How stretched a region is.  
High values are long/skinny shapes (often ridges/edges/artifacts).
Unitless.

**Score**  
Multiplicative ranking function using density/relief/shape terms.  
Higher score means stronger priority for review. It is **not** a calibrated probability of archaeology.
Formula (current): `density^a * peak^b * extent^c * prominence^d * compactness^e * solidity^f * area^g`.

**DBSCAN clustering**  
Groups candidates into clusters based on distance in meters (useful for settlement patterns).

**Scientific presets (Strict / Balanced / Exploratory)**  
Reproducible parameter profiles to trade precision vs recall before manual tuning.

**Preset comparison run**  
Runs multiple presets on the same input tile and reports side-by-side metric deltas.
"""
    )
