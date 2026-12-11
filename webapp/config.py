"""Paths used by the app."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "maya_scan.py"
LOGO_PATH = REPO_ROOT / "assets" / "mayascan_logo.svg"

# Input sources offered in the sidebar.
MODE_UPLOAD = "Upload a LAZ/LAS or DTM file"
MODE_LOCAL = "Use local path"
MODE_3DEP = "Area by bounding box (US, Netherlands, France, Scotland, Wales, Norway)"
SOURCE_MODES = [MODE_UPLOAD, MODE_LOCAL, MODE_3DEP]
DEMO_BBOX = "-91.192,43.088,-91.177,43.097"  # Effigy Mounds National Monument, Iowa
MAX_3DEP_AREA_KM2 = 50.0  # boxes over 10 km² run as tiled surveys (about 20 s per km²)
