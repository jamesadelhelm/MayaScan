"""Run MayaScan from the QGIS plugin in a real, headless QGIS and check what it adds.

Run with QGIS's own Python (QT_QPA_PLATFORM=offscreen), with the mayascan command installed elsewhere:

    python scripts/check_qgis.py INPUT RUNS_DIR [--exe PATH]

INPUT is a DTM raster or a LAZ/LAS file. The script runs the matching algorithm with the run loaded into the
project, then opens the run's .qgs project and .qlr layer definition on their own, and exits non-zero if any
layer is invalid or the candidates are missing. CI runs it on the bundled sample tile.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("--exe", help="mayascan command (default: found like the plugin finds it)")
    ap.add_argument("--name", default="qgis_check")
    args = ap.parse_args()

    from qgis.core import (
        Qgis,
        QgsApplication,
        QgsLayerDefinition,
        QgsProcessingFeedback,
        QgsProject,
    )

    app = QgsApplication([], False)
    app.initQgis()
    prefix = Path(QgsApplication.prefixPath())
    for plugins in (prefix / "python" / "plugins", prefix.parent / "share" / "qgis" / "python" / "plugins",
                    Path(QgsApplication.pkgDataPath()) / "python" / "plugins"):
        if plugins.is_dir():
            sys.path.append(str(plugins))
    from processing.core.Processing import Processing

    Processing.initialize()
    import processing

    sys.path.insert(0, str(ROOT / "qgis_plugin"))
    import mayascan_qgis

    plugin = mayascan_qgis.classFactory(None)
    plugin.initProcessing()
    print(f"QGIS {Qgis.version()}")

    raster = args.input.suffix.lower() in (".tif", ".tiff", ".vrt", ".img", ".asc")
    alg = "mayascan:find_mounds_dtm" if raster else "mayascan:find_mounds_point_cloud"
    params = {"INPUT": str(args.input), "NAME": args.name, "RUNS_DIR": str(args.runs_dir), "LOAD": True}
    if args.exe:
        params["EXE"] = args.exe

    class Feedback(QgsProcessingFeedback):
        def reportError(self, error, fatalError=False):  # noqa: N802 (QGIS API)
            print("error:", error)
            super().reportError(error, fatalError)

    feedback = Feedback()
    result = processing.run(alg, params, feedback=feedback)
    failures = []
    if feedback.progress() < 99:
        failures.append(f"progress stopped at {feedback.progress():.0f}%")

    def check_project(where: str, project: QgsProject) -> None:
        layers = list(project.mapLayers().values())
        bad = [lyr.name() for lyr in layers if not lyr.isValid()]
        cands = [lyr for lyr in layers if lyr.name() == "Candidates"]
        count = cands[0].featureCount() if cands else 0
        print(f"{where}: {len(layers)} layers, invalid {bad}, {count} candidates, CRS {project.crs().authid()}")
        if bad:
            failures.append(f"{where}: invalid layers {bad}")
        if not count:
            failures.append(f"{where}: no candidates layer or no candidates")

    check_project("plugin run", QgsProject.instance())

    run_dir = Path(result["RUN_FOLDER"])
    qgs = next(run_dir.glob("*.qgs"), None)
    qlr = next(run_dir.glob("*.qlr"), None)
    for path, kind in ((qgs, ".qgs"), (qlr, ".qlr")):
        if path is None:
            failures.append(f"the run wrote no {kind}")
    if qgs:
        project = QgsProject.instance()
        project.clear()
        if not project.read(str(qgs)):
            failures.append(f"could not read {qgs.name}")
        check_project(qgs.name, project)
        if not project.crs().isValid():
            failures.append(f"{qgs.name}: project CRS not set")
    if qlr:
        project = QgsProject.instance()
        project.clear()
        ok, err = QgsLayerDefinition.loadLayerDefinition(str(qlr), project, project.layerTreeRoot())
        if not ok:
            failures.append(f"could not load {qlr.name}: {err}")
        check_project(qlr.name, project)

    for f in failures:
        print("FAIL:", f)
    sys.stdout.flush()
    os._exit(1 if failures else 0)  # QGIS can crash on interpreter shutdown; the result is already printed


if __name__ == "__main__":
    sys.exit(main())
