"""Processing algorithms: find mounds in a DTM, a point cloud or a downloaded area, then add the styled run."""
from __future__ import annotations

import subprocess
from collections import deque
from pathlib import Path

from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsLayerDefinition,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingOutputFolder,
    QgsProcessingOutputNumber,
    QgsProcessingOutputVectorLayer,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterExtent,
    QgsProcessingParameterFile,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterString,
)
from qgis.PyQt.QtCore import QCoreApplication

from .command import RunOutputs, Settings, build_command, find_executable, progress, run_name


def _enum(new_path, old_owner, old_name):
    """A Qgis 3.36+/4 enum value, or the older class constant on QGIS before it."""
    obj = Qgis
    try:
        for part in new_path.split("."):
            obj = getattr(obj, part)
        return obj
    except AttributeError:
        return getattr(old_owner, old_name)


DOUBLE = _enum("ProcessingNumberParameterType.Double", QgsProcessingParameterNumber, "Double")
FOLDER = _enum("ProcessingFileParameterBehavior.Folder", QgsProcessingParameterFile, "Folder")
FILE = _enum("ProcessingFileParameterBehavior.File", QgsProcessingParameterFile, "File")
ADVANCED = _enum("ProcessingParameterFlag.Advanced", QgsProcessingParameterDefinition, "FlagAdvanced")
DEFAULT_RUNS_DIR = str(Path.home() / "MayaScan" / "runs")


def tr(text):
    return QCoreApplication.translate("MayaScan", text)


class _FindMounds(QgsProcessingAlgorithm):
    """Common parameters, running the command, and adding the result to the project."""

    def group(self):
        return tr("Find mounds")

    def groupId(self):
        return "find_mounds"

    def createInstance(self):
        return type(self)()

    def _add_input(self):
        raise NotImplementedError

    def initAlgorithm(self, config=None):
        self._add_input()
        self.addParameter(QgsProcessingParameterString("NAME", tr("Run name (blank: from the input and the time)"),
                                                       defaultValue="", optional=True))
        self.addParameter(QgsProcessingParameterFile("RUNS_DIR", tr("Folder for runs"), behavior=FOLDER,
                                                     defaultValue=DEFAULT_RUNS_DIR))
        self.addParameter(QgsProcessingParameterNumber("MIN_HEIGHT", tr("Smallest mound height to report (m)"),
                                                       type=DOUBLE, defaultValue=0.3, minValue=0.05))
        self.addParameter(QgsProcessingParameterBoolean("LOAD", tr("Add the styled run to this project"),
                                                        defaultValue=True))
        advanced = [
            QgsProcessingParameterNumber("DOME_FIT", tr("Dome fit for mounds on slopes (0 turns it off)"),
                                         type=DOUBLE, defaultValue=6.0, minValue=0.0),
            QgsProcessingParameterNumber("MIN_RETENTION",
                                         tr("Rough ground: drop bumps keeping less than this share of their relief"),
                                         type=DOUBLE, defaultValue=0.0, minValue=0.0, maxValue=1.0),
            QgsProcessingParameterBoolean("RANK_BY_SHAPE", tr("Rank by height × footprint regularity (experimental)"),
                                          defaultValue=False),
            QgsProcessingParameterBoolean("RANK_BY_HEIGHT",
                                          tr("Rank by height alone (no ridge, steep-face or mound-likeness factors)"),
                                          defaultValue=False),
            QgsProcessingParameterBoolean("HTML", tr("Also write the HTML report"), defaultValue=False),
            QgsProcessingParameterFile("EXE", tr("mayascan command (blank: find it)"), behavior=FILE,
                                       optional=True, fileFilter="All files (*)"),  # the command has no extension
        ]
        for p in advanced:
            p.setFlags(p.flags() | ADVANCED)
            self.addParameter(p)
        self.addOutput(QgsProcessingOutputFolder("RUN_FOLDER", tr("Run folder")))
        self.addOutput(QgsProcessingOutputVectorLayer("CANDIDATES", tr("Candidates")))
        self.addOutput(QgsProcessingOutputVectorLayer("FOOTPRINTS", tr("Candidate footprints")))
        self.addOutput(QgsProcessingOutputNumber("COUNT", tr("Number of candidates")))

    def _source(self, parameters, context):
        """(kwargs for build_command, a name stem)."""
        raise NotImplementedError

    def processAlgorithm(self, parameters, context, feedback):
        exe = find_executable(self.parameterAsFile(parameters, "EXE", context) or None)
        if not exe:
            raise QgsProcessingException(tr(
                "The mayascan command was not found. Install MayaScan (pip install mayascan, or the conda "
                "environment in its README), then give the command's full path under Advanced parameters "
                "or in the MAYASCAN_EXE environment variable."))
        source, stem = self._source(parameters, context)
        name = run_name(self.parameterAsString(parameters, "NAME", context), stem)
        runs_dir = self.parameterAsFile(parameters, "RUNS_DIR", context) or DEFAULT_RUNS_DIR
        Path(runs_dir).mkdir(parents=True, exist_ok=True)
        settings = Settings(
            min_height_m=self.parameterAsDouble(parameters, "MIN_HEIGHT", context),
            dome_fit=self.parameterAsDouble(parameters, "DOME_FIT", context),
            min_retention=self.parameterAsDouble(parameters, "MIN_RETENTION", context),
            rank_by_shape=self.parameterAsBool(parameters, "RANK_BY_SHAPE", context),
            rank_by_height=self.parameterAsBool(parameters, "RANK_BY_HEIGHT", context),
            html_report=self.parameterAsBool(parameters, "HTML", context),
        )
        cmd = build_command(exe, name, runs_dir, settings, **source)
        feedback.pushCommandInfo(" ".join(f'"{c}"' if " " in c else c for c in cmd))

        tail = deque(maxlen=15)
        done = 0.0
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                encoding="utf-8", errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            tail.append(line)
            feedback.pushConsoleInfo(line)
            done = progress(line, done)
            feedback.setProgress(done)
            if feedback.isCanceled():
                proc.terminate()
                proc.wait(timeout=30)
                raise QgsProcessingException(tr("Canceled."))
        if proc.wait() != 0:
            raise QgsProcessingException(tr("mayascan stopped with an error:") + "\n" + "\n".join(tail))

        out = RunOutputs(Path(runs_dir) / name)
        self._load = self.parameterAsBool(parameters, "LOAD", context) and out.layer_definition.is_file()
        self._qlr = str(out.layer_definition)
        feedback.setProgress(100)
        return {"RUN_FOLDER": str(out.run_dir), "CANDIDATES": out.candidates, "FOOTPRINTS": out.footprints,
                "COUNT": out.candidate_count()}

    def postProcessAlgorithm(self, context, feedback):
        if getattr(self, "_load", False):
            project = context.project()
            ok, err = QgsLayerDefinition.loadLayerDefinition(self._qlr, project, project.layerTreeRoot())
            if not ok:
                feedback.reportError(tr("Could not add the run's layers: ") + err)
        return {}

    def helpUrl(self):
        return "https://github.com/jamesadelhelm/MayaScan#readme"


class FindMoundsInDtm(_FindMounds):
    def name(self):
        return "find_mounds_dtm"

    def displayName(self):
        return tr("Find mounds in a DTM raster")

    def shortHelpString(self):
        return tr(
            "Finds raised features (mounds, platforms) in a bare-earth elevation raster and ranks them by height and likeness of being a mound. "
            "The raster must be a file (GeoTIFF, VRT, Imagine, ASCII grid); it is resampled to 1 m. "
            "Adds terrain views (local relief, hillshades, sky-view factor, openness) and the candidates, styled, "
            "to the project. Candidates are terrain anomalies for a person to review, not confirmed sites.")

    def _add_input(self):
        self.addParameter(QgsProcessingParameterRasterLayer("INPUT", tr("Bare-earth DTM")))

    def _source(self, parameters, context):
        layer = self.parameterAsRasterLayer(parameters, "INPUT", context)
        if layer is None:
            raise QgsProcessingException(tr("No DTM layer given."))
        path = layer.source().split("|")[0]
        if layer.providerType() != "gdal" or not Path(path).exists():
            raise QgsProcessingException(tr("The DTM must be a raster file on disk (GeoTIFF, VRT, …)."))
        crs = layer.crs().authid() if layer.crs().isValid() and layer.crs().authid() else None
        return {"input_path": path, "input_crs": crs}, Path(path).stem


class FindMoundsInPointCloud(_FindMounds):
    def name(self):
        return "find_mounds_point_cloud"

    def displayName(self):
        return tr("Find mounds in a point cloud (LAZ/LAS)")

    def shortHelpString(self):
        return tr(
            "Builds a 1 m ground model from a LAZ/LAS file, or a folder of tiles, using its ground class, then "
            "finds and ranks mounds as for a DTM. Needs PDAL, which MayaScan's conda environment installs. "
            "Feet and degrees are converted to metres. A file without a ground class is gridded from all its "
            "points; tick SMRF to classify its ground first. On files that have a ground class, SMRF did worse "
            "than the provider's.")

    def _add_input(self):
        self.addParameter(QgsProcessingParameterFile("INPUT", tr("LAZ/LAS file"), behavior=FILE,
                                                     fileFilter="Point clouds (*.laz *.las *.LAZ *.LAS)"))
        self.addParameter(QgsProcessingParameterBoolean(
            "TRY_SMRF", tr("Classify ground with SMRF (only for files without a ground class)"), defaultValue=False))

    def _source(self, parameters, context):
        path = self.parameterAsFile(parameters, "INPUT", context)
        if not path or not Path(path).exists():
            raise QgsProcessingException(tr("Point cloud file not found."))
        return {"input_path": path, "try_smrf": self.parameterAsBool(parameters, "TRY_SMRF", context)}, Path(path).stem


class FindMoundsInUsArea(_FindMounds):
    def name(self):
        return "find_mounds_usgs_3dep"

    def displayName(self):
        return tr("Find mounds in an area (USGS 3DEP, AHN, France, Scotland, Wales, Norway)")

    def shortHelpString(self):
        return tr(
            "Downloads free LiDAR for the extent and finds mounds: USGS 3DEP ground points in the United States "
            "(built into a 1 m ground model), the AHN DTM in the Netherlands (CC0), IGN's LiDAR HD DTM in France "
            "(Licence Ouverte 2.0), the public-sector LiDAR DTMs in Scotland and Wales (Open Government "
            "Licence v3.0) and Kartverket's 1 m DTM in Norway (CC BY 4.0); attribution required. Areas over 10 km² are processed in overlapping tiles; raise the "
            "limit to allow them. Downloads are cached.")

    def _add_input(self):
        self.addParameter(QgsProcessingParameterExtent("EXTENT", tr("Area")))
        self.addParameter(QgsProcessingParameterNumber("MAX_AREA_KM2", tr("Largest area to download (km²)"),
                                                       type=DOUBLE, defaultValue=10.0, minValue=0.01))

    def _source(self, parameters, context):
        rect = self.parameterAsExtent(parameters, "EXTENT", context, QgsCoordinateReferenceSystem("EPSG:4326"))
        if rect.isEmpty():
            raise QgsProcessingException(tr("The area is empty."))
        bbox = (rect.xMinimum(), rect.yMinimum(), rect.xMaximum(), rect.yMaximum())
        return {"bbox": bbox, "max_area_km2": self.parameterAsDouble(parameters, "MAX_AREA_KM2", context)}, "usgs_area"
