"""The MayaScan provider in the Processing toolbox."""
from pathlib import Path

from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon

from .algorithms import FindMoundsInDtm, FindMoundsInPointCloud, FindMoundsInUsArea


class MayaScanProvider(QgsProcessingProvider):
    def loadAlgorithms(self):
        for alg in (FindMoundsInDtm(), FindMoundsInPointCloud(), FindMoundsInUsArea()):
            self.addAlgorithm(alg)

    def id(self):
        return "mayascan"

    def name(self):
        return "MayaScan"

    def longName(self):
        return "MayaScan: find mounds and earthworks in LiDAR"

    def icon(self):
        return QIcon(str(Path(__file__).with_name("icon.svg")))
