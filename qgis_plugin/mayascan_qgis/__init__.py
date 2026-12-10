"""MayaScan for QGIS: run MayaScan from the Processing toolbox and add its styled results to the map."""


def classFactory(iface):  # noqa: N802 - name required by QGIS
    from .plugin import MayaScanPlugin

    return MayaScanPlugin(iface)
