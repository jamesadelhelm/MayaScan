"""MayaScan: find and visualize subtle earthworks in airborne LiDAR."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mayascan")
except PackageNotFoundError:  # running from a source checkout that was not installed
    __version__ = "0.4.0.dev0"
