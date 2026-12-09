"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _pdal_check_passes(request, monkeypatch):
    """CLI tests stub out the PDAL work, so the up-front PDAL check must not stop them on machines without PDAL."""
    if request.node.get_closest_marker("integration") is None and request.node.get_closest_marker("needs_pdal_check") is None:
        monkeypatch.setattr("mayascan.cli.pdal_available", lambda: True)
