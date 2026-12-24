"""Tests for app.tournament package import behavior."""

from __future__ import annotations

import importlib
import sys
import warnings

from tests.fixtures.module_state import preserve_modules


def test_app_tournament_import_avoids_unified_elo_deprecation_warning():
    """Importing app.tournament should not warn just for legacy re-exports."""
    with warnings.catch_warnings(record=True) as caught, preserve_modules("app.tournament"):
        warnings.simplefilter("always")
        sys.modules.pop("app.tournament", None)
        importlib.import_module("app.tournament")

    deprecation_warnings = [
        warning for warning in caught
        if issubclass(warning.category, DeprecationWarning)
    ]
    assert not deprecation_warnings
