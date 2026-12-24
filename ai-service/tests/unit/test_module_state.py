"""Tests for the helper that undoes re-imports and reloads made by a test."""

from __future__ import annotations

import importlib
import sys

import pytest

from tests.fixtures.module_state import preserve_modules


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A package with one submodule imported and one not imported yet."""
    root = tmp_path / "preserve_example"
    root.mkdir()
    (root / "__init__.py").write_text("class Thing:\n    pass\n")
    (root / "early.py").write_text("")
    (root / "late.py").write_text("")
    monkeypatch.syspath_prepend(tmp_path)
    importlib.import_module("preserve_example.early")
    yield sys.modules["preserve_example"]
    for name in [n for n in sys.modules if n.partition(".")[0] == "preserve_example"]:
        del sys.modules[name]


def test_reimported_package_is_put_back_with_its_submodules(package):
    with preserve_modules("preserve_example"):
        del sys.modules["preserve_example"]
        replacement = importlib.import_module("preserve_example")
        assert not hasattr(replacement, "early")
        importlib.import_module("preserve_example.late")

    assert sys.modules["preserve_example"] is package
    assert package.early is sys.modules["preserve_example.early"]
    assert package.late is sys.modules["preserve_example.late"]


def test_replaced_submodule_is_put_back_on_its_package(package):
    original = package.early
    with preserve_modules("preserve_example.early"):
        del sys.modules["preserve_example.early"]
        assert importlib.import_module("preserve_example.early") is not original

    assert sys.modules["preserve_example.early"] is original
    assert package.early is original


def test_reload_is_undone_when_the_test_fails(package):
    original = package.Thing
    with pytest.raises(AssertionError), preserve_modules("preserve_example"):
        importlib.reload(package)
        assert package.Thing is original

    assert package.Thing is original
