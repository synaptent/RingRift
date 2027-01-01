"""Regression tests for mapping validation and atomic writes in app.utils.yaml_utils."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
import yaml

from app.utils.yaml_utils import (
    YAMLLoadError,
    dump_yaml,
    load_yaml,
    load_yaml_with_defaults,
    safe_load_yaml,
)


def test_load_yaml_rejects_non_mapping_document(tmp_path: Path) -> None:
    """load_yaml() must raise YAMLLoadError for top-level lists or scalars."""
    list_file = tmp_path / "list.yaml"
    list_file.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(YAMLLoadError, match="mapping"):
        load_yaml(list_file)

    scalar_file = tmp_path / "scalar.yaml"
    scalar_file.write_text("just-a-string\n", encoding="utf-8")

    with pytest.raises(YAMLLoadError, match="mapping"):
        load_yaml(scalar_file)


def test_safe_load_yaml_returns_default_for_non_mapping_document(tmp_path: Path) -> None:
    """safe_load_yaml() must return default instead of leaking a list/scalar."""
    list_file = tmp_path / "list.yaml"
    list_file.write_text("- a\n- b\n", encoding="utf-8")

    assert safe_load_yaml(list_file, default={"ok": True}, log_errors=False) == {"ok": True}


def test_load_yaml_with_defaults_raises_yaml_load_error_for_non_mapping(tmp_path: Path) -> None:
    """load_yaml_with_defaults() must raise YAMLLoadError, not AttributeError/ValueError."""
    list_file = tmp_path / "list.yaml"
    list_file.write_text("- a\n- b\n", encoding="utf-8")

    with pytest.raises(YAMLLoadError):
        load_yaml_with_defaults(list_file, {"key": "default"}, merge_nested=True)
    with pytest.raises(YAMLLoadError):
        load_yaml_with_defaults(list_file, {"key": "default"}, merge_nested=False)


def test_dump_yaml_preserves_existing_file_on_serialization_error(tmp_path: Path) -> None:
    """A failing yaml.safe_dump() must not truncate or corrupt an existing YAML file."""
    target = tmp_path / "config.yaml"
    original = "host: localhost\nport: 8080\n"
    target.write_text(original, encoding="utf-8")
    os.chmod(target, 0o644)

    with pytest.raises(yaml.YAMLError):
        dump_yaml({"bad": object()}, target)

    assert target.read_text(encoding="utf-8") == original
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_dump_yaml_atomic_preserves_existing_file_mode(tmp_path: Path) -> None:
    """dump_yaml() must preserve existing file permissions when replacing a file."""
    target = tmp_path / "settings.yaml"
    target.write_text("v: 1\n", encoding="utf-8")
    os.chmod(target, 0o644)

    dump_yaml({"v": 2}, target)

    assert load_yaml(target) == {"v": 2}
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
