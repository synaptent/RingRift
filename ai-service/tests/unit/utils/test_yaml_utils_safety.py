"""Regression tests for mapping validation and atomic writes in app.utils.yaml_utils."""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path

import pytest
import yaml

from app.utils.yaml_utils import (
    YAMLLoadError,
    dump_yaml,
    load_config_yaml,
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


@pytest.mark.parametrize("mode", ["missing", "merge_nested", "shallow_override"])
def test_load_yaml_with_defaults_deep_copies_nested_defaults(
    tmp_path: Path, mode: str
) -> None:
    """Mutating nested structures in the returned config must not corrupt caller defaults."""
    target = tmp_path / "settings.yaml"
    if mode != "missing":
        target.write_text("section:\n  overridden: 2\n", encoding="utf-8")

    defaults = {
        "section": {"kept": [1, 2], "overridden": 1},
        "untouched": {"flag": True, "items": ["a"]},
    }
    result = load_yaml_with_defaults(
        target,
        defaults,
        merge_nested=(mode != "shallow_override"),
    )
    result["untouched"]["flag"] = False
    result["untouched"]["items"].append("b")
    if "kept" in result["section"]:
        result["section"]["kept"].append(3)

    assert defaults == {
        "section": {"kept": [1, 2], "overridden": 1},
        "untouched": {"flag": True, "items": ["a"]},
    }


@pytest.mark.parametrize("kind", ["broken", "cyclic"])
@pytest.mark.parametrize("required", [False, True])
def test_load_yaml_rejects_broken_and_cyclic_symlinks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, kind: str, required: bool
) -> None:
    """Broken or cyclic symlinks must raise YAMLLoadError rather than silently returning None."""
    link = tmp_path / f"{kind}.yaml"
    if kind == "broken":
        link.symlink_to(tmp_path / "missing_target.yaml")
    else:
        link.symlink_to(link)

    with pytest.raises(YAMLLoadError):
        load_yaml(link, required=required)

    with caplog.at_level(logging.WARNING, logger="app.utils.yaml_utils"):
        assert safe_load_yaml(link, default={"fallback": True}) == {"fallback": True}
    assert any(kind in rec.message for rec in caplog.records)


@pytest.mark.parametrize("env_value", ["", "   "])
def test_load_config_yaml_ignores_empty_or_whitespace_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_value: str
) -> None:
    """An empty or whitespace-only env override must fall back to default_path, not Path('.')."""
    default_cfg = tmp_path / "default.yaml"
    default_cfg.write_text("host: localhost\nport: 8001\n", encoding="utf-8")
    monkeypatch.setenv("RINGRIFT_TEST_YAML_CONFIG", env_value)

    loaded = load_config_yaml(
        default_cfg,
        env_var="RINGRIFT_TEST_YAML_CONFIG",
        defaults={"host": "fallback", "debug": False},
    )
    assert loaded == {"host": "localhost", "port": 8001, "debug": False}
