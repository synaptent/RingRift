"""Regression tests for JSON error handling and copy safety in app.config.loader."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from app.config.loader import ConfigLoadError, env_override, load_config


def test_load_config_raises_on_malformed_json(tmp_path: Path) -> None:
    """Corrupted JSON config files must raise ConfigLoadError instead of silently returning {}."""
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ConfigLoadError):
        load_config(bad_json)


def test_load_config_raises_on_non_utf8_json(tmp_path: Path) -> None:
    """Non-UTF-8 JSON config files must raise ConfigLoadError instead of silently returning {}."""
    bad_json = tmp_path / "binary.json"
    bad_json.write_bytes(b"\xff\xfe\x00not-utf8")

    with pytest.raises(ConfigLoadError):
        load_config(bad_json)


def test_load_config_raises_on_non_object_json(tmp_path: Path) -> None:
    """Top-level JSON arrays or scalars must raise ConfigLoadError."""
    list_json = tmp_path / "array.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ConfigLoadError):
        load_config(list_json)


def test_env_override_does_not_mutate_nested_input_dict() -> None:
    """Nested env overrides must not mutate the caller's nested config dict in place."""
    original = {"db": {"host": "localhost", "port": 5432}}
    with patch.dict(os.environ, {"APP_DB__HOST": "db.internal"}):
        updated = env_override(original, "APP_")

    assert updated["db"]["host"] == "db.internal"
    assert original["db"]["host"] == "localhost"


def test_env_override_handles_non_dict_intermediate_key() -> None:
    """Nested env overrides must replace a non-dict intermediate value instead of raising TypeError."""
    original = {"db": "sqlite"}
    with patch.dict(os.environ, {"APP_DB__HOST": "db.internal"}):
        updated = env_override(original, "APP_")

    assert updated["db"] == {"host": "db.internal"}
    assert original["db"] == "sqlite"
