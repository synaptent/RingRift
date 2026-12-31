"""Regression tests for permission preservation, cleanup, and UTF-8 safety in json_utils."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from app.utils.json_utils import load_json, save_json


def test_save_json_atomic_preserves_existing_file_mode(tmp_path: Path) -> None:
    """Atomic save_json must preserve the target file's permissions instead of clamping to 0o600."""
    target = tmp_path / "config.json"
    target.write_text('{"v": 1}\n', encoding="utf-8")
    os.chmod(target, 0o644)

    save_json(target, {"v": 2}, atomic=True)

    assert load_json(target) == {"v": 2}
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_save_json_atomic_cleans_up_temp_on_unexpected_serializer_error(tmp_path: Path) -> None:
    """An unexpected exception during serialization must not leave orphan .tmp files behind."""
    target = tmp_path / "state.json"

    class _ExplodingObject:
        def to_dict(self) -> dict[str, str]:
            raise RuntimeError("boom during serialization")

    with pytest.raises(RuntimeError, match="boom during serialization"):
        save_json(target, {"bad": _ExplodingObject()}, atomic=True)

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_load_json_returns_default_on_non_utf8_bytes(tmp_path: Path) -> None:
    """load_json must return default on corrupted non-UTF-8 files instead of crashing."""
    bad_file = tmp_path / "corrupt.json"
    bad_file.write_bytes(b"\xff\xfe\x00not-utf8")

    sentinel = {"fallback": True}
    assert load_json(bad_file, default=sentinel) == sentinel
