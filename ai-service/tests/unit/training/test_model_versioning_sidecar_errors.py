"""Regression tests for corrupted/unreadable .sha256 sidecars in ModelVersionManager.load_checkpoint."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch.nn as nn

from app.training.model_versioning import (
    ChecksumMismatchError,
    ModelVersionManager,
)
from app.utils.torch_utils import ModelCorruptionError


class _TinyModel(nn.Module):
    ARCHITECTURE_VERSION = "v2.0.0"

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)


def _save_tiny_checkpoint(tmp_path: Path) -> tuple[ModelVersionManager, Path, Path]:
    manager = ModelVersionManager()
    model = _TinyModel()
    metadata = manager.create_metadata(model)
    ckpt_path = tmp_path / "tiny_model.pth"
    manager.save_checkpoint(model, metadata, str(ckpt_path))
    sidecar_path = Path(f"{ckpt_path}.sha256")
    return manager, ckpt_path, sidecar_path


def test_load_checkpoint_non_utf8_sidecar_raises_checksum_mismatch(tmp_path: Path) -> None:
    """Binary/non-UTF-8 .sha256 sidecar must raise ChecksumMismatchError, not UnicodeDecodeError."""
    manager, ckpt_path, sidecar_path = _save_tiny_checkpoint(tmp_path)
    sidecar_path.write_bytes(b"\xff\xfe\x00not-utf8-sidecar")

    with pytest.raises(ChecksumMismatchError) as exc_info:
        manager.load_checkpoint(str(ckpt_path), verify_checksum=True)

    assert isinstance(exc_info.value, ModelCorruptionError)
    assert exc_info.value.expected == "unreadable"


def test_load_checkpoint_directory_sidecar_raises_checksum_mismatch(tmp_path: Path) -> None:
    """A directory at <checkpoint>.sha256 must raise ChecksumMismatchError, not IsADirectoryError."""
    manager, ckpt_path, sidecar_path = _save_tiny_checkpoint(tmp_path)
    sidecar_path.unlink()
    sidecar_path.mkdir()

    with pytest.raises(ChecksumMismatchError) as exc_info:
        manager.load_checkpoint(str(ckpt_path), verify_checksum=True)

    assert isinstance(exc_info.value, ModelCorruptionError)
    assert exc_info.value.expected == "unreadable"


def test_load_checkpoint_unreadable_sidecar_raises_checksum_mismatch(tmp_path: Path) -> None:
    """An unreadable (0o000) .sha256 sidecar must raise ChecksumMismatchError, not PermissionError."""
    manager, ckpt_path, sidecar_path = _save_tiny_checkpoint(tmp_path)
    os.chmod(sidecar_path, 0o000)
    try:
        with pytest.raises(ChecksumMismatchError) as exc_info:
            manager.load_checkpoint(str(ckpt_path), verify_checksum=True)
    finally:
        os.chmod(sidecar_path, 0o644)

    assert isinstance(exc_info.value, ModelCorruptionError)
    assert exc_info.value.expected == "unreadable"


def test_load_checkpoint_broken_symlink_sidecar_raises_checksum_mismatch(tmp_path: Path) -> None:
    """A dangling symlink at <checkpoint>.sha256 must raise ChecksumMismatchError."""
    manager, ckpt_path, sidecar_path = _save_tiny_checkpoint(tmp_path)
    sidecar_path.unlink()
    sidecar_path.symlink_to(tmp_path / "does_not_exist.sha256")

    with pytest.raises(ChecksumMismatchError) as exc_info:
        manager.load_checkpoint(str(ckpt_path), verify_checksum=True)

    assert isinstance(exc_info.value, ModelCorruptionError)
    assert exc_info.value.expected == "unreadable"


def test_load_checkpoint_mismatched_hex_sidecar_still_reports_expected_digest(
    tmp_path: Path,
) -> None:
    """Normal mismatched hex sidecars must still report the declared digest in ChecksumMismatchError."""
    manager, ckpt_path, sidecar_path = _save_tiny_checkpoint(tmp_path)
    wrong_digest = "0" * 64
    sidecar_path.write_text(f"{wrong_digest}  {ckpt_path.name}\n", encoding="utf-8")

    with pytest.raises(ChecksumMismatchError) as exc_info:
        manager.load_checkpoint(str(ckpt_path), verify_checksum=True)

    assert exc_info.value.expected == wrong_digest
    assert len(exc_info.value.actual) == 64
    assert exc_info.value.actual != wrong_digest
