"""Regression tests for fail-closed sidecar checksum handling in app.utils.torch_utils."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

pytestmark = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available")


def _make_checkpoint(tmp_path: Path, name: str = "model.pth") -> Path:
    path = tmp_path / name
    torch.save({"weight": torch.zeros(2, 2)}, path)
    return path


@pytest.mark.parametrize("content", ["", "   \n", "\n\n"])
def test_empty_or_whitespace_sidecar_fails_closed(tmp_path: Path, content: str) -> None:
    """An empty or whitespace-only .sha256 sidecar must never silently pass verification."""
    from app.utils.torch_utils import (
        ModelCorruptionError,
        safe_load_checkpoint,
        verify_model_checksum,
    )

    ckpt = _make_checkpoint(tmp_path)
    Path(f"{ckpt}.sha256").write_text(content, encoding="utf-8")

    valid, _digest = verify_model_checksum(ckpt)
    assert valid is False

    with pytest.raises(RuntimeError):
        verify_model_checksum(ckpt, strict=True)

    with pytest.raises(ModelCorruptionError):
        safe_load_checkpoint(ckpt)


def test_broken_symlink_sidecar_fails_closed(tmp_path: Path) -> None:
    """A dangling .sha256 symlink must fail closed instead of being treated as absent."""
    from app.utils.torch_utils import (
        LinkedModelCorruptionError,
        ModelCorruptionError,
        safe_load_checkpoint,
        verify_model_checksum,
    )

    ckpt = _make_checkpoint(tmp_path, "canonical_hex8_2p.pth")
    Path(f"{ckpt}.sha256").symlink_to(tmp_path / "missing_target.sha256")

    valid, _digest = verify_model_checksum(ckpt)
    assert valid is False

    with pytest.raises(ModelCorruptionError):
        safe_load_checkpoint(ckpt)

    link = tmp_path / "ringrift_best_hex8_2p.pth"
    link.symlink_to(ckpt.name)
    with pytest.raises(LinkedModelCorruptionError):
        safe_load_checkpoint(link)


def test_explicit_missing_or_empty_checksum_file_fails_closed(tmp_path: Path) -> None:
    """Passing an explicit checksum_file that is missing or empty must not fail open."""
    from app.utils.torch_utils import verify_model_checksum, write_checksum_file

    ckpt = _make_checkpoint(tmp_path)
    # Even if a valid default sidecar exists, a bad explicit checksum_file must fail.
    write_checksum_file(ckpt)

    missing = tmp_path / "explicit_missing.sha256"
    valid, _ = verify_model_checksum(ckpt, checksum_file=missing)
    assert valid is False

    empty = tmp_path / "explicit_empty.sha256"
    empty.write_text("", encoding="utf-8")
    valid_empty, _ = verify_model_checksum(ckpt, checksum_file=empty)
    assert valid_empty is False


def test_multiline_or_unreadable_sidecar_fails_closed(tmp_path: Path) -> None:
    """Multi-line or non-UTF8 sidecars must fail closed like serving_checkpoint.checksum_matches."""
    from app.utils.torch_utils import (
        ModelCorruptionError,
        compute_model_checksum,
        safe_load_checkpoint,
        verify_model_checksum,
    )

    ckpt = _make_checkpoint(tmp_path)
    digest = compute_model_checksum(ckpt)
    sidecar = Path(f"{ckpt}.sha256")

    sidecar.write_text(f"{digest}  model.pth\nextra line\n", encoding="utf-8")
    assert verify_model_checksum(ckpt)[0] is False
    with pytest.raises(ModelCorruptionError):
        safe_load_checkpoint(ckpt)

    sidecar.write_bytes(b"\xff\xfe\x00\x00")
    assert verify_model_checksum(ckpt)[0] is False
    with pytest.raises(ModelCorruptionError):
        safe_load_checkpoint(ckpt)


def test_valid_sidecar_and_absent_sidecar_still_work(tmp_path: Path) -> None:
    """Control: models with a valid sidecar or genuinely absent sidecar still load cleanly."""
    from app.utils.torch_utils import (
        safe_load_checkpoint,
        verify_model_checksum,
        write_checksum_file,
    )

    ckpt = _make_checkpoint(tmp_path)
    assert verify_model_checksum(ckpt)[0] is True
    assert "weight" in safe_load_checkpoint(ckpt)

    sidecar = write_checksum_file(ckpt)
    assert sidecar.exists()
    assert verify_model_checksum(ckpt)[0] is True
    assert "weight" in safe_load_checkpoint(ckpt)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file permission bits")
def test_write_checksum_file_respects_umask_and_preserves_existing_mode(tmp_path: Path) -> None:
    """Atomic write_checksum_file must use 0666-umask for new files and preserve existing modes."""
    from app.utils.torch_utils import write_checksum_file

    ckpt = _make_checkpoint(tmp_path)
    # Create a reference file to read the effective umask without mutating it.
    probe = tmp_path / "umask_probe"
    probe.write_text("", encoding="utf-8")
    expected_new_mode = stat.S_IMODE(probe.stat().st_mode)

    sidecar = write_checksum_file(ckpt)
    assert stat.S_IMODE(sidecar.stat().st_mode) == expected_new_mode

    os.chmod(sidecar, 0o640)
    write_checksum_file(ckpt)
    assert stat.S_IMODE(sidecar.stat().st_mode) == 0o640
