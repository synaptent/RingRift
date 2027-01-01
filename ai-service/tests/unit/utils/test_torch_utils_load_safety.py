"""Regression tests for checkpoint loading safety and single-pass hashing in app.utils.torch_utils."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.utils import torch_utils
from app.utils.torch_utils import (
    CheckpointVersionError,
    InvalidCheckpointFormatError,
    LinkedModelCorruptionError,
    ModelCorruptionError,
    safe_load_checkpoint,
    validate_checkpoint_magic_bytes,
    validate_checkpoint_version,
    write_checksum_file,
)


def _save_tiny_checkpoint(path: Path, payload: dict | None = None) -> None:
    data = payload if payload is not None else {"model_state_dict": {"w": torch.ones(2, 2)}}
    torch.save(data, path)


def test_safe_load_checkpoint_hashes_symlinked_checkpoint_only_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When both a symlink alias and its target have .sha256 sidecars, hash the bytes once."""
    target = tmp_path / "canonical_hex8_2p.pth"
    _save_tiny_checkpoint(target)
    alias = tmp_path / "ringrift_best_hex8_2p.pth"
    alias.symlink_to(target)

    write_checksum_file(target)
    alias_sidecar = Path(f"{alias}.sha256")
    alias_sidecar.write_text(Path(f"{target}.sha256").read_text(encoding="utf-8"), encoding="utf-8")

    real_compute = torch_utils.compute_model_checksum
    calls: list[Path] = []

    def counting_compute(p: str | Path) -> str:
        calls.append(Path(p))
        return real_compute(p)

    monkeypatch.setattr(torch_utils, "compute_model_checksum", counting_compute)

    loaded = safe_load_checkpoint(alias, map_location="cpu", verify_checksum=True)
    assert "model_state_dict" in loaded
    assert len(calls) == 1

    # Negative control 1: corrupted target sidecar still raises LinkedModelCorruptionError.
    Path(f"{target}.sha256").write_text("0" * 64 + "  canonical_hex8_2p.pth\n", encoding="utf-8")
    with pytest.raises(LinkedModelCorruptionError):
        safe_load_checkpoint(alias, map_location="cpu", verify_checksum=True)

    # Negative control 2: corrupted alias sidecar still raises ModelCorruptionError.
    alias_sidecar.write_text("f" * 64 + "  ringrift_best_hex8_2p.pth\n", encoding="utf-8")
    with pytest.raises(ModelCorruptionError):
        safe_load_checkpoint(alias, map_location="cpu", verify_checksum=True)


@pytest.mark.parametrize(
    "payload",
    [
        {"model_state_dict": {"w": torch.ones(1)}, "_versioning_metadata": None},
        {"model_state_dict": {"w": torch.ones(1)}, "_versioning_metadata": {"config": None}},
        {
            "model_state_dict": {"w": torch.ones(1)},
            "_versioning_metadata": {"config": {"board_type": "hex8", "num_players": "unknown"}},
        },
    ],
)
def test_safe_load_checkpoint_tolerates_null_metadata_and_non_numeric_players(
    tmp_path: Path,
    payload: dict,
) -> None:
    """Null metadata/config or non-numeric num_players must not crash safe_load_checkpoint."""
    ckpt = tmp_path / "model.pth"
    _save_tiny_checkpoint(ckpt, payload)

    loaded = safe_load_checkpoint(
        ckpt,
        map_location="cpu",
        verify_checksum=False,
        expected_board_type="hex8",
        expected_num_players=2,
    )
    assert "model_state_dict" in loaded


def test_safe_load_checkpoint_still_rejects_mismatched_board_type(tmp_path: Path) -> None:
    """Negative control: genuine board_type mismatch must still raise ValueError."""
    ckpt = tmp_path / "wrong_board.pth"
    _save_tiny_checkpoint(
        ckpt,
        {
            "model_state_dict": {"w": torch.ones(1)},
            "_versioning_metadata": {"config": {"board_type": "square8", "num_players": 2}},
        },
    )

    with pytest.raises(ValueError, match="Model identity mismatch"):
        safe_load_checkpoint(
            ckpt,
            map_location="cpu",
            verify_checksum=False,
            expected_board_type="hex8",
            expected_num_players=2,
        )


def test_validate_checkpoint_magic_bytes_handles_directory_without_crashing(tmp_path: Path) -> None:
    """Passing a directory must return (False, 'not_a_file') instead of raising IsADirectoryError."""
    valid, fmt = validate_checkpoint_magic_bytes(tmp_path)
    assert valid is False
    assert fmt == "not_a_file"

    with pytest.raises(InvalidCheckpointFormatError):
        safe_load_checkpoint(tmp_path, map_location="cpu", verify_checksum=False)


def test_validate_checkpoint_version_handles_numeric_versions() -> None:
    """Numeric schema_version / version values (int/float) must not raise AttributeError."""
    ckpt_int = {"version": 2}
    assert validate_checkpoint_version(ckpt_int, min_version="1.0", strict=True, log_info=False) is ckpt_int

    ckpt_float = {"schema_version": 2.0}
    assert (
        validate_checkpoint_version(ckpt_float, expected_version="2.0", strict=True, log_info=False)
        is ckpt_float
    )

    with pytest.raises(CheckpointVersionError):
        validate_checkpoint_version({"version": 0}, min_version="1.0", strict=True, log_info=False)

    with pytest.raises(CheckpointVersionError):
        validate_checkpoint_version({"version": True}, min_version="1.0", strict=True, log_info=False)
