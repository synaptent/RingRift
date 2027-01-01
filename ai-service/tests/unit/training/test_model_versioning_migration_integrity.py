"""Regression tests for checkpoint sidecar consistency and legacy migration in model_versioning."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from app.training.model_versioning import ModelVersionManager
from app.utils.torch_utils import write_checksum_file


class _TinyNet(nn.Module):
    def __init__(self, fill: float = 1.0) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)
        with torch.no_grad():
            self.linear.weight.fill_(fill)
            self.linear.bias.fill_(fill)


def test_save_checkpoint_removes_stale_sidecar_if_sidecar_write_fails(tmp_path: Path) -> None:
    """Overwriting a checkpoint when write_checksum_file fails must not leave a stale .sha256."""
    manager = ModelVersionManager()
    ckpt_path = tmp_path / "model.pth"
    sidecar = Path(f"{ckpt_path}.sha256")

    model_v1 = _TinyNet(fill=1.0)
    meta_v1 = manager.create_metadata(model_v1)
    manager.save_checkpoint(model_v1, meta_v1, str(ckpt_path))
    assert sidecar.exists()

    model_v2 = _TinyNet(fill=2.5)
    meta_v2 = manager.create_metadata(model_v2)
    with patch("app.utils.torch_utils.write_checksum_file", side_effect=OSError("disk readonly")):
        manager.save_checkpoint(model_v2, meta_v2, str(ckpt_path))

    # Stale sidecar must be removed so loading the newly saved checkpoint with verify_checksum=True succeeds.
    assert not sidecar.exists()
    loaded_state, _ = manager.load_checkpoint(str(ckpt_path), strict=True, verify_checksum=True)
    assert torch.allclose(loaded_state["linear.weight"], model_v2.state_dict()["linear.weight"])


def test_migrate_legacy_checkpoint_updates_sidecar_on_inplace_migration(tmp_path: Path) -> None:
    """In-place legacy migration must update .sha256 so strict checksum-verified loading succeeds."""
    manager = ModelVersionManager()
    ckpt_path = tmp_path / "legacy.pth"
    sidecar = Path(f"{ckpt_path}.sha256")

    model = _TinyNet(fill=3.0)
    torch.save(model.state_dict(), ckpt_path)
    write_checksum_file(ckpt_path)
    old_sidecar = sidecar.read_text(encoding="utf-8")

    manager.migrate_legacy_checkpoint(
        legacy_path=str(ckpt_path),
        output_path=str(ckpt_path),
        model_class="_TinyNet",
        config={"board_type": "square8", "board_size": 8, "num_players": 2},
        architecture_version="v1.0.0",
    )

    assert sidecar.exists()
    assert sidecar.read_text(encoding="utf-8") != old_sidecar
    loaded_state, loaded_meta = manager.load_checkpoint(
        str(ckpt_path), strict=True, verify_checksum=True
    )
    assert loaded_meta.model_class == "_TinyNet"
    assert torch.allclose(loaded_state["linear.weight"], model.state_dict()["linear.weight"])


def test_migrate_legacy_checkpoint_extracts_early_stopping_best_state(tmp_path: Path) -> None:
    """Migrating an early-stopping checkpoint with 'best_state' must extract tensor state_dict."""
    manager = ModelVersionManager()
    legacy_path = tmp_path / "early_stop.pth"
    out_path = tmp_path / "migrated_early_stop.pth"

    model = _TinyNet(fill=4.0)
    torch.save(
        {
            "best_loss": 0.123,
            "counter": 3,
            "best_state": model.state_dict(),
        },
        legacy_path,
    )

    manager.migrate_legacy_checkpoint(
        legacy_path=str(legacy_path),
        output_path=str(out_path),
        model_class="_TinyNet",
        config={"board_type": "square8", "board_size": 8, "num_players": 2},
        architecture_version="v1.0.0",
    )

    loaded_state, _ = manager.load_checkpoint(str(out_path), strict=True, verify_checksum=True)
    assert set(loaded_state.keys()) == {"linear.weight", "linear.bias"}
    assert torch.allclose(loaded_state["linear.weight"], model.state_dict()["linear.weight"])


def test_save_checkpoint_cleans_up_temp_file_on_keyboard_interrupt(tmp_path: Path) -> None:
    """Interrupting save_checkpoint with KeyboardInterrupt must unlink the temporary file."""
    manager = ModelVersionManager()
    ckpt_path = tmp_path / "interrupted.pth"
    model = _TinyNet(fill=1.5)
    meta = manager.create_metadata(model)

    with (
        patch(
            "app.training.model_versioning.safe_load_checkpoint",
            side_effect=KeyboardInterrupt("aborted"),
        ),
        pytest.raises(KeyboardInterrupt),
    ):
        manager.save_checkpoint(model, meta, str(ckpt_path))

    assert list(tmp_path.glob("*.tmp")) == []
    assert not ckpt_path.exists()
