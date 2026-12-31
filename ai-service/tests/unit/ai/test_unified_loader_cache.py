"""Regression tests for UnifiedModelLoader cache key isolation and sidecar invalidation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.ai.neural_net.constants import get_policy_size_for_board
from app.ai.neural_net.hex_architectures import HexNeuralNet_v2
from app.ai.unified_loader import UnifiedModelLoader
from app.models import BoardType
from app.training.model_config_contract import ModelConfigError
from app.training.model_versioning import save_model_checkpoint
from app.utils.torch_utils import ModelCorruptionError, write_checksum_file

WRONG_SIDECAR = "0" * 64 + "  model.pth\n"


def _make_hex8_checkpoint(path: Path, *, policy_size: int | None = None) -> Path:
    torch.manual_seed(0)
    model = HexNeuralNet_v2(
        in_channels=40,
        global_features=20,
        num_res_blocks=1,
        num_filters=16,
        board_size=9,
        hex_radius=4,
        policy_size=policy_size or get_policy_size_for_board(BoardType.HEX8),
        num_players=2,
    )
    if policy_size is not None:
        torch.save({"model_state_dict": model.state_dict()}, path)
    else:
        save_model_checkpoint(model, str(path), board_type=BoardType.HEX8, num_players=2)
    return path


def test_cache_does_not_bypass_sidecar_invalidation_after_load(tmp_path: Path) -> None:
    """Modifying a .sha256 sidecar after first load must invalidate cache and raise ModelCorruptionError."""
    ckpt = _make_hex8_checkpoint(tmp_path / "canonical_hex8_2p.pth")
    sidecar = write_checksum_file(ckpt)

    loader = UnifiedModelLoader(device="cpu", cache_enabled=True)
    first = loader.load(ckpt, board_type=BoardType.HEX8, num_players=2)
    assert first.model is not None

    # Operator invalidates/replaces sidecar without touching the weight bytes.
    sidecar.write_text(WRONG_SIDECAR, encoding="utf-8")

    with pytest.raises(ModelCorruptionError):
        loader.load(ckpt, board_type=BoardType.HEX8, num_players=2)


def test_cache_does_not_bypass_bad_symlink_sidecar(tmp_path: Path) -> None:
    """A symlink with a bad .sha256 sidecar must fail even when its target is already cached."""
    target = _make_hex8_checkpoint(tmp_path / "canonical_hex8_2p.pth")
    write_checksum_file(target)
    link = tmp_path / "ringrift_best_hex8_2p.pth"
    link.symlink_to(target.name)
    Path(f"{link}.sha256").write_text(WRONG_SIDECAR, encoding="utf-8")

    loader = UnifiedModelLoader(device="cpu", cache_enabled=True)
    first = loader.load(target, board_type=BoardType.HEX8, num_players=2)
    assert first.model is not None

    with pytest.raises(ModelCorruptionError):
        loader.load(link, board_type=BoardType.HEX8, num_players=2)


def test_cache_separates_board_type_num_players_and_strict_mode(tmp_path: Path) -> None:
    """A non-strict load must not poison a subsequent strict load or override board_type/num_players."""
    # Oversized legacy policy size (> 2 * 4500 = 9000) triggers ModelConfigError in strict mode.
    ckpt = _make_hex8_checkpoint(tmp_path / "legacy_hex8.pth", policy_size=13953)

    loader = UnifiedModelLoader(device="cpu", cache_enabled=True)
    non_strict = loader.load(ckpt, board_type=BoardType.HEX8, num_players=2, strict=False)
    assert non_strict.config.board_type == BoardType.HEX8
    assert non_strict.config.num_players == 2

    # Requesting a 4-player model from a cached 2-player checkpoint must fail on
    # value-head shape mismatch instead of returning the cached 2p LoadedModel.
    with pytest.raises(RuntimeError, match="size mismatch"):
        loader.load(ckpt, board_type=BoardType.HEX8, num_players=4, strict=False)

    # Strict load on the same file must still enforce policy-size validation.
    with pytest.raises(ModelConfigError):
        loader.load(ckpt, board_type=BoardType.HEX8, num_players=2, strict=True)


def test_cache_still_hits_when_checkpoint_and_sidecar_unchanged(tmp_path: Path) -> None:
    """Control: repeated identical loads with unchanged sidecars still return the cached instance."""
    ckpt = _make_hex8_checkpoint(tmp_path / "stable_hex8_2p.pth")
    write_checksum_file(ckpt)

    loader = UnifiedModelLoader(device="cpu", cache_enabled=True)
    first = loader.load(ckpt, board_type=BoardType.HEX8, num_players=2)
    second = loader.load(ckpt, board_type=BoardType.HEX8, num_players=2)

    assert second is first
