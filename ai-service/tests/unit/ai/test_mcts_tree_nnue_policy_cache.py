"""Regression tests ensuring MCTSAI's _get_cached_nnue_policy uses verified, reloadable NNUE caching."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
import torch

from app.ai import mcts_tree, nnue, serving_checkpoint
from app.ai.mcts_ai import MCTSAI
from app.ai.nnue_policy import RingRiftNNUEWithPolicy
from app.models import AIConfig, BoardType


def _write_policy_checkpoint(path: Path, *, fill_bias: float, write_bad_sidecar: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = RingRiftNNUEWithPolicy(board_type=BoardType.SQUARE8, hidden_dim=32, num_hidden_layers=1)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(fill_bias)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hidden_dim": 32,
            "num_hidden_layers": 1,
            "board_type": BoardType.SQUARE8.value,
        },
        path,
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sidecar = Path(f"{path}.sha256")
    if write_bad_sidecar:
        sidecar.write_text("0" * 64 + "\n", encoding="utf-8")
    elif sidecar.exists():
        sidecar.unlink()
    return digest


@pytest.fixture
def isolated_policy_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake_module = tmp_path / "app" / "ai" / "mcts_tree.py"
    fake_module.parent.mkdir(parents=True, exist_ok=True)
    fake_module.write_text("", encoding="utf-8")
    models_root = tmp_path / "models"
    policy_path = models_root / "nnue" / "nnue_policy_square8_2p.pt"

    monkeypatch.setattr(mcts_tree, "__file__", str(fake_module))
    monkeypatch.setattr(mcts_tree, "_NNUE_POLICY_CACHE", {})
    monkeypatch.setattr(nnue, "_NNUE_POLICY_CACHE", {})
    monkeypatch.setattr(
        nnue,
        "get_nnue_policy_model_path",
        lambda board_type, num_players=2, models_root=None: policy_path,
    )
    return policy_path


def test_mcts_tree_refuses_checksum_mismatched_nnue_policy(isolated_policy_dir: Path) -> None:
    """_get_cached_nnue_policy must refuse a checkpoint whose .sha256 sidecar does not match."""
    _write_policy_checkpoint(isolated_policy_dir, fill_bias=0.1, write_bad_sidecar=True)
    loaded = mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2)
    assert loaded is None


def test_mcts_tree_reloads_when_checkpoint_replaced_at_same_path(isolated_policy_dir: Path) -> None:
    """Replacing nnue_policy_*.pt at the same path must invalidate the cached model by content digest."""
    _write_policy_checkpoint(isolated_policy_dir, fill_bias=0.25)
    first = mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2)
    assert first is not None
    first_val = float(next(first.parameters()).flatten()[0].item())
    assert first_val == pytest.approx(0.25, abs=1e-5)

    # Second call with unchanged file reuses the cached object.
    assert mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2) is first

    # Replace weights at the same path and ensure mtime/content changes.
    _write_policy_checkpoint(isolated_policy_dir, fill_bias=0.75)
    st = isolated_policy_dir.stat()
    os.utime(isolated_policy_dir, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    second = mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2)
    assert second is not None
    assert second is not first
    second_val = float(next(second.parameters()).flatten()[0].item())
    assert second_val == pytest.approx(0.75, abs=1e-5)


def test_mcts_tree_does_not_permanently_cache_missing_checkpoint(isolated_policy_dir: Path) -> None:
    """A missing NNUE policy file on first call must not permanently cache None once deployed."""
    assert not isolated_policy_dir.exists()
    assert mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2) is None

    _write_policy_checkpoint(isolated_policy_dir, fill_bias=0.5)
    loaded = mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2)
    assert loaded is not None


def test_clear_nnue_cache_invalidates_mcts_nnue_policy_cache(isolated_policy_dir: Path) -> None:
    """clear_nnue_cache() (used by POST /ai/reload_models) must clear MCTSAI's cached policy model."""
    _write_policy_checkpoint(isolated_policy_dir, fill_bias=0.2)
    first = mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2)
    assert first is not None

    nnue.clear_nnue_cache()
    second = mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2)
    assert second is not None
    assert second is not first


def test_mcts_ai_init_nnue_policy_reuses_verified_cache(isolated_policy_dir: Path) -> None:
    """Negative control: two MCTSAI instances reuse the same verified NNUE policy model without double-loading."""
    _write_policy_checkpoint(isolated_policy_dir, fill_bias=0.3)
    cfg = AIConfig(difficulty=5, use_neural_net=False, use_nnue_policy_priors=True)
    ai1 = MCTSAI(1, cfg)
    ai2 = MCTSAI(2, cfg)
    ai1._init_nnue_policy_model(BoardType.SQUARE8, 2)
    ai2._init_nnue_policy_model(BoardType.SQUARE8, 2)
    assert ai1.nnue_policy_model is not None
    assert ai1.nnue_policy_model is ai2.nnue_policy_model
    assert ai1.optional_network_missing is None


def test_mcts_tree_refuses_quarantined_and_revoked_nnue_policy(
    isolated_policy_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_get_cached_nnue_policy must refuse quarantined checkpoints and honor post-load sidecar revocation."""
    digest = _write_policy_checkpoint(isolated_policy_dir, fill_bias=0.1)
    with monkeypatch.context() as mp:
        mp.setattr(serving_checkpoint, "QUARANTINED", frozenset({digest}))
        assert mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2) is None

    # After lifting quarantine, the checkpoint loads; revoking its .sha256 sidecar must evict it.
    loaded = mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2)
    assert loaded is not None
    Path(f"{isolated_policy_dir}.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    assert mcts_tree._get_cached_nnue_policy(BoardType.SQUARE8, 2) is None
