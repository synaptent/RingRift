"""Tests for opt-in trained MultiPlayerNNUE checkpoint loading in MaxNAI and BRSAI."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.ai import nnue as nnue_mod
from app.ai.maxn_ai import BRSAI, MaxNAI
from app.models import AIConfig, BoardType


def _save_mp_checkpoint(path: Path, board_type: BoardType, num_players: int, bias_vals: list[float], *, omit_num_players: bool = True) -> None:
    model = nnue_mod.MultiPlayerNNUE(
        num_players=num_players,
        board_type=board_type,
        hidden_dim=64,
        num_hidden_layers=1,
    )
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.copy_(torch.tensor(bias_vals, dtype=torch.float32))
    payload = {
        "model_state_dict": model.state_dict(),
        "board_type": board_type.value,
        "hidden_dim": 64,
        "num_hidden_layers": 1,
        "architecture_version": "v1.0.0-mp",
    }
    if not omit_num_players:
        payload["num_players"] = num_players
    torch.save(payload, path)


def test_multiplayer_nnue_from_checkpoint_infers_num_players_from_output_weight(tmp_path):
    """Shipped 3p/4p checkpoints omit num_players; from_checkpoint must infer it."""
    ckpt_path = tmp_path / "nnue_square8_3p.pt"
    _save_mp_checkpoint(ckpt_path, BoardType.SQUARE8, 3, [0.1, -0.2, 0.3], omit_num_players=True)

    loaded = nnue_mod.MultiPlayerNNUE.from_checkpoint(
        str(ckpt_path),
        board_type=BoardType.SQUARE8,
        num_players=4,  # default arg should not break loading a 3p checkpoint
    )
    assert loaded.num_players == 3
    assert loaded.output.bias.tolist() == pytest.approx([0.1, -0.2, 0.3], abs=1e-6)


@pytest.mark.parametrize("cls", [MaxNAI, BRSAI])
def test_maxn_brs_loads_trained_checkpoint_when_flag_enabled(monkeypatch, tmp_path, cls):
    """With RINGRIFT_MAXN_LOAD_TRAINED_NNUE=1, MaxNAI/BRSAI load real weights from disk."""
    ckpt_path = tmp_path / "nnue_square8_3p.pt"
    _save_mp_checkpoint(ckpt_path, BoardType.SQUARE8, 3, [0.25, -0.5, 0.75], omit_num_players=True)

    monkeypatch.setenv("RINGRIFT_MAXN_LOAD_TRAINED_NNUE", "1")
    monkeypatch.setattr(nnue_mod, "get_nnue_model_path", lambda bt, np_count: ckpt_path)

    ai = cls(1, AIConfig(difficulty=6, think_time=100, use_neural_net=True))
    ai._board_type = BoardType.SQUARE8
    ai._num_players = 3

    assert ai._ensure_nn_initialized() is True
    assert ai._multi_player_nnue is not None
    assert ai._multi_player_nnue.num_players == 3
    assert ai._multi_player_nnue.output.bias.tolist() == pytest.approx([0.25, -0.5, 0.75], abs=1e-6)


@pytest.mark.parametrize("cls", [MaxNAI, BRSAI])
def test_maxn_brs_does_not_create_untrained_nnue_when_flag_enabled_and_missing(monkeypatch, tmp_path, cls):
    """Under RINGRIFT_MAXN_LOAD_TRAINED_NNUE=1, missing weights fall back cleanly instead of random NNUE."""
    missing_path = tmp_path / "does_not_exist.pt"
    monkeypatch.setenv("RINGRIFT_MAXN_LOAD_TRAINED_NNUE", "1")
    monkeypatch.setattr(nnue_mod, "get_nnue_model_path", lambda bt, np_count: missing_path)

    # Also fail NeuralNetAI so we test the NNUE fallback path directly
    import app.ai.neural_net as nn_mod
    monkeypatch.setattr(nn_mod, "NeuralNetAI", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no cnn")))

    ai = cls(1, AIConfig(difficulty=6, think_time=100, use_neural_net=True))
    ai.require_trained_network = False  # the live service
    ai._board_type = BoardType.SQUARE8
    ai._num_players = 3

    assert ai._ensure_nn_initialized() is False
    assert ai._multi_player_nnue is None
    assert ai._nnue_evaluator is None


@pytest.mark.parametrize("cls", [MaxNAI, BRSAI])
def test_maxn_brs_default_flag_off_preserves_existing_behavior(monkeypatch, tmp_path, cls):
    """Default (flag unset) keeps existing behavior untouched."""
    monkeypatch.delenv("RINGRIFT_MAXN_LOAD_TRAINED_NNUE", raising=False)
    called = []
    monkeypatch.setattr(nnue_mod.MultiPlayerNNUE, "from_checkpoint", classmethod(lambda *a, **kw: called.append(True)))

    ai = cls(1, AIConfig(difficulty=6, think_time=100, use_neural_net=True))
    ai.require_trained_network = False  # the live service
    ai._board_type = BoardType.SQUARE8
    ai._num_players = 3

    assert ai._ensure_nn_initialized() is True
    assert ai._multi_player_nnue is not None
    assert called == []
