"""Regression tests ensuring dataset CLI scripts write NPZ outputs atomically."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


def _failing_savez(target, **_kwargs):
    if hasattr(target, "write"):
        target.write(b"corrupt-partial")
    else:
        Path(target).write_bytes(b"corrupt-partial")
    raise OSError("ENOSPC")


def _write_sample_npz(path: Path) -> None:
    np.savez_compressed(
        path,
        features=np.zeros((2, 4, 8, 8), dtype=np.float32),
        globals=np.zeros((2, 20), dtype=np.float32),
        values=np.array([1.0, -1.0], dtype=np.float32),
        policy_indices=np.array([np.array([0], dtype=np.int32), np.array([1], dtype=np.int32)], dtype=object),
        policy_values=np.array([np.array([1.0], dtype=np.float32), np.array([1.0], dtype=np.float32)], dtype=object),
        board_type=np.asarray("square8"),
        num_players=np.asarray(2),
    )


def test_merge_training_datasets_preserves_existing_output_on_save_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """merge_datasets must not corrupt an existing NPZ file if savez_compressed fails."""
    import scripts.merge_training_datasets as mod

    src = tmp_path / "in.npz"
    out = tmp_path / "out.npz"
    _write_sample_npz(src)
    _write_sample_npz(out)
    original = out.read_bytes()

    monkeypatch.setattr(mod.np, "savez_compressed", _failing_savez)

    with pytest.raises(OSError, match="ENOSPC"):
        mod.merge_datasets([src], out, verbose=False)

    assert out.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.npz", "out.npz"]


def test_filter_training_data_preserves_existing_weights_npz_on_save_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """create_weighted_training_data must not corrupt an existing weights NPZ if save fails."""
    import scripts.filter_training_data as mod

    out = tmp_path / "square8_2p_quality_weights.npz"
    np.savez_compressed(out, weights=np.array([1.0], dtype=np.float32))
    original = out.read_bytes()

    monkeypatch.setattr(mod.np, "savez_compressed", _failing_savez)

    game = mod.GameQuality(
        game_id="g1",
        file_path="g.jsonl",
        participants=["p1", "p2"],
        participant_elos=[1500.0, 1500.0],
        avg_elo=1500.0,
        min_elo=1500.0,
        max_elo=1500.0,
        winner_elo=1500.0,
        num_moves=20,
        quality_weight=1.0,
    )
    with pytest.raises(OSError, match="ENOSPC"):
        mod.create_weighted_training_data([game], "square8", 2, tmp_path)

    assert out.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == [out.name]


def test_merge_balanced_values_preserves_existing_output_on_save_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """merge_balanced_values.main must not corrupt an existing NPZ if np.savez fails."""
    import scripts.merge_balanced_values as mod

    src = tmp_path / "in.npz"
    out = tmp_path / "balanced.npz"
    _write_sample_npz(src)
    _write_sample_npz(out)
    original = out.read_bytes()

    monkeypatch.setattr(mod.np, "savez", _failing_savez)
    monkeypatch.setattr(
        sys,
        "argv",
        ["merge_balanced_values.py", "--input", str(src), "--output", str(out)],
    )

    with pytest.raises(OSError, match="ENOSPC"):
        mod.main()

    assert out.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["balanced.npz", "in.npz"]


def test_reanalyze_replay_dataset_preserves_existing_output_on_save_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """reanalyze_replay_dataset must not corrupt an existing NPZ if savez_compressed fails."""
    import scripts.reanalyze_replay_dataset as mod
    from app.models import BoardType

    out = tmp_path / "reanalyzed.npz"
    _write_sample_npz(out)
    original = out.read_bytes()

    fake_state = SimpleNamespace(
        current_player=1,
        players=[1, 2],
        current_phase=SimpleNamespace(value="ring_placement"),
        board=SimpleNamespace(type=BoardType.SQUARE8),
    )

    class _FakeDB:
        unreadable_games: list[str] = []

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def iterate_games(self, **_kw):
            yield ({"game_id": "g1", "total_moves": 1}, fake_state, [SimpleNamespace()])

        def get_state_at_move(self, _gid, _idx):
            return fake_state

    fake_encoder = MagicMock()
    fake_encoder._extract_features.return_value = (np.zeros((4, 8, 8), dtype=np.float32), None)

    monkeypatch.setattr(mod.MoveDataValidator, "require_normalized_moves", lambda _p: None)
    monkeypatch.setattr(mod, "GameReplayDB", lambda _p: _FakeDB())
    monkeypatch.setattr(mod, "_build_encoder", lambda *_a, **_kw: fake_encoder)
    monkeypatch.setattr(
        mod,
        "encode_state_with_history",
        lambda *_a, **_kw: (np.zeros((4, 8, 8), dtype=np.float32), np.zeros((20,), dtype=np.float32)),
    )
    monkeypatch.setattr(mod, "encode_move_for_board", lambda *_a, **_kw: 0)
    monkeypatch.setattr(mod, "value_from_final_winner", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(
        mod,
        "compute_multi_player_values",
        lambda *_a, **_kw: np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(mod, "MCTSAI", lambda *_a, **_kw: MagicMock(), raising=False)
    monkeypatch.setattr(
        mod,
        "_reanalyze_mcts_policy",
        lambda *_a, **_kw: (np.array([0], dtype=np.int32), np.array([1.0], dtype=np.float32)),
    )
    monkeypatch.setattr(mod.np, "savez_compressed", _failing_savez)

    # Also stub local MCTSAI import inside _get_mcts_ai
    import app.ai.mcts_ai as mcts_mod

    monkeypatch.setattr(mcts_mod, "MCTSAI", lambda *_a, **_kw: MagicMock())

    with pytest.raises(OSError, match="ENOSPC"):
        mod.reanalyze_replay_dataset(str(tmp_path / "dummy.db"), BoardType.SQUARE8, 2, str(out))

    assert out.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == ["reanalyzed.npz"]
