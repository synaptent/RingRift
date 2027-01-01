"""Tests that live selfplay CLI scripts close GameReplayDB handles deterministically."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


class _TrackingDB:
    """Minimal GameReplayDB stand-in that tracks close() calls."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_run_whole_turn_selfplay_closes_db_handle_on_return_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_whole_turn_selfplay.run() closes GameReplayDB on normal exit and unexpected errors."""
    import scripts.run_whole_turn_selfplay as mod
    from app.models import BoardType

    out_db = tmp_path / "whole_turn.db"
    created: list[_TrackingDB] = []

    def _make_db(*args, **kwargs):
        db = _TrackingDB(*args, **kwargs)
        created.append(db)
        return db

    monkeypatch.setattr(mod.fts, "get_core", lambda: object())
    monkeypatch.setattr(
        mod,
        "create_initial_state",
        lambda *_a, **_kw: SimpleNamespace(rules_options={}),
    )
    monkeypatch.setattr(mod, "GameReplayDB", _make_db)

    result = mod.run(
        board=BoardType.SQUARE8,
        games=0,
        cpu_seconds=1.0,
        seed=1,
        output=out_db,
    )

    assert result["started"] == 0
    assert len(created) == 1
    assert created[0].closed is True

    # Error path inside the game loop also closes the DB handle.
    monkeypatch.setattr(
        mod,
        "first_position",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        mod.run(
            board=BoardType.SQUARE8,
            games=1,
            cpu_seconds=1.0,
            seed=2,
            output=tmp_path / "whole_turn_err.db",
        )

    assert len(created) == 2
    assert created[1].closed is True


def test_generate_gumbel_selfplay_closes_db_handle_on_return_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """generate_gumbel_selfplay.run_selfplay() closes its optional GameReplayDB handle."""
    import scripts.generate_gumbel_selfplay as mod

    out_db = tmp_path / "gumbel.db"
    out_jsonl = tmp_path / "gumbel.jsonl"
    created: list[_TrackingDB] = []

    def _make_db(*args, **kwargs):
        db = _TrackingDB(*args, **kwargs)
        created.append(db)
        return db

    fake_ai = SimpleNamespace(
        neural_net=SimpleNamespace(
            loaded_checkpoint_path="models/fake.pth",
            model=SimpleNamespace(num_players=2),
        )
    )

    monkeypatch.setattr(mod, "HAS_GAME_REPLAY_DB", True)
    monkeypatch.setattr(mod, "GameReplayDB", _make_db)
    monkeypatch.setattr(mod, "make_env", lambda _cfg: MagicMock())
    monkeypatch.setattr(mod, "create_gumbel_ai", lambda *_a, **_kw: fake_ai)

    cfg = mod.GumbelSelfplayConfig(
        board_type="square8",
        num_players=2,
        num_games=0,
        output_path=str(out_jsonl),
        db_path=str(out_db),
    )

    assert mod.run_selfplay(cfg) == []
    assert len(created) == 1
    assert created[0].closed is True

    # Verify DB closes even if KeyboardInterrupt aborts the loop.
    monkeypatch.setattr(
        mod,
        "generate_game",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    cfg_err = mod.GumbelSelfplayConfig(
        board_type="square8",
        num_players=2,
        num_games=1,
        output_path=str(out_jsonl),
        db_path=str(tmp_path / "gumbel_err.db"),
    )
    with pytest.raises(KeyboardInterrupt):
        mod.run_selfplay(cfg_err)

    assert len(created) == 2
    assert created[1].closed is True
