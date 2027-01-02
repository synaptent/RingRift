"""Regression tests for deterministic GameReplayDB closing in app.training.replay_export."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training import replay_export
from app.training.initial_state import create_initial_state


def _make_valid_db(db_path: Path, game_id: str = "g1") -> None:
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    initial = state
    moves = []
    for _ in range(6):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            assert req is not None
            move = GameEngine.synthesize_bookkeeping_move(req, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move, trace_mode=True)
    final = state.model_copy(update={"winner": 1})
    with GameReplayDB(str(db_path), enforce_canonical_history=False) as db:
        db.store_game(
            game_id,
            initial,
            final,
            moves,
            metadata={"source": "selfplay", "termination_reason": "status:completed"},
        )


def test_export_closes_first_db_when_second_db_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opening db1 then hitting a missing db2 must close db1 deterministically before unwinding."""
    db1_path = tmp_path / "db1.db"
    _make_valid_db(db1_path, "g1")
    missing_path = tmp_path / "does_not_exist.db"
    out_path = tmp_path / "experimental_missing.npz"

    opened: list[GameReplayDB] = []
    real_open = replay_export._open_db_with_retry

    def tracking_open(path: str, *args, **kwargs):
        db = real_open(path, *args, **kwargs)
        opened.append(db)
        return db

    monkeypatch.setattr(replay_export, "_open_db_with_retry", tracking_open)

    closed_while_exc_alive = None
    try:
        replay_export.export_replay_dataset_multi(
            db_paths=[str(db1_path), str(missing_path)],
            board_type=BoardType.SQUARE8,
            num_players=2,
            output_path=str(out_path),
            register_with_manifest=False,
        )
    except FileNotFoundError:
        assert len(opened) == 1
        closed_while_exc_alive = opened[0]._closed
    else:
        pytest.fail("Expected FileNotFoundError for missing second database")

    assert closed_while_exc_alive is True


def test_export_closes_owned_db_when_pass_two_fails_on_bad_move_probs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception during Pass 2 encoding must deterministically close all owned GameReplayDB handles."""
    db_path = tmp_path / "bad_probs.db"
    _make_valid_db(db_path, "g_bad")
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute(
            "UPDATE game_moves SET move_probs = ? WHERE game_id = ? AND move_number = 0",
            (json.dumps({"not_a_real_move": -1.0}), "g_bad"),
        )

    out_path = tmp_path / "experimental_bad_probs.npz"
    opened: list[GameReplayDB] = []
    real_open = replay_export._open_db_with_retry

    def tracking_open(path: str, *args, **kwargs):
        db = real_open(path, *args, **kwargs)
        opened.append(db)
        return db

    monkeypatch.setattr(replay_export, "_open_db_with_retry", tracking_open)
    monkeypatch.setattr(
        replay_export,
        "first_good_copy",
        lambda copies, loaded, initial_state, moves, readers=None: (None, loaded, initial_state, moves),
    )

    closed_while_exc_alive = None
    try:
        replay_export.export_replay_dataset_multi(
            db_paths=[str(db_path)],
            board_type=BoardType.SQUARE8,
            num_players=2,
            output_path=str(out_path),
            register_with_manifest=False,
        )
    except ValueError as exc:
        assert "Bad move_probs" in str(exc)
        assert len(opened) == 1
        closed_while_exc_alive = opened[0]._closed
    else:
        pytest.fail("Expected ValueError for bad move_probs in Pass 2")

    assert closed_while_exc_alive is True


def test_export_does_not_close_caller_owned_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: caller-owned readers passed via readers= must remain open after export fails."""
    db_path = tmp_path / "caller_owned.db"
    _make_valid_db(db_path, "g_caller")
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute(
            "UPDATE game_moves SET move_probs = ? WHERE game_id = ? AND move_number = 0",
            (json.dumps({"not_a_real_move": -1.0}), "g_caller"),
        )
    out_path = tmp_path / "experimental_caller.npz"
    monkeypatch.setattr(
        replay_export,
        "first_good_copy",
        lambda copies, loaded, initial_state, moves, readers=None: (None, loaded, initial_state, moves),
    )

    with GameReplayDB(str(db_path), read_only=True) as reader:
        with pytest.raises(ValueError, match="Bad move_probs"):
            replay_export.export_replay_dataset_multi(
                db_paths=[str(db_path)],
                board_type=BoardType.SQUARE8,
                num_players=2,
                output_path=str(out_path),
                register_with_manifest=False,
                readers={str(db_path): reader},
            )
        assert reader._closed is False
