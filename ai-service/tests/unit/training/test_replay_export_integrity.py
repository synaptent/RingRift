"""Regression tests for data integrity and lifecycle bugs in app.training.replay_export."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.db.game_replay import GameReplayDB
from app.db.move_data_validator import MoveDataValidationError, MoveDataValidator
from app.game_engine import GameEngine
from app.models import (
    BoardState,
    BoardType,
    GameStatus,
    LineInfo,
    MarkerInfo,
    Position,
    RingStack,
    Territory,
)
from app.training import replay_export
from app.training.initial_state import create_initial_state


def _play_completed_square8_game() -> tuple:
    """Generate a short, deterministic, rules-valid completed square8 2p game."""
    state = create_initial_state(BoardType.SQUARE8, 2)
    initial_state = state.model_copy(deep=True)
    moves = []
    for _ in range(400):
        if state.game_status != GameStatus.ACTIVE:
            break
        valid = GameEngine.get_valid_moves(state, state.current_player)
        if not valid:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            assert req is not None
            move = GameEngine.synthesize_bookkeeping_move(req, state)
        else:
            move = valid[0]
        moves.append(move)
        state = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
    assert state.game_status == GameStatus.COMPLETED
    assert state.winner in (1, 2)
    return initial_state, moves, state


def _create_single_game_db(db_path: Path, *, game_id: str = "g1") -> None:
    initial_state, moves, final_state = _play_completed_square8_game()
    with GameReplayDB(str(db_path)) as db:
        db.store_game(
            game_id=game_id,
            initial_state=initial_state,
            final_state=final_state,
            moves=moves,
            metadata={"source": "selfplay", "termination_reason": "status:completed"},
        )


def test_normalize_hex_board_size_preserves_all_board_fields() -> None:
    """Normalizing legacy hex size 13 -> 25 must not drop markers, collapsed spaces, or territories."""
    pos = Position(x=0, y=0, z=0)
    board = BoardState(
        type=BoardType.HEXAGONAL,
        size=13,
        stacks={
            "0,0,0": RingStack(
                position=pos,
                rings=[1],
                stackHeight=1,
                capHeight=1,
                controllingPlayer=1,
            )
        },
        markers={
            "1,-1,0": MarkerInfo(
                player=2,
                position=Position(x=1, y=-1, z=0),
                type="regular",
            )
        },
        collapsedSpaces={"-1,1,0": 1},
        eliminatedRings={"1": 2},
        formedLines=[
            LineInfo(
                positions=[pos, Position(x=1, y=-1, z=0)],
                player=1,
                length=2,
                direction=Position(x=1, y=-1, z=0),
            )
        ],
        territories={
            "t1": Territory(
                spaces=[Position(x=-1, y=1, z=0)],
                controllingPlayer=1,
                isDisconnected=False,
            )
        },
    )

    normalized = replay_export._normalize_hex_board_size(board)

    assert normalized.size == 25
    assert normalized.stacks == board.stacks
    assert normalized.markers == board.markers
    assert normalized.collapsed_spaces == board.collapsed_spaces
    assert normalized.eliminated_rings == board.eliminated_rings
    assert normalized.formed_lines == board.formed_lines
    assert normalized.territories == board.territories


def test_export_closes_owned_db_connections_on_normal_exit_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """export_replay_dataset_multi must close every GameReplayDB it opens, never caller-owned readers."""
    db1_path = tmp_path / "db1.db"
    db2_path = tmp_path / "db2.db"
    db1_path.write_bytes(b"")
    db2_path.write_bytes(b"")

    opened: list[MagicMock] = []

    def _fake_open(path: str, **_kwargs: object) -> MagicMock:
        mock_db = MagicMock(name=f"db:{Path(path).name}")
        mock_db.unreadable_games = {}
        mock_db.get_game_count.return_value = 0
        mock_db.iterate_games_with_probs.return_value = iter(())
        opened.append(mock_db)
        return mock_db

    ok_validation = MagicMock(
        invalid_count=0,
        has_any_move_data=True,
        has_inline_moves=False,
        has_game_moves_table=True,
    )
    bad_validation = MagicMock(
        invalid_count=2,
        has_any_move_data=True,
        has_inline_moves=False,
        has_game_moves_table=True,
    )

    monkeypatch.setattr(replay_export, "_open_db_with_retry", _fake_open)
    monkeypatch.setattr(
        replay_export,
        "build_encoder",
        lambda *_args, **_kwargs: MagicMock(),
    )

    # 1. Normal exit (no matching games -> returns False): owned DB must be closed.
    monkeypatch.setattr(
        MoveDataValidator,
        "validate_database",
        staticmethod(lambda *_args, **_kwargs: ok_validation),
    )
    published = replay_export.export_replay_dataset_multi(
        [str(db1_path)],
        BoardType.SQUARE8,
        2,
        str(tmp_path / "experimental_empty.npz"),
        register_with_manifest=False,
    )
    assert published is False
    assert len(opened) == 1
    assert opened[0].close.call_count == 1

    # 2. Error on second DB after opening first DB: both owned DBs must be closed.
    opened.clear()
    validations = iter([ok_validation, bad_validation])
    monkeypatch.setattr(
        MoveDataValidator,
        "validate_database",
        staticmethod(lambda *_args, **_kwargs: next(validations)),
    )
    with pytest.raises(MoveDataValidationError):
        replay_export.export_replay_dataset_multi(
            [str(db1_path), str(db2_path)],
            BoardType.SQUARE8,
            2,
            str(tmp_path / "experimental_fail.npz"),
            fail_on_orphans=True,
            register_with_manifest=False,
        )
    assert len(opened) == 2
    assert all(db.close.call_count == 1 for db in opened)

    # 3. Duplicate db_paths entry closes every opened handle (including overwritten dict entries).
    opened.clear()
    monkeypatch.setattr(
        MoveDataValidator,
        "validate_database",
        staticmethod(lambda *_args, **_kwargs: ok_validation),
    )
    replay_export.export_replay_dataset_multi(
        [str(db1_path), str(db1_path)],
        BoardType.SQUARE8,
        2,
        str(tmp_path / "experimental_dup.npz"),
        register_with_manifest=False,
    )
    assert len(opened) == 2
    assert all(db.close.call_count == 1 for db in opened)

    # 4. Caller-supplied readers must NOT be closed by export_replay_dataset_multi.
    caller_reader = MagicMock(name="caller_reader")
    caller_reader.unreadable_games = {}
    caller_reader.get_game_count.return_value = 0
    caller_reader.iterate_games_with_probs.return_value = iter(())
    monkeypatch.setattr(
        MoveDataValidator,
        "validate_database",
        staticmethod(lambda *_args, **_kwargs: ok_validation),
    )
    replay_export.export_replay_dataset_multi(
        [str(db1_path)],
        BoardType.SQUARE8,
        2,
        str(tmp_path / "experimental_readers.npz"),
        register_with_manifest=False,
        readers={str(db1_path): caller_reader},
    )
    assert caller_reader.close.call_count == 0


def test_export_handles_null_and_invalid_opponent_elo_columns(tmp_path: Path) -> None:
    """SQL NULL or non-numeric opponent_elo/model_elo columns must not crash export."""
    db_path = tmp_path / "null_elo.db"
    _create_single_game_db(db_path, game_id="null-elo-game")

    # Add optional opponent_elo and model_elo columns with SQL NULL values.
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("ALTER TABLE games ADD COLUMN opponent_elo REAL")
        conn.execute("ALTER TABLE games ADD COLUMN model_elo REAL")
        conn.execute("UPDATE games SET opponent_elo = NULL, model_elo = NULL")
        conn.commit()
    finally:
        conn.close()

    out_path = tmp_path / "experimental_null_elo.npz"
    published = replay_export.export_replay_dataset_multi(
        [str(db_path)],
        BoardType.SQUARE8,
        2,
        str(out_path),
        register_with_manifest=False,
    )

    assert published is True
    with np.load(out_path, allow_pickle=True) as data:
        assert len(data["opponent_elo"]) > 0
        assert np.all(data["opponent_elo"] == pytest.approx(1500.0))

    # Non-numeric opponent_elo must fall back to model_elo, and valid numeric values are preserved.
    assert replay_export._parse_optional_elo("not-a-number", 1725.5, default=1500.0) == pytest.approx(1725.5)
    assert replay_export._parse_optional_elo(float("nan"), True, None, default=1500.0) == pytest.approx(1500.0)
    assert replay_export._parse_optional_elo(1840, 1600, default=1500.0) == pytest.approx(1840.0)


def test_export_full_heuristics_none_fallback_uses_49_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When full_heuristics=True and an extractor returns None, fallback zeros must be 49-dim."""
    db_path = tmp_path / "heuristics.db"
    _create_single_game_db(db_path, game_id="heuristics-game")

    call_count = {"n": 0}

    def _flaky_full_extractor(*_args: object, **_kwargs: object) -> np.ndarray | None:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return None
        return np.ones(replay_export.NUM_HEURISTIC_FEATURES_FULL, dtype=np.float32)

    monkeypatch.setattr(replay_export, "HAS_HEURISTIC_EXTRACTOR", True)
    monkeypatch.setattr(replay_export, "HAS_FULL_HEURISTIC_EXTRACTOR", True)
    monkeypatch.setattr(replay_export, "extract_full_heuristic_features", _flaky_full_extractor)

    out_path = tmp_path / "experimental_full_heuristics.npz"
    published = replay_export.export_replay_dataset_multi(
        [str(db_path)],
        BoardType.SQUARE8,
        2,
        str(out_path),
        include_heuristics=True,
        full_heuristics=True,
        register_with_manifest=False,
    )

    assert published is True
    with np.load(out_path, allow_pickle=True) as data:
        heuristics = data["heuristics"]
        assert heuristics.ndim == 2
        assert heuristics.shape[1] == replay_export.NUM_HEURISTIC_FEATURES_FULL
        assert np.all(heuristics[0] == 0.0)
        if heuristics.shape[0] > 1:
            assert np.all(heuristics[1] == 1.0)
