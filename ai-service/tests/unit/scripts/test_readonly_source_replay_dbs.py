"""Regression tests ensuring read-only source DBs work in merge/export/distill/reanalyze scripts."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import (
    distill_to_nnue,
    export_replay_dataset_parallel,
    merge_game_dbs,
    reanalyze_replay_dataset,
)


def _create_readonly_source_db(tmp_path: Path, name: str = "src.db") -> tuple[Path, Path]:
    ro_dir = tmp_path / "readonly_sources"
    ro_dir.mkdir(exist_ok=True)
    db_path = ro_dir / name

    initial = state = create_initial_state(BoardType.SQUARE8, num_players=2)
    moves = []
    for _ in range(6):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            move = GameEngine.synthesize_bookkeeping_move(req, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move)

    with GameReplayDB(str(db_path), journal_mode="DELETE") as db:
        db.store_game(
            game_id="ro-game-1",
            initial_state=initial,
            final_state=state,
            moves=moves,
            metadata={"source": "selfplay", "game_status": "completed"},
            store_history_entries=False,
        )
        with db._get_conn() as conn:
            conn.execute("UPDATE games SET game_status = 'completed' WHERE game_id = 'ro-game-1'")

    return ro_dir, db_path


@pytest.fixture
def readonly_source_db(tmp_path: Path):
    ro_dir, db_path = _create_readonly_source_db(tmp_path)
    os.chmod(db_path, 0o444)
    os.chmod(ro_dir, 0o555)
    try:
        yield db_path
    finally:
        os.chmod(ro_dir, 0o755)
        os.chmod(db_path, 0o644)


def test_merge_single_db_reads_readonly_source(readonly_source_db: Path, tmp_path: Path) -> None:
    dest_path = tmp_path / "merged.db"
    with GameReplayDB(str(dest_path)) as dest_db:
        stats = merge_game_dbs._merge_single_db(
            dest_db,
            str(readonly_source_db),
            store_history_entries=False,
            compress_states=False,
        )
    assert stats["merged"] == 1
    assert stats["errors"] == 0


def test_parallel_export_load_games_reads_readonly_source(readonly_source_db: Path) -> None:
    games = export_replay_dataset_parallel.load_games_from_db(
        [str(readonly_source_db)],
        board_type="square8",
        num_players=2,
        require_completed=False,
        strict_sources=True,
    )
    assert len(games) == 1
    assert games[0]["game_id"] == "ro-game-1"


def test_distill_count_available_positions_reads_readonly_source(readonly_source_db: Path) -> None:
    count = distill_to_nnue.count_available_positions([str(readonly_source_db)], BoardType.SQUARE8)
    assert count == 6


def test_reanalyze_opens_readonly_source_and_closes_db(
    readonly_source_db: Path, tmp_path: Path
) -> None:
    opened: list[tuple[bool, GameReplayDB]] = []
    real_cls = reanalyze_replay_dataset.GameReplayDB

    def tracking_open(*args, **kwargs):
        db = real_cls(*args, **kwargs)
        opened.append((bool(kwargs.get("read_only", False)), db))
        return db

    with (
        patch.object(reanalyze_replay_dataset, "GameReplayDB", side_effect=tracking_open),
        patch.object(reanalyze_replay_dataset, "_build_encoder", return_value=object()),
    ):
        reanalyze_replay_dataset.reanalyze_replay_dataset(
            db_path=str(readonly_source_db),
            board_type=BoardType.SQUARE8,
            num_players=2,
            output_path=str(tmp_path / "out.npz"),
            min_moves=999,
            require_completed=False,
        )

    assert len(opened) == 1
    read_only_flag, db_instance = opened[0]
    assert read_only_flag is True
    assert db_instance._closed is True
