"""Regression tests for distill_to_nnue read-only counting and reanalyze DB closing."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import distill_to_nnue, reanalyze_replay_dataset


def _create_source_db(db_path: Path) -> None:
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


def test_distill_count_available_positions_reads_readonly_source(tmp_path: Path) -> None:
    ro_dir = tmp_path / "readonly_sources"
    ro_dir.mkdir()
    db_path = ro_dir / "src.db"
    _create_source_db(db_path)

    os.chmod(db_path, 0o444)
    os.chmod(ro_dir, 0o555)
    try:
        count = distill_to_nnue.count_available_positions([str(db_path)], BoardType.SQUARE8)
    finally:
        os.chmod(ro_dir, 0o755)
        os.chmod(db_path, 0o644)

    assert count == 6


def test_reanalyze_closes_replay_db(tmp_path: Path) -> None:
    db_path = tmp_path / "reanalyze_src.db"
    _create_source_db(db_path)

    opened: list[GameReplayDB] = []
    real_cls = reanalyze_replay_dataset.GameReplayDB

    def tracking_open(*args, **kwargs):
        db = real_cls(*args, **kwargs)
        opened.append(db)
        return db

    with (
        patch.object(reanalyze_replay_dataset, "GameReplayDB", side_effect=tracking_open),
        patch.object(reanalyze_replay_dataset, "_build_encoder", return_value=object()),
    ):
        reanalyze_replay_dataset.reanalyze_replay_dataset(
            db_path=str(db_path),
            board_type=BoardType.SQUARE8,
            num_players=2,
            output_path=str(tmp_path / "out.npz"),
            min_moves=999,
            require_completed=False,
        )

    assert len(opened) == 1
    assert opened[0]._closed is True
