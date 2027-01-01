"""Regression tests for data-preservation and safety guards in scripts/merge_game_dbs.py."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import merge_game_dbs


def _build_valid_game(num_moves: int = 6):
    state = create_initial_state(BoardType.SQUARE8, 2)
    initial = state
    moves = []
    for _ in range(num_moves):
        valid = GameEngine.get_valid_moves(state, state.current_player)
        if valid:
            move = valid[0]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            assert req is not None
            move = GameEngine.synthesize_bookkeeping_move(req, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move, trace_mode=True)
    return initial, state, moves


def _make_rich_db(path: Path, game_id: str) -> Path:
    initial, final, moves = _build_valid_game(6)
    with GameReplayDB(str(path)) as db:
        db.store_game(
            game_id=game_id,
            initial_state=initial,
            final_state=final,
            moves=moves,
            choices=[
                {
                    "move_number": 0,
                    "choice_type": "line_order",
                    "player": 1,
                    "options": [{"id": "opt-a"}, {"id": "opt-b"}],
                    "selected": {"id": "opt-a"},
                    "reasoning": "highest territory gain",
                }
            ],
            metadata={"source": "selfplay"},
            store_history_entries=False,
        )
        with db._get_conn() as conn:
            conn.execute(
                """
                UPDATE game_moves
                SET move_probs = ?,
                    search_stats_json = ?,
                    heuristic_features = ?,
                    engine_eval = ?,
                    engine_depth = ?
                WHERE game_id = ? AND move_number = 0
                """,
                (
                    json.dumps({"place:0,0": 0.75, "place:1,1": 0.25}),
                    json.dumps({"visits": 128, "root_value": 0.42}),
                    b"\x01\x02\x03\x04",
                    0.35,
                    6,
                    game_id,
                ),
            )
    return path


def test_merge_preserves_move_probs_search_stats_heuristics_and_choices(tmp_path: Path) -> None:
    """Merging must preserve MCTS soft policy targets, search stats, heuristics, and game choices."""
    src_path = _make_rich_db(tmp_path / "src.db", "rich-game-1")
    out_path = tmp_path / "merged.db"

    with GameReplayDB(str(out_path)) as dest_db:
        stats = merge_game_dbs._merge_single_db(
            dest_db,
            str(src_path),
            store_history_entries=False,
            compress_states=True,
        )

    assert stats["merged"] == 1
    with GameReplayDB(str(out_path)) as merged_db:
        probs = merged_db.get_move_probs_batch(["rich-game-1"])
        assert probs.get("rich-game-1", {}).get(0) == {"place:0,0": 0.75, "place:1,1": 0.25}
        choices = merged_db.get_choices_at_move("rich-game-1", 0)
        assert len(choices) == 1
        assert choices[0]["choice_type"] == "line_order"
        assert choices[0]["selected"] == {"id": "opt-a"}
        assert choices[0]["reasoning"] == "highest territory gain"

    with closing(sqlite3.connect(str(out_path))) as conn:
        row = conn.execute(
            """
            SELECT search_stats_json, heuristic_features, engine_eval, engine_depth
            FROM game_moves
            WHERE game_id = 'rich-game-1' AND move_number = 0
            """
        ).fetchone()
        assert row is not None
        assert json.loads(row[0]) == {"visits": 128, "root_value": 0.42}
        assert row[1] == b"\x01\x02\x03\x04"
        assert row[2] == pytest.approx(0.35)
        assert row[3] == 6


@pytest.mark.parametrize("via_symlink", [False, True])
def test_main_refuses_output_aliasing_source_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    via_symlink: bool,
) -> None:
    """Passing --output pointing to one of the --db inputs must fail before mutating the source."""
    src = _make_rich_db(tmp_path / "same.db", "self-game-1")
    output = tmp_path / "alias.db" if via_symlink else src
    if via_symlink:
        output.symlink_to(src)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "merge_game_dbs.py",
            "--db",
            str(src),
            "--output",
            str(output),
            "--on-conflict",
            "rename",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        merge_game_dbs.main()

    assert exc_info.value.code == 2
    assert "source" in capsys.readouterr().err.lower()
    with closing(sqlite3.connect(str(src))) as conn:
        assert conn.execute("SELECT COUNT(*) FROM games").fetchone()[0] == 1


def test_main_refuses_empty_output_db_beside_nonempty_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An existing 0-byte --output beside a non-empty -wal must be refused without deleting -wal."""
    src = _make_rich_db(tmp_path / "src.db", "wal-guard-1")
    output = tmp_path / "out.db"
    output.write_bytes(b"")
    wal = Path(f"{output}-wal")
    wal_payload = b"UNCHECKPOINTED-WAL-DATA"
    wal.write_bytes(wal_payload)

    monkeypatch.setattr(
        sys,
        "argv",
        ["merge_game_dbs.py", "--db", str(src), "--output", str(output)],
    )
    with pytest.raises(SystemExit) as exc_info:
        merge_game_dbs.main()

    assert exc_info.value.code == 2
    assert "-wal" in capsys.readouterr().err.lower()
    assert wal.exists()
    assert wal.read_bytes() == wal_payload
