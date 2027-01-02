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


@pytest.mark.parametrize(
    "source_numbers",
    [
        [1, 2, 3, 4, 5, 6],
        [10, 20, 30, 40, 50, 60],
    ],
)
def test_merge_remaps_one_based_and_gapped_move_numbers_for_extras_and_choices(
    tmp_path: Path, source_numbers: list[int]
) -> None:
    """Extras and choices from 1-based or gapped source move_numbers must land on 0..n-1 positions."""
    src_path = _make_rich_db(tmp_path / "src_non_zero.db", "offset-game-1")
    first_src, last_src = source_numbers[0], source_numbers[-1]

    # Renumber source game_moves and game_choices to 1-based or gapped numbering,
    # and place extras + choices on both the first and last source move.
    with closing(sqlite3.connect(str(src_path))) as conn, conn:
        # Shift to negative temp numbers first to avoid UNIQUE(game_id, move_number) collisions.
        for idx in range(len(source_numbers)):
            conn.execute(
                "UPDATE game_moves SET move_number = ? WHERE game_id = ? AND move_number = ?",
                (-(idx + 1), "offset-game-1", idx),
            )
        for idx, new_num in enumerate(source_numbers):
            conn.execute(
                "UPDATE game_moves SET move_number = ? WHERE game_id = ? AND move_number = ?",
                (new_num, "offset-game-1", -(idx + 1)),
            )
        conn.execute(
            """
            UPDATE game_moves
            SET move_probs = ?,
                search_stats_json = ?,
                heuristic_features = ?,
                engine_eval = ?,
                engine_depth = ?
            WHERE game_id = ? AND move_number = ?
            """,
            (
                json.dumps({"place:2,2": 1.0}),
                json.dumps({"visits": 64, "root_value": -0.1}),
                b"\x09\x08\x07\x06",
                -0.25,
                4,
                "offset-game-1",
                last_src,
            ),
        )
        conn.execute(
            "UPDATE game_choices SET move_number = ? WHERE game_id = ? AND move_number = 0",
            (first_src, "offset-game-1"),
        )
        conn.execute(
            """
            INSERT INTO game_choices
                (game_id, move_number, choice_type, player, options_json, selected_option_json, ai_reasoning)
            VALUES (?, ?, 'region_order', 2, '[{"id":"r1"}]', '{"id":"r1"}', 'last move choice')
            """,
            ("offset-game-1", last_src),
        )

    out_path = tmp_path / "merged_remapped.db"
    with GameReplayDB(str(out_path)) as dest_db:
        stats = merge_game_dbs._merge_single_db(
            dest_db,
            str(src_path),
            store_history_entries=False,
            compress_states=True,
        )

    assert stats["merged"] == 1
    assert stats["errors"] == 0
    with GameReplayDB(str(out_path)) as merged_db:
        probs = merged_db.get_move_probs_batch(["offset-game-1"]).get("offset-game-1", {})
        assert probs.get(0) == {"place:0,0": 0.75, "place:1,1": 0.25}
        assert probs.get(5) == {"place:2,2": 1.0}
        assert 1 not in probs
        assert first_src not in probs or first_src == 0
        assert last_src not in probs

        first_choices = merged_db.get_choices_at_move("offset-game-1", 0)
        assert len(first_choices) == 1
        assert first_choices[0]["choice_type"] == "line_order"
        last_choices = merged_db.get_choices_at_move("offset-game-1", 5)
        assert len(last_choices) == 1
        assert last_choices[0]["choice_type"] == "region_order"
        assert last_choices[0]["reasoning"] == "last move choice"

    with closing(sqlite3.connect(str(out_path))) as conn:
        row_first = conn.execute(
            "SELECT search_stats_json, heuristic_features, engine_eval, engine_depth "
            "FROM game_moves WHERE game_id = 'offset-game-1' AND move_number = 0"
        ).fetchone()
        row_last = conn.execute(
            "SELECT search_stats_json, heuristic_features, engine_eval, engine_depth "
            "FROM game_moves WHERE game_id = 'offset-game-1' AND move_number = 5"
        ).fetchone()
        assert row_first is not None and json.loads(row_first[0]) == {"visits": 128, "root_value": 0.42}
        assert row_first[1] == b"\x01\x02\x03\x04"
        assert row_last is not None and json.loads(row_last[0]) == {"visits": 64, "root_value": -0.1}
        assert row_last[1] == b"\x09\x08\x07\x06"
        assert row_last[2] == pytest.approx(-0.25)
        assert row_last[3] == 4


def test_merge_refuses_game_when_move_row_count_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If game_moves row count disagrees with loaded moves, merge must refuse the game."""
    src_path = _make_rich_db(tmp_path / "src_mismatch.db", "mismatch-game-1")
    out_path = tmp_path / "merged_mismatch.db"

    real_iterate = GameReplayDB.iterate_games

    def _truncated_iterate(self, *args, **kwargs):
        for meta, initial_state, moves in real_iterate(self, *args, **kwargs):
            yield meta, initial_state, moves[:-1]

    monkeypatch.setattr(GameReplayDB, "iterate_games", _truncated_iterate)

    with GameReplayDB(str(out_path)) as dest_db:
        stats = merge_game_dbs._merge_single_db(
            dest_db,
            str(src_path),
            store_history_entries=False,
            compress_states=True,
        )
        assert dest_db.get_game_metadata("mismatch-game-1") is None

    assert stats["merged"] == 0
    assert stats["errors"] == 1


def test_merge_refuses_game_when_choice_references_unmapped_move_number(tmp_path: Path) -> None:
    """A choice referencing a move_number absent from game_moves must refuse the game."""
    src_path = _make_rich_db(tmp_path / "src_bad_choice.db", "bad-choice-game-1")
    with closing(sqlite3.connect(str(src_path))) as conn, conn:
        conn.execute(
            "UPDATE game_choices SET move_number = 99 WHERE game_id = 'bad-choice-game-1'"
        )

    out_path = tmp_path / "merged_bad_choice.db"
    with GameReplayDB(str(out_path)) as dest_db:
        stats = merge_game_dbs._merge_single_db(
            dest_db,
            str(src_path),
            store_history_entries=False,
            compress_states=True,
        )
        assert dest_db.get_game_metadata("bad-choice-game-1") is None

    assert stats["merged"] == 0
    assert stats["errors"] == 1


def test_merge_refuses_game_when_extra_update_hits_zero_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If an UPDATE in _copy_move_extras misses its destination row, merge must fail and clean up."""
    src_path = _make_rich_db(tmp_path / "src_miss_update.db", "miss-update-game-1")
    out_path = tmp_path / "merged_miss_update.db"

    # Direct unit check: updating a nonexistent destination move_number raises ValueError.
    with GameReplayDB(str(out_path)) as dest_db, pytest.raises(ValueError, match="move_number=99"):
        merge_game_dbs._copy_move_extras(
            dest_db,
            "miss-update-game-1",
            ("engine_eval",),
            [(99, (0.5,))],
        )

    # End-to-end check: if extras include a missing destination row, merge refuses & deletes the game.
    real_load = merge_game_dbs._load_move_extras_and_mapping

    def _bad_mapping(src_db, game_id, columns, expected_moves):
        mapping, extras = real_load(src_db, game_id, columns, expected_moves)
        extras.append((99, tuple(None for _ in columns)))
        return mapping, extras

    monkeypatch.setattr(merge_game_dbs, "_load_move_extras_and_mapping", _bad_mapping)

    with GameReplayDB(str(out_path)) as dest_db:
        stats = merge_game_dbs._merge_single_db(
            dest_db,
            str(src_path),
            store_history_entries=False,
            compress_states=True,
        )
        assert dest_db.get_game_metadata("miss-update-game-1") is None

    assert stats["merged"] == 0
    assert stats["errors"] == 1


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_main_refuses_symlinked_empty_output_beside_target_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    suffix: str,
) -> None:
    """A symlinked 0-byte --output beside a target -wal/-journal must fail without deleting it."""
    src = _make_rich_db(tmp_path / "src.db", "symlink-out-guard-1")
    target_dir = tmp_path / "target"
    link_dir = tmp_path / "link"
    target_dir.mkdir()
    link_dir.mkdir()

    real_output = target_dir / "real_out.db"
    real_output.write_bytes(b"")
    sidecar = Path(f"{real_output}{suffix}")
    payload = b"UNCHECKPOINTED-TARGET-DATA"
    sidecar.write_bytes(payload)

    alias_output = link_dir / "alias_out.db"
    alias_output.symlink_to(real_output)

    monkeypatch.setattr(
        sys,
        "argv",
        ["merge_game_dbs.py", "--db", str(src), "--output", str(alias_output)],
    )
    with pytest.raises(SystemExit) as exc_info:
        merge_game_dbs.main()

    assert exc_info.value.code == 2
    assert suffix in capsys.readouterr().err.lower()
    assert sidecar.exists()
    assert sidecar.read_bytes() == payload


def test_main_refuses_symlinked_empty_source_beside_target_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A symlinked 0-byte --db source beside a target -wal must fail before creating --output."""
    target_dir = tmp_path / "target"
    link_dir = tmp_path / "link"
    target_dir.mkdir()
    link_dir.mkdir()

    real_src = target_dir / "real_src.db"
    real_src.write_bytes(b"")
    wal = Path(f"{real_src}-wal")
    payload = b"UNCHECKPOINTED-SRC-WAL"
    wal.write_bytes(payload)

    alias_src = link_dir / "alias_src.db"
    alias_src.symlink_to(real_src)
    output = tmp_path / "out.db"

    monkeypatch.setattr(
        sys,
        "argv",
        ["merge_game_dbs.py", "--db", str(alias_src), "--output", str(output)],
    )
    with pytest.raises(SystemExit) as exc_info:
        merge_game_dbs.main()

    assert exc_info.value.code == 2
    assert "-wal" in capsys.readouterr().err.lower()
    assert wal.exists()
    assert wal.read_bytes() == payload
    assert not output.exists()


def test_main_refuses_directory_output_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Passing an existing directory as --output must exit cleanly with code 2."""
    src = _make_rich_db(tmp_path / "src.db", "dir-out-guard-1")
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()

    monkeypatch.setattr(
        sys,
        "argv",
        ["merge_game_dbs.py", "--db", str(src), "--output", str(out_dir)],
    )
    with pytest.raises(SystemExit) as exc_info:
        merge_game_dbs.main()

    assert exc_info.value.code == 2
    assert "directory" in capsys.readouterr().err.lower()
