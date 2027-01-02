"""Regression tests for hex8 board parsing, JSON import, and cyclic-symlink safety in check_ts_python_replay_parity."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from app.db.game_replay import GameReplayDB, _compute_state_hash
from app.models import BoardType, GamePhase, GameStatus
from app.training.initial_state import create_initial_state
from scripts import check_ts_python_replay_parity as parity


def test_parse_board_type_supports_hex8_and_rejects_unknown() -> None:
    """_parse_board_type must recognize hex8/hex and raise ValueError on unknown names."""
    assert parity._parse_board_type("square8") == BoardType.SQUARE8
    assert parity._parse_board_type("square19") == BoardType.SQUARE19
    assert parity._parse_board_type("hex8") == BoardType.HEX8
    assert parity._parse_board_type("HEX8") == BoardType.HEX8
    assert parity._parse_board_type("hexagonal") == BoardType.HEXAGONAL
    assert parity._parse_board_type("hex") == BoardType.HEXAGONAL

    with pytest.raises(ValueError, match="Unsupported board type"):
        parity._parse_board_type("unknown_board")

    with pytest.raises(ValueError, match="Unsupported board type"):
        parity._parse_board_type("")


def test_hex8_game_record_json_import_replays_on_hex8_not_square8(tmp_path: Path) -> None:
    """A hex8 GameRecord JSON import (no initial_state) must reconstruct and replay on BoardType.HEX8."""
    expected_initial = create_initial_state(BoardType.HEX8, 2)
    expected_hash = _compute_state_hash(expected_initial)

    # Negative cube coordinate (-1, 0, 1) is legal on hex8 and impossible on square8.
    record = {
        "id": "hex8-golden-1",
        "boardType": "hex8",
        "numPlayers": 2,
        "players": [
            {"playerNumber": 1, "playerType": "ai"},
            {"playerNumber": 2, "playerType": "ai"},
        ],
        "moves": [
            {
                "id": "m1",
                "type": "place_ring",
                "player": 1,
                "phase": "ring_placement",
                "turn": 0,
                "to": {"x": -1, "y": 0, "z": 1},
                "placementCount": 1,
                "moveNumber": 1,
            }
        ],
    }
    json_path = tmp_path / "hex8_golden.json"
    json_path.write_text(json.dumps(record), encoding="utf-8")

    with contextlib.ExitStack() as stack:
        db_path, game_id = parity.import_json_to_temp_db(str(json_path), cleanup=stack)
        # read_only_snapshot=True never synthesizes an opening inside GameReplayDB,
        # exercising check_ts_python_replay_parity._parse_board_type().
        with contextlib.closing(GameReplayDB(str(db_path), read_only_snapshot=True)) as db:
            initial_summary = parity.summarize_python_initial_state(db, game_id)
            assert initial_summary.state_hash == expected_hash

            k0_state = parity._get_python_state_for_ts_k(db, game_id, 0, 1)
            assert k0_state is not None
            assert k0_state.board.type == BoardType.HEX8

            summaries = parity.replay_python_post_move_summaries(db, game_id)
            assert 0 in summaries


def test_import_json_rejects_non_dict_root_and_preserves_turn_zero(tmp_path: Path) -> None:
    """Non-dict JSON roots must raise ValueError (not AttributeError) and explicit turn=0 must not be clobbered."""
    bad_json = tmp_path / "list_root.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ValueError, match="Unrecognized JSON format"):
        parity.import_json_to_temp_db(str(bad_json))

    # Move index 1 explicitly specifies turn=0; falsy 0 must be preserved instead of replaced with index 1.
    record = {
        "id": "turn-zero-game",
        "boardType": "square8",
        "numPlayers": 2,
        "moves": [
            {"id": "m1", "type": "place_ring", "player": 1, "turn": 0, "to": {"x": 0, "y": 0}},
            {"id": "m2", "type": "move_stack", "player": 1, "turn": 0, "from": {"x": 0, "y": 0}, "to": {"x": 0, "y": 1}},
        ],
    }
    good_json = tmp_path / "turn_zero.json"
    good_json.write_text(json.dumps(record), encoding="utf-8")

    with contextlib.ExitStack() as stack:
        db_path, game_id = parity.import_json_to_temp_db(str(good_json), cleanup=stack)
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            turns = [
                row[0]
                for row in conn.execute(
                    "SELECT turn_number FROM game_moves WHERE game_id = ? ORDER BY move_number",
                    (game_id,),
                ).fetchall()
            ]
    assert turns == [0, 0]


def test_find_dbs_skips_cyclic_symlink_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cyclic symlink search root must not abort find_dbs() before scanning remaining roots."""
    (tmp_path / "data").mkdir(parents=True)
    loop_root = tmp_path / "data" / "games"
    loop_root.symlink_to(loop_root)

    good_dir = tmp_path / "ai-service" / "data" / "games"
    good_dir.mkdir(parents=True)
    good_db = good_dir / "valid.db"
    good_db.write_bytes(b"sqlite")

    monkeypatch.setattr(parity, "REPO_ROOT", tmp_path)
    found = parity.find_dbs()
    assert good_db.resolve() in {p.resolve() for p in found}


def test_cli_entrypoint_runs_without_pythonpath_from_ai_service_and_repo_root() -> None:
    """Running the documented CLI command without PYTHONPATH must not fail with ModuleNotFoundError."""
    ai_service_root = Path(__file__).resolve().parents[3]
    repo_root = ai_service_root.parent
    script_rel = Path("scripts") / "check_ts_python_replay_parity.py"
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    for cwd, target in (
        (ai_service_root, str(script_rel)),
        (repo_root, str(Path("ai-service") / script_rel)),
    ):
        proc = subprocess.run(
            [sys.executable, target, "--help"],
            cwd=cwd,
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"cwd={cwd} rc={proc.returncode} stderr={proc.stderr}"
        assert "--db" in proc.stdout


def test_import_json_preserves_winner_seed_outcome_and_passes_recorded_outcome_check(
    tmp_path: Path,
) -> None:
    """--json import must preserve winner, rng_seed, and termination_reason so canonical outcome checks match."""
    record = {
        "id": "won-json-game",
        "boardType": "square8",
        "numPlayers": 2,
        "winner": 1,
        "outcome": "ring_elimination",
        "rngSeed": 42,
        "players": [
            {"playerNumber": 1, "playerType": "ai"},
            {"playerNumber": 2, "playerType": "ai"},
        ],
        "moves": [
            {"id": "m1", "type": "place_ring", "player": 1, "turn": 0, "to": {"x": 0, "y": 0}},
        ],
    }
    json_path = tmp_path / "won_game.json"
    json_path.write_text(json.dumps(record), encoding="utf-8")

    with contextlib.ExitStack() as stack:
        db_path, game_id = parity.import_json_to_temp_db(str(json_path), cleanup=stack)
        with contextlib.closing(GameReplayDB(str(db_path), read_only_snapshot=True)) as db:
            meta = db.get_game_metadata(game_id)
    assert meta is not None
    assert meta["winner"] == 1
    assert meta["rng_seed"] == 42
    assert meta["termination_reason"] == "ring_elimination"
    assert meta["game_status"] == "completed"

    final_summary = parity.StateSummary(
        move_index=0,
        current_player=1,
        current_phase="game_over",
        game_status="completed",
        state_hash="abc",
        winner=1,
    )
    assert parity.recorded_outcome_mismatches(meta, final_summary) == []


def test_summarize_python_state_populates_winner(tmp_path: Path) -> None:
    """summarize_python_state must populate StateSummary.winner from the reconstructed state."""
    completed = create_initial_state(BoardType.SQUARE8, 2).model_copy(
        update={
            "game_status": GameStatus.COMPLETED,
            "current_phase": GamePhase.GAME_OVER,
            "winner": 2,
        }
    )

    class _StubDB:
        def get_state_at_move(self, game_id: str, move_index: int):
            return completed

    summary = parity.summarize_python_state(_StubDB(), "won-game", 0)  # type: ignore[arg-type]
    assert summary.winner == 2
    assert summary.game_status == "completed"


def test_import_json_loadable_scenario_defaults_status_reads_selfplay_meta_and_rejects_bool_winner(
    tmp_path: Path,
) -> None:
    """LoadableScenario active initial state must not clobber game_status, and bool winner must not become 1."""
    scenario = {
        "id": "scenario-meta-check",
        "boardType": "square8",
        "playerCount": 2,
        "state": {"gameStatus": "active", "rngSeed": 77},
        "selfPlayMeta": {
            "winner": 2,
            "moves": [{"id": "m1", "type": "place_ring", "player": 1, "turn": 0, "to": {"x": 0, "y": 0}}],
        },
    }
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")

    bool_record = {
        "id": "bool-winner-check",
        "boardType": "square8",
        "numPlayers": 2,
        "winner": True,
        "rngSeed": False,
        "moves": [{"id": "m1", "type": "place_ring", "player": 1, "turn": 0, "to": {"x": 0, "y": 0}}],
    }
    bool_path = tmp_path / "bool_winner.json"
    bool_path.write_text(json.dumps(bool_record), encoding="utf-8")

    with contextlib.ExitStack() as stack:
        db_path, game_id = parity.import_json_to_temp_db(str(scenario_path), cleanup=stack)
        with contextlib.closing(GameReplayDB(str(db_path), read_only_snapshot=True)) as db:
            meta = db.get_game_metadata(game_id)
        assert meta is not None
        assert meta["game_status"] == "completed"
        assert meta["winner"] == 2
        assert meta["rng_seed"] == 77

        db_path_bool, game_id_bool = parity.import_json_to_temp_db(str(bool_path), cleanup=stack)
        with contextlib.closing(GameReplayDB(str(db_path_bool), read_only_snapshot=True)) as db:
            meta_bool = db.get_game_metadata(game_id_bool)
        assert meta_bool is not None
        assert meta_bool["winner"] is None
        assert meta_bool["rng_seed"] is None
