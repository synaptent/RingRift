"""Check the pool builder against the parity CLI using synthetic games only."""

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import (
    build_canonical_training_pool_db as pool,
    check_ts_python_replay_parity as parity,
)


def source(path, *ids):
    initial = state = create_initial_state(BoardType.SQUARE8, num_players=2)
    moves = []
    for _ in range(5):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        move = legal[0] if legal else GameEngine.synthesize_bookkeeping_move(
            GameEngine.get_phase_requirement(state, state.current_player), state
        )
        moves.append(move)
        state = GameEngine.apply_move(state, move)
    with GameReplayDB(str(path)) as db:
        for game_id in ids:
            db.store_game(game_id, initial, state, moves)
    with closing(sqlite3.connect(path)) as conn, conn:
        # The builder lists this game, but GameReplayDB.query_games skips it.
        conn.execute("UPDATE games SET parity_status='non_canonical_history' WHERE game_id='game-10'")
    return path


def build(folder, *inputs):
    return pool.build_pool(
        input_dbs=inputs,
        output_db=folder / "experimental_output.db",
        quarantine_db=folder / "experimental_quarantine.db",
        holdout_db=folder / "experimental_holdout.db",
        board_type=None,
        num_players=None,
        require_completed=False,
        holdout_source_substrings=(),
        report_json=folder / "summary.json",
        recheck_existing=False,
    )


def members(folder, name):
    with closing(sqlite3.connect(folder / f"experimental_{name}.db")) as conn:
        return {row[0] for row in conn.execute("SELECT game_id FROM games")}


@pytest.fixture
def harness(monkeypatch):
    """Run real CLI selection and reporting in-process. Stub only comparisons and events."""
    checked = []

    def compare(path, game_id, **kwargs):
        checked.append(game_id)
        if game_id == "broken":
            raise ValueError("synthetic structural failure")
        divergence = 2 if game_id == "different" else None
        return parity.GameParityResult(str(path), game_id, "good", None, 5, 5, divergence, None, None)

    def run(cmd, **kwargs):
        with monkeypatch.context() as local:
            local.setattr(sys, "argv", cmd[1:])
            local.setitem(sys.modules, "app.distributed.event_helpers", None)
            local.setitem(sys.modules, "app.coordination.event_router", None)
            local.setattr(parity, "check_game_parity", compare)
            parity.main()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(pool, "subprocess", SimpleNamespace(run=run))
    return checked


@pytest.mark.parametrize("extra", [(), ("game-1", "broken")])
def test_an_unchecked_game_blocks_copy_from_all_sources(tmp_path, harness, extra):
    first = source(tmp_path / "experimental_first.db", "earlier")
    second = source(tmp_path / "experimental_second.db", "game-10", *extra)
    with pytest.raises(RuntimeError, match="Incomplete parity coverage"):
        build(tmp_path, first, second)
    assert sorted(harness) == sorted(["earlier", *extra])
    for name in ("output", "holdout", "quarantine"):
        assert not members(tmp_path, name)
    assert not (tmp_path / "summary.json").exists()


def test_complete_parity_keeps_known_failures_separate(tmp_path, harness):
    path = source(tmp_path / "experimental_complete.db", "game-1", "broken", "different", "evaluation-one")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE games SET source='evaluation' WHERE game_id='evaluation-one'")
    assert build(tmp_path, path) == 0
    assert sorted(harness) == ["broken", "different", "evaluation-one", "game-1"]
    assert members(tmp_path, "output") == {"game-1"}
    assert members(tmp_path, "quarantine") == {"broken", "different"}
    assert members(tmp_path, "holdout") == {"evaluation-one"}


def test_earlier_check_cannot_cover_a_later_copy_of_the_same_id(tmp_path, harness):
    first = source(tmp_path / "experimental_first.db", "game-10")
    with closing(sqlite3.connect(first)) as conn, conn:
        conn.execute("UPDATE games SET parity_status='pending'")
    second = source(tmp_path / "experimental_second.db", "game-10")
    with pytest.raises(RuntimeError, match="Incomplete parity coverage"):
        build(tmp_path, first, second)
    assert harness == ["game-10"]
    assert not members(tmp_path, "output")


@pytest.mark.parametrize("key", ["#old", "two\nlines"])
def test_filter_preserves_ids_that_are_not_plain_lines(tmp_path, harness, key):
    path = source(tmp_path / "experimental_exact.db", "game-1", key)
    assert build(tmp_path, path) == 0
    assert sorted(harness) == sorted(["game-1", key])
    assert members(tmp_path, "output") == {"game-1", key}


@pytest.mark.parametrize("key", ["", " game-1", "game-1 "])
def test_never_check_a_trimmed_name_in_place_of_a_pending_id(tmp_path, harness, key):
    path = source(tmp_path / "experimental_trim.db", "game-1", key)
    with pytest.raises(ValueError, match="game ID"):
        build(tmp_path, path)
    assert not harness
    assert not members(tmp_path, "output")


@pytest.mark.parametrize(
    ("rc", "override"),
    [
        (1, {}),
        (0, {"total_games_checked": True}),
        (0, {"filtered_game_ids_found_count": 0}),
        (0, {"filtered_game_ids_missing_sample": ["game-1"]}),
        (0, {"games_with_structural_issues": 1}),
        (0, {"semantic_divergences": [{"game_id": "game-1"}]}),
        (0, {"games_with_semantic_divergence": 1, "semantic_divergences": [{"game_id": "game-10"}]}),
        (0, {"games_with_structural_issues": 2, "structural_issues": [{"game_id": "game-1"}] * 2}),
    ],
)
def test_inconsistent_reports_cannot_release_a_pending_game(tmp_path, monkeypatch, rc, override):
    path = source(tmp_path / "experimental_report.db", "game-1")

    def run(cmd, **kwargs):
        summary = {
            "total_databases": 1,
            "total_games_checked": 1,
            "filtered_game_ids_count": 1,
            "filtered_game_ids_found_count": 1,
            "filtered_game_ids_missing_count": 0,
            "filtered_game_ids_missing_sample": [],
            "games_with_structural_issues": 0,
            "structural_issues": [],
            "games_with_semantic_divergence": 0,
            "semantic_divergences": [],
            **override,
        }
        Path(cmd[cmd.index("--summary-json") + 1]).write_text(json.dumps(summary), encoding="utf-8")
        return SimpleNamespace(returncode=rc, stdout="", stderr="")

    monkeypatch.setattr(pool, "subprocess", SimpleNamespace(run=run))
    with pytest.raises(RuntimeError, match="parity"):
        build(tmp_path, path)
    for name in ("output", "holdout", "quarantine"):
        assert not members(tmp_path, name)
