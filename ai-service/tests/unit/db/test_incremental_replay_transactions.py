"""Each successful incremental replay operation must stand on its own in SQLite."""

import sqlite3

import numpy as np
import pytest

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameState, GameStatus
from app.training.initial_state import create_initial_state


@pytest.fixture
def db(tmp_path):
    with GameReplayDB(str(tmp_path / "experimental_writer.db"), snapshot_interval=2) as replay:
        yield replay


def sequence(state):
    steps = []
    for _ in range(5):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        move = (
            legal[0]
            if legal
            else GameEngine.synthesize_bookkeeping_move(
                GameEngine.get_phase_requirement(state, state.current_player), state
            )
        )
        after = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
        steps.append((move, after))
        state = after
    return steps


def numbers(db, table):
    with db._get_conn() as conn:
        return [row[0] for row in conn.execute(f"SELECT move_number FROM {table} ORDER BY move_number")]


def test_failed_opening_never_commits_a_placeholder(db):
    with db._get_conn() as conn:
        conn.executescript("""
            CREATE TRIGGER fail_open BEFORE INSERT ON game_initial_state
            BEGIN SELECT RAISE(ABORT, 'opening failed'); END;
            CREATE TRIGGER fail_cleanup BEFORE DELETE ON games
            BEGIN SELECT RAISE(ABORT, 'cleanup failed'); END;
        """)
    with pytest.raises(sqlite3.IntegrityError, match="opening failed"):
        db.store_game_incremental("game", create_initial_state())
    assert db.get_game_metadata("game") is None


@pytest.mark.parametrize(
    "operation",
    [
        "UPDATE OF heuristic_features ON game_moves",
        "INSERT ON game_state_snapshots",
        "INSERT ON game_history_entries",
        "commit",
    ],
)
def test_failed_append_can_retry_the_same_turn_without_partial_rows(db, operation):
    start = create_initial_state()
    *prefix, (move, after) = sequence(start)
    assert move.player == 2
    with db.store_game_incremental("game", start, all_snapshots=True) as writer:
        for step in prefix:
            writer.add_move(*step)
        with db._get_conn() as conn:
            if operation == "commit":
                # The statements succeed. Only SQLite's commit can see this failure.
                conn.executescript("""
                    CREATE TABLE late_failure(ref TEXT REFERENCES games(game_id) DEFERRABLE INITIALLY DEFERRED);
                    CREATE TRIGGER fail_step AFTER INSERT ON game_history_entries
                    BEGIN INSERT INTO late_failure VALUES ('absent'); END;
                """)
            else:
                conn.execute(f"""CREATE TRIGGER fail_step BEFORE {operation}
                                 BEGIN SELECT RAISE(ABORT, 'append failed'); END""")
        features = np.array([0.25, 0.75])
        with pytest.raises(sqlite3.IntegrityError, match=r"append failed|FOREIGN KEY constraint failed"):
            writer.add_move(move, after, heuristic_features=features)
        tables = ("game_moves", "game_history_entries", "game_state_snapshots")
        for table in tables:
            assert numbers(db, table) == list(range(4))
        assert (writer._move_count, writer._turn_count, writer._current_player) == (4, 0, 1)
        with db._get_conn() as conn:
            conn.execute("DROP TRIGGER fail_step")
        writer.add_move(move, after, heuristic_features=features, move_probs={"choice": 1.0})
        writer.finalize(after)
    for table in tables:
        assert numbers(db, table) == list(range(5))
    assert db.get_game_metadata("game")["total_turns"] == 2
    assert db.get_move_probs_batch(["game"]) == {"game": {4: {"choice": 1.0}}}
    np.testing.assert_array_equal(db.get_move_heuristics("game", 4), features)


def test_failed_finalize_does_not_publish_the_last_snapshot(db):
    start = create_initial_state()
    with db.store_game_incremental("game", start) as writer:
        for move, state in sequence(start):
            writer.add_move(move, state)
        final = state.model_copy(update={"game_status": GameStatus.COMPLETED, "winner": 1})

        def snapshots():
            with db._get_conn() as conn:
                return list(conn.execute("SELECT * FROM game_state_snapshots ORDER BY move_number"))

        before = snapshots()
        with db._get_conn() as conn:
            conn.execute("""CREATE TRIGGER fail_finish BEFORE INSERT ON game_players
                            BEGIN SELECT RAISE(ABORT, 'finish failed'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="finish failed"):
            writer.finalize(final)
        assert snapshots() == before
        assert db.get_game_metadata("game")["total_moves"] == 0
        with db._get_conn() as conn:
            conn.execute("DROP TRIGGER fail_finish")
        writer.finalize(final)
    assert db.get_game_metadata("game")["total_moves"] == 5
    assert numbers(db, "game_state_snapshots") == [1, 3, 4]


@pytest.mark.parametrize(
    "board,options",
    [
        (BoardType.SQUARE8, {}),
        (BoardType.SQUARE8, {"leaveRing": "either"}),
        (BoardType.HEX8, {}),
        (BoardType.HEX8, {"leaveRing": "either"}),
    ],
)
def test_missing_after_state_does_not_reuse_a_stale_opening(db, board, options):
    start = create_initial_state(board, 2)
    start = GameState.model_validate(
        {**start.model_dump(), "rules_options": {**(start.rules_options or {}), **options}}
    )
    steps = sequence(start)
    with db.store_game_incremental("game", start) as writer:
        writer.add_move(steps[0][0])
        for step in steps[1:]:
            writer.add_move(*step)
        writer.finalize(steps[-1][1])
    assert [m.type for m in db.get_moves("game")] == [m.type for m, _ in steps]
    assert numbers(db, "game_history_entries") == [2, 3, 4]
    assert numbers(db, "game_state_snapshots") == [1, 3, 4]
    assert db.get_state_at_move("game", 4).board.stacks == steps[-1][1].board.stacks
