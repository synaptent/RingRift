"""The replay filter: which stored games may be used for training."""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.db.game_replay import GameReplayDB
from app.db.replay_serialization import _serialize_state
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, MoveType
from app.training import replay_filter
from app.training.initial_state import create_initial_state
from app.training.replay_filter import (
    REPLAY_FILTER_VERSION,
    replay_problem,
    stored_game_problem,
)
from app.training.search_policy import policy_moves
from app.utils.numpy_utils import safe_load_npz

ROOT = Path(__file__).parents[3]


def _play(board: BoardType, players: int, seed: int):
    rng = random.Random(seed)
    start = state = create_initial_state(board, num_players=players)
    moves = []
    while state.game_status == GameStatus.ACTIVE:
        moves.append(rng.choice(policy_moves(state)))
        state = GameEngine.apply_move(state, moves[-1])
    return start, moves, state


@pytest.fixture(scope="module")
def game():
    return _play(BoardType.HEX8, 2, seed=1)


@pytest.fixture(autouse=True)
def _no_cluster_manifest(monkeypatch):
    def no_manifest():
        raise RuntimeError("tests must not touch the real cluster manifest")

    monkeypatch.setattr("app.distributed.cluster_manifest.get_cluster_manifest", no_manifest)


def _store(path: Path, game, game_id: str = "g") -> None:
    start, moves, final = game
    GameReplayDB(str(path)).store_game(
        game_id=game_id, initial_state=start, final_state=final, moves=moves,
        metadata={"source": "test", "termination_reason": "territory"}, store_history_entries=False,
    )


def _check(path: Path, game_id: str = "g") -> str | None:
    db = GameReplayDB(str(path))
    return stored_game_problem(path, game_id, db.get_initial_state(game_id), db.get_moves(game_id))


def _change(path: Path, *statements: str) -> None:
    with closing(sqlite3.connect(path)) as conn:
        for statement in statements:
            conn.execute(statement)
        conn.commit()


def _remove_moves(first: int, count: int) -> list[str]:
    """Remove moves and hide it: the count and the numbers look right afterwards."""
    return [
        "DELETE FROM game_state_snapshots",
        f"DELETE FROM game_moves WHERE move_number BETWEEN {first} AND {first + count - 1}",
        # In two steps, as move numbers are unique
        f"UPDATE game_moves SET move_number = -move_number WHERE move_number >= {first + count}",
        f"UPDATE game_moves SET move_number = -move_number - {count} WHERE move_number < 0",
        "UPDATE games SET total_moves = (SELECT COUNT(*) FROM game_moves)",
    ]


@pytest.mark.parametrize(
    ("board", "players"),
    [(BoardType.SQUARE8, 2), (BoardType.SQUARE8, 3), (BoardType.HEX8, 2), (BoardType.HEX8, 4)],
)
def test_games_played_today_pass(tmp_path, board, players) -> None:
    for seed in range(3, 6):  # hex8 with seed 5 has a forced elimination
        path = tmp_path / f"{seed}.db"
        _store(path, _play(board, players, seed))
        assert _check(path) is None


@pytest.mark.parametrize(("board", "size", "players"), [(BoardType.SQUARE8, 8, 4), (BoardType.HEX8, 9, 2)])
def test_imported_simulator_games_pass(board, size, players, monkeypatch) -> None:
    """Their records differ in small ways, such as a from on a placement. That must not make the check slow."""
    import torch

    from app.ai.gpu_canonical_export import convert_gpu_history_to_canonical
    from app.ai.gpu_parallel_games import ParallelGameRunner
    from scripts.import_gpu_selfplay_to_db import expand_gpu_jsonl_moves_to_canonical, parse_move

    torch.manual_seed(7)
    runner = ParallelGameRunner(
        batch_size=4, board_size=size, num_players=players, device=torch.device("cpu"), board_type=board.value
    )
    winners = runner.run_games(max_moves=10_000)["winners"]
    start = create_initial_state(board, num_players=players)
    played = []
    play = replay_filter._play
    monkeypatch.setattr(replay_filter, "_play", lambda *args: played.append(1) or play(*args))
    for index, winner in enumerate(winners):
        records = convert_gpu_history_to_canonical(runner.state, index, board.value)
        parsed = [parse_move(record, number, start.created_at, board) for number, record in enumerate(records, 1)]
        moves, _ = expand_gpu_jsonl_moves_to_canonical(parsed, start)
        played.clear()
        assert replay_problem(start, moves, winner) is None
        assert len(played) < 3 * len(moves)


def test_the_check_changes_nothing(tmp_path, game) -> None:
    path = tmp_path / "games.db"
    _store(path, game)
    _change(path, "PRAGMA journal_mode = DELETE", "UPDATE games SET winner = 3 - winner")
    db = GameReplayDB(str(path))
    start, moves = db.get_initial_state("g"), db.get_moves("g")
    db.close()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    assert stored_game_problem(path, "g", start, moves) == "other_winner"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


@pytest.mark.parametrize(
    ("statements", "problem"),
    [
        (["DELETE FROM game_moves WHERE move_number = 7"], "incomplete"),
        (["UPDATE games SET total_moves = total_moves + 1"], "incomplete"),
        # As many moves as total_moves says, but with a gap
        (
            [
                "DELETE FROM game_moves WHERE move_number = 7",
                "UPDATE games SET total_moves = total_moves - 1",
            ],
            "incomplete",
        ),
        (["UPDATE games SET winner = 3 - winner"], "other_winner"),
        (["UPDATE games SET winner = NULL"], "other_winner"),
        (
            [
                "UPDATE game_state_snapshots SET compressed = 0, state_json = "
                "(SELECT state_json FROM game_state_snapshots WHERE move_number = 39) WHERE move_number = 19"
            ],
            "other_position",
        ),
        (["UPDATE game_state_snapshots SET compressed = 0, state_json = '{'"], "unreadable_position"),
        (["UPDATE game_state_snapshots SET compressed = 1, state_json = x'00'"], "unreadable_position"),
    ],
)
def test_damaged_records(tmp_path, game, statements, problem) -> None:
    path = tmp_path / "games.db"
    _store(path, game)
    _change(path, *statements)
    assert _check(path) == problem


@pytest.mark.parametrize("count", [1, 3])
def test_hidden_loss_of_moves_is_noticed_anywhere(tmp_path, game, count) -> None:
    total = len(game[1])
    for first in range(0, total - count, total // 12):
        path = tmp_path / f"{first}.db"
        _store(path, game)
        _change(path, *_remove_moves(first, count))
        assert _check(path) in {"other_player", "illegal_move", "not_over", "over_earlier"}, first


def test_lost_last_moves_are_noticed(tmp_path, game) -> None:
    path = tmp_path / "games.db"
    _store(path, game)
    _change(path, *_remove_moves(len(game[1]) - 5, 5))
    assert _check(path) == "not_over"


def test_other_problems_in_the_moves(game) -> None:
    start, moves, final = game
    assert replay_problem(start, moves, final.winner) is None
    assert replay_problem(start, [*moves, moves[0]], final.winner) == "over_earlier"

    other = moves[0].model_copy(update={"player": 2})
    assert replay_problem(start, [other, *moves[1:]], final.winner) == "other_player"

    at = next(i for i, move in enumerate(moves) if i > 20 and move.type == MoveType.PLACE_RING)
    off_board = moves[at].to.model_copy(update={"x": 50, "y": 50})
    broken = [*moves[:at], moves[at].model_copy(update={"to": off_board}), *moves[at + 1:]]
    assert replay_problem(start, broken, final.winner) == "illegal_move"


def test_the_old_territory_count_is_ignored(game) -> None:
    start, moves, final = game
    saved = GameEngine.apply_move(start, moves[0], trace_mode=True, recorded_replay=True)
    other_count = [player.model_copy(update={"territory_spaces": 9}) for player in saved.players]
    assert replay_problem(start, moves, final.winner, {0: saved.model_copy(update={"players": other_count})}) is None
    other_rings = [player.model_copy(update={"rings_in_hand": 9}) for player in saved.players]
    assert (
        replay_problem(start, moves, final.winner, {0: saved.model_copy(update={"players": other_rings})})
        == "other_position"
    )


def test_a_legal_move_under_another_name_passes() -> None:
    """Older records call it process_territory_region where the rules now offer choose_territory_option."""
    start, moves, final = _play(BoardType.SQUARE8, 2, seed=0)
    record = [
        move.model_copy(update={"type": MoveType.PROCESS_TERRITORY_REGION})
        if move.type == MoveType.CHOOSE_TERRITORY_OPTION else move
        for move in moves
    ]
    assert record != moves
    assert replay_problem(start, record, final.winner) is None


@pytest.mark.parametrize(
    ("players", "seed", "at", "today", "before"),
    [
        (4, 4, 206, MoveType.NO_PLACEMENT_ACTION, MoveType.SKIP_PLACEMENT),
        (3, 140, 214, MoveType.NO_MOVEMENT_ACTION, MoveType.SKIP_RECOVERY),
    ],
)
def test_older_records_of_a_forced_pass(players, seed, at, today, before) -> None:
    """They pass where the engine still replays them, and only there (RR-CANON-R075)."""
    start, moves, final = _play(BoardType.SQUARE8, players, seed)
    assert moves[at].type == today

    def problem_with_old_name(index: int) -> str | None:
        old = moves[index].model_copy(update={"type": before})
        return replay_problem(start, [*moves[:index], old, *moves[index + 1:]], final.winner)

    assert problem_with_old_name(at) is None
    others = {problem_with_old_name(index) for index, move in enumerate(moves) if move.type != before and index != at}
    assert others == {"illegal_move"}


def test_a_game_that_a_player_left_has_its_own_reason(game) -> None:
    start, moves, final = game
    leaving = moves[4].model_copy(update={"type": MoveType.RESIGN})
    assert replay_problem(start, [*moves[:4], leaving], final.winner) == "player_left"


def _export(db: Path | list[Path], out: Path, *extra: str) -> int:
    from scripts.export_replay_dataset import main

    paths = db if isinstance(db, list) else [db]
    return main([
        *(part for path in paths for part in ("--db", str(path))), "--board-type", "hex8", "--num-players", "2", "--output", str(out),
        "--encoder-version", "v2", "--board-aware-encoding", "--allow-noncanonical", "--no-strict",
        "--min-moves", "2", *extra,
    ])


@pytest.fixture
def mixed_db(tmp_path, game) -> Path:
    """Two good games, one with another winner and one without its last moves."""
    path = tmp_path / "games.db"
    for game_id, seed in (("good", 1), ("winner", 2), ("cut", 3), ("good2", 4)):
        _store(path, _play(BoardType.HEX8, 2, seed), game_id)
    _change(
        path,
        "UPDATE games SET winner = 3 - winner WHERE game_id = 'winner'",
        "DELETE FROM game_moves WHERE game_id = 'cut' AND move_number > 30",
    )
    return path


@pytest.mark.parametrize("path_option", [("--single-threaded",), ("--workers", "2")])
def test_both_exports_use_only_games_that_pass(tmp_path, mixed_db, path_option) -> None:
    out = tmp_path / "experimental_out.npz"
    assert _export(mixed_db, out, *path_option) == 0
    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {"good", "good2"}
        assert int(data["replay_filter_version"]) == REPLAY_FILTER_VERSION
        assert json.loads(data["games_left_out"].item()) == {"incomplete": 1, "other_winner": 1}


@pytest.mark.parametrize("path_option", [("--single-threaded",), ("--workers", "2")])
def test_a_damaged_copy_does_not_hide_a_whole_one(tmp_path, game, path_option) -> None:
    """Every order of the copies gives the same game once, and it doesn't count as left out."""
    whole, whole2, cut, winner, bare = (tmp_path / f"{name}.db" for name in ("a", "b", "cut", "winner", "bare"))
    for path in (whole, whole2, cut, winner, bare):
        _store(path, game)
    _store(cut, _play(BoardType.HEX8, 2, seed=2), "only_cut")
    _change(cut, "DELETE FROM game_moves WHERE move_number > 30")
    _change(winner, "UPDATE games SET winner = 3 - winner")
    _change(bare, "UPDATE games SET game_status = 'active'")

    expected = None
    for number, order in enumerate(
        ([whole, cut, winner, whole2], [cut, winner, whole, whole2], [winner, whole2, cut], [cut, bare, whole])
    ):
        out = tmp_path / f"experimental_{number}.npz"
        assert _export(order, out, *path_option) == 0
        with safe_load_npz(out) as data:
            assert set(map(str, data["game_ids"])) == {"g"}
            assert json.loads(data["games_left_out"].item()) == {"incomplete": 1}
            content = {name: data[name] for name in ("features", "values", "policy_indices")}
        expected = expected or content
        for name, array in content.items():
            assert array.tolist() == expected[name].tolist(), name


@pytest.mark.parametrize("path_option", [("--single-threaded",), ("--workers", "2")])
def test_a_wrong_board_size_is_corrected_in_every_copy(tmp_path, game, path_option) -> None:
    """Older records have one. It changes neither which games are used nor their training rows."""
    start = game[0]
    small = start.model_copy(update={"board": start.board.model_copy(update={"size": 5})})
    right, wrong, cut = (tmp_path / f"{name}.db" for name in ("right", "wrong", "cut"))
    for path in (right, wrong, cut):
        _store(path, game)
    _change(cut, "DELETE FROM game_moves WHERE move_number > 30")
    with closing(sqlite3.connect(wrong)) as conn:
        conn.execute("UPDATE game_initial_state SET compressed = 0, initial_state_json = ?", (_serialize_state(small),))
        conn.commit()

    rows = []
    for number, databases in enumerate(([right], [wrong], [cut, wrong])):
        out = tmp_path / f"experimental_{number}.npz"
        assert _export(databases, out, *path_option) == 0
        with safe_load_npz(out) as data:
            assert json.loads(data["games_left_out"].item()) == {}
            rows.append([data[name].tolist() for name in ("features", "globals", "values", "policy_indices")])
    assert rows[0] == rows[1] == rows[2]


@pytest.mark.parametrize("path_option", [("--single-threaded",), ("--workers", "2")])
def test_nothing_is_written_when_no_game_passes(tmp_path, game, path_option) -> None:
    path, out = tmp_path / "games.db", tmp_path / "experimental_out.npz"
    _store(path, game)
    _change(path, "UPDATE games SET winner = 3 - winner")
    out.write_bytes(b"previous")
    _export(path, out, *path_option)
    assert out.read_bytes() == b"previous"


def test_appending_adds_up_the_counts(tmp_path, mixed_db) -> None:
    out = tmp_path / "experimental_out.npz"
    assert _export(mixed_db, out, "--single-threaded") == 0
    second = tmp_path / "second.db"
    for game_id, seed in (("good3", 5), ("winner3", 6)):
        _store(second, _play(BoardType.HEX8, 2, seed), game_id)
    _change(second, "UPDATE games SET winner = 3 - winner WHERE game_id = 'winner3'")
    assert _export(second, out, "--single-threaded", "--append") == 0
    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {"good", "good2", "good3"}
        assert json.loads(data["games_left_out"].item()) == {"incomplete": 1, "other_winner": 2}


def test_the_export_without_a_replay_refuses(tmp_path) -> None:
    result = subprocess.run(
        [sys.executable, "scripts/export_training_from_cluster.py", "--board", "hex8", "--db-dir", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert "Nothing exported" in result.stderr


def test_duplicate_move_numbers_with_a_gap_are_incomplete(tmp_path, game) -> None:
    """Duplicate move_numbers with a missing index must fail as incomplete even when span == count - 1."""
    start, moves, _ = game
    assert len(moves) >= 3
    good = tmp_path / "good.db"
    _store(good, game)
    assert stored_game_problem(good, "g", start, moves) is None

    dup = tmp_path / "dup.db"
    _store(dup, game)
    with closing(sqlite3.connect(dup)) as conn:
        rows = conn.execute("SELECT game_id, move_number, move_json FROM game_moves ORDER BY move_number").fetchall()
        conn.execute("DROP TABLE game_moves")
        conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_json TEXT)")
        # Replace move_number 1 with a duplicate 0: numbers become [0, 0, 2, ..., N-1]
        # so numbers[-1] - numbers[0] == len(numbers) - 1 still holds despite the gap at 1.
        damaged = [(gid, 0 if idx == 1 else num, payload) for idx, (gid, num, payload) in enumerate(rows)]
        conn.executemany("INSERT INTO game_moves VALUES (?, ?, ?)", damaged)
        conn.commit()
    assert stored_game_problem(dup, "g", start, moves) == replay_filter.INCOMPLETE


def test_corrupt_snapshot_move_number_returns_unreadable_position(tmp_path, game) -> None:
    """A snapshot row with a non-integer move_number must return unreadable_position, not crash with TypeError."""
    start, moves, _ = game
    path = tmp_path / "bad_snap.db"
    _store(path, game)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DROP TABLE game_state_snapshots")
        conn.execute(
            "CREATE TABLE game_state_snapshots (game_id TEXT, move_number, state_json TEXT, compressed INTEGER)"
        )
        conn.execute(
            "INSERT INTO game_state_snapshots VALUES (?, ?, ?, 0)",
            ("g", "not_an_int", _serialize_state(start)),
        )
        conn.commit()
    assert stored_game_problem(path, "g", start, moves) == replay_filter.UNREADABLE_POSITION


@pytest.mark.parametrize(
    ("statements", "expected_problem"),
    [
        (("UPDATE game_initial_state SET initial_state_json = '{'",), replay_filter.UNREADABLE_POSITION),
        (("DELETE FROM game_initial_state", "DELETE FROM games"), replay_filter.UNREADABLE_POSITION),
        (("UPDATE game_moves SET move_json = '{' WHERE move_number = 0",), replay_filter.UNREADABLE_MOVES),
    ],
)
def test_first_good_copy_falls_back_past_unreadable_higher_ranked_copy(
    tmp_path, game, statements: tuple[str, ...], expected_problem: str
) -> None:
    """An unreadable or missing-start higher-ranked copy must not crash first_good_copy before trying a healthy copy."""
    from app.training.equal_games import Copy
    from app.training.replay_filter import first_good_copy

    start, moves, _ = game
    bad_db = tmp_path / "bad.db"
    good_db = tmp_path / "good.db"
    _store(bad_db, game, "g_bad")
    _store(good_db, game, "g_good")
    _change(bad_db, *statements)

    bad_copy = Copy(str(bad_db), "g_bad", probabilities=5, content="a")
    good_copy = Copy(str(good_db), "g_good", probabilities=0, content="b")

    problem, chosen, chosen_start, chosen_moves = first_good_copy(
        [bad_copy, good_copy], good_copy, start, moves
    )
    assert problem is None
    assert chosen == good_copy
    assert chosen_start == start
    assert chosen_moves == moves

    # Negative control: when only the damaged copy exists, report its problem without crashing.
    only_problem, _, _, _ = first_good_copy([bad_copy], good_copy, start, moves)
    assert only_problem == expected_problem
