"""An export uses each game only once, even if its copies have different ids."""

from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing
from datetime import timedelta
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, MoveType
from app.training.data_quality import verify_npz_checksums
from app.training.equal_games import game_key
from app.training.initial_state import create_initial_state
from app.training.search_policy import policy_moves, search_key
from app.utils.numpy_utils import safe_load_npz

BOTH = pytest.mark.parametrize("path_option", [("--single-threaded",), ("--workers", "2")])
ROWS = ("features", "globals", "values", "policy_indices", "game_ids")


def _play(seed: int, board: BoardType = BoardType.HEX8):
    rng = random.Random(seed)
    start = state = create_initial_state(board, num_players=2)
    moves = []
    while state.game_status == GameStatus.ACTIVE:
        moves.append(rng.choice(policy_moves(state)))
        state = GameEngine.apply_move(state, moves[-1])
    return start, moves, state


@pytest.fixture(scope="module")
def game():
    return _play(1)


@pytest.fixture(scope="module")
def other_game():
    return _play(2)


@pytest.fixture(autouse=True)
def _no_cluster_manifest(monkeypatch):
    def no_manifest():
        raise RuntimeError("tests must not touch the real cluster manifest")

    monkeypatch.setattr("app.distributed.cluster_manifest.get_cluster_manifest", no_manifest)


def _store(path: Path, game, game_id: str, source: str = "selfplay") -> Path:
    start, moves, final = game
    GameReplayDB(str(path)).store_game(
        game_id=game_id, initial_state=start, final_state=final, moves=moves,
        metadata={"source": source, "termination_reason": "territory"}, store_history_entries=False,
    )
    return path


def _change(path: Path, statement: str, *values) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(statement, values)
        conn.commit()


def _exclude(path: Path) -> None:
    """Mark all games as not for training. Only databases with moderated games have the column."""
    _change(path, "ALTER TABLE games ADD COLUMN excluded_from_training INTEGER DEFAULT 1")


def _add_probabilities(path: Path, game, game_id: str, count: int) -> None:
    """Store a search result for the first moves with a choice."""
    state, moves, _ = game
    for number, move in enumerate(moves):
        keys = [search_key(choice) for choice in policy_moves(state)[:2]]
        if count and len(keys) == 2:
            _change(
                path, "UPDATE game_moves SET move_probs = ? WHERE game_id = ? AND move_number = ?",
                json.dumps(dict(zip(keys, (0.75, 0.25), strict=True))), game_id, number,
            )
            count -= 1
        state = GameEngine.apply_move(state, move)


def _export(databases, out: Path, *extra: str) -> int:
    from scripts.export_replay_dataset import main

    return main([
        *(part for path in databases for part in ("--db", str(path))), "--board-type", "hex8", "--num-players", "2",
        "--output", str(out), "--encoder-version", "v2", "--board-aware-encoding", "--allow-noncanonical",
        "--no-strict", "--min-moves", "2", *extra,
    ])


def _read(out: Path) -> tuple[dict, dict, dict]:
    with safe_load_npz(out) as data:
        rows = {name: data[name].tolist() for name in ROWS}
        return rows, json.loads(data["games_left_out"].item()), json.loads(data["copies_left_out"].item())


def test_the_key_ignores_what_does_not_belong_to_the_game(game) -> None:
    start, moves, _ = game
    key = game_key(start, moves)
    later = start.created_at + timedelta(days=1)
    players = [player.model_copy(update={"username": "Bo", "ai_difficulty": 1}) for player in start.players]
    other_start = start.model_copy(update={
        "id": "x", "created_at": later, "rng_seed": 5, "players": players, "rules_options": None,
    })
    other_moves = [
        move.model_copy(update={
            "id": f"m{number}", "timestamp": later, "think_time": 9,
            # The simulator writes a from on a placement
            **({"from_pos": move.to} if move.type == MoveType.PLACE_RING else {}),
        })
        for number, move in enumerate(moves)
    ]
    assert other_moves != moves
    assert game_key(other_start, other_moves) == key


def test_the_key_knows_old_names_of_a_decision() -> None:
    start, moves, _ = _play(0, BoardType.SQUARE8)
    old = {
        MoveType.CHOOSE_TERRITORY_OPTION: MoveType.PROCESS_TERRITORY_REGION,
        MoveType.NO_PLACEMENT_ACTION: MoveType.SKIP_PLACEMENT,
        MoveType.NO_MOVEMENT_ACTION: MoveType.SKIP_RECOVERY,
    }
    record = [move.model_copy(update={"type": old.get(move.type, move.type)}) for move in moves]
    assert record != moves
    assert game_key(start, record) == game_key(start, moves)


def test_other_games_have_other_keys(game, other_game) -> None:
    start, moves, _ = game
    at = next(number for number, move in enumerate(moves) if move.type == MoveType.PLACE_RING)
    rings = [player.model_copy(update={"rings_in_hand": 9}) for player in start.players]

    def with_move(**update):
        return [*moves[:at], moves[at].model_copy(update=update), *moves[at + 1:]]

    different = [
        (start, moves),
        other_game[:2],
        (start, moves[:-1]),
        (start, with_move(placement_count=7)),
        (start, with_move(to=moves[at].to.model_copy(update={"x": 50}))),
        (start, with_move(player=3 - moves[at].player)),
        (start, with_move(type=MoveType.MOVE_STACK)),
        (start.model_copy(update={"players": rings}), moves),
        (start.model_copy(update={"rules_options": {"swapRuleEnabled": True}}), moves),
        (start.model_copy(update={"current_player": 2}), moves),
    ]
    assert len({game_key(*record) for record in different}) == len(different)


def test_line_options_that_collapse_different_markers_are_different(game) -> None:
    start, moves, _ = game
    record = moves[-1].model_copy(update={"type": MoveType.PROCESS_LINE})
    option = record.model_copy(update={"type": MoveType.CHOOSE_LINE_OPTION})
    assert game_key(start, [record]) != game_key(start, [option])


@BOTH
def test_copies_with_other_ids_are_used_once(tmp_path, game, other_game, path_option) -> None:
    """Every order of the databases gives the same rows, ids and counts."""
    a = _store(tmp_path / "a.db", game, "m")
    b = _store(tmp_path / "b.db", game, "c")
    _store(b, other_game, "other")
    c = _store(tmp_path / "c.db", game, "z")
    _store(c, game, "c")
    # Damaged in two ways. In c.db another record of "c" is whole.
    d = _store(tmp_path / "d.db", game, "a")
    _change(d, "UPDATE games SET winner = 3 - winner")
    e = _store(tmp_path / "e.db", game, "c")
    _change(e, "DELETE FROM game_moves WHERE move_number > 30")

    results = []
    for number, order in enumerate(list(permutations((a, b, c, d, e)))[::25]):
        out = tmp_path / f"experimental_{number}.npz"
        assert _export(order, out, *path_option) == 0
        rows, games, copies = _read(out)
        assert games == {}
        assert copies == {"other_id": 3, "same_id": 1, "damaged": 1}
        blocks = {}
        for index, game_id in enumerate(rows["game_ids"]):
            blocks.setdefault(game_id, []).append([rows[name][index] for name in ROWS])
        assert set(blocks) == {"c", "other"}
        results.append(blocks)
    assert len(results) == 5
    assert all(result == results[0] for result in results)


def test_one_and_two_processes_agree(tmp_path, game, other_game) -> None:
    first = _store(tmp_path / "a.db", game, "m")
    second = _store(tmp_path / "b.db", game, "c")
    _store(second, other_game, "other")
    results = []
    for option in (("--single-threaded",), ("--workers", "2")):
        out = tmp_path / f"experimental_{len(results)}.npz"
        assert _export([first, second], out, *option) == 0
        results.append((*_read(out), _names(out)))
    assert results[0] == results[1]
    assert results[0][-1] == {game_key(*game[:2]): "c", game_key(*other_game[:2]): "other"}


def _names(path):
    """The key of each game of the file, and its id."""
    with safe_load_npz(path) as data:
        return json.loads(data["game_keys"].item())


@BOTH
def test_different_games_with_the_same_id_are_both_used(tmp_path, game, other_game, path_option) -> None:
    first = _store(tmp_path / "a.db", game, "g")
    second = _store(tmp_path / "b.db", other_game, "g")
    out = tmp_path / "experimental_out.npz"
    assert _export([first, second], out, *path_option) == 0
    rows, games, copies = _read(out)
    assert len(rows["game_ids"]) == len(game[1]) + len(other_game[1])
    assert (games, copies) == ({}, {})
    assert _names(out) == {game_key(*game[:2]): "g", game_key(*other_game[:2]): "g"}


@BOTH
def test_sample_cap_keeps_only_the_rows_and_keys_actually_exported(tmp_path, game, other_game, path_option) -> None:
    # Different games may have the same database id. Only the first contributes a row.
    first = _store(tmp_path / "a.db", game, "same")
    second = _store(tmp_path / "b.db", other_game, "same")
    out = tmp_path / "experimental_out.npz"
    assert _export([first, second], out, "--max-samples", "1", *path_option) == 0
    with safe_load_npz(out) as data:
        assert data["game_ids"].tolist() == ["same"]
        assert len(data["values"]) == len(data["features"]) == len(data["policy_indices"]) == 1
        assert data["total_game_moves"].tolist() == [len(game[1])]
    assert _names(out) == {game_key(*game[:2]): "same"}


@BOTH
def test_environment_sample_cap_changes_cache_and_explicit_limit_wins(tmp_path, game, monkeypatch, path_option) -> None:
    from app.training.export_cache import ExportCache

    monkeypatch.setattr("app.training.export_cache._default_cache", ExportCache(tmp_path / "cache"))
    path = _store(tmp_path / "a.db", game, "one")
    out = tmp_path / "experimental_out.npz"
    for limit, extra, expected in (("3", (), 3), ("1", (), 1), ("1", ("--max-samples", "2"), 2)):
        monkeypatch.setenv("RINGRIFT_MAX_EXPORT_SAMPLES", limit)
        assert _export([path], out, "--use-cache", "--sample-every", "2", *extra, *path_option) == 0
        with safe_load_npz(out) as data:
            assert data["move_numbers"].tolist() == list(range(0, 2 * expected, 2))


@pytest.mark.parametrize("raw", ["0", "-1", "invalid"])
def test_invalid_default_limit_fails_before_export(monkeypatch, tmp_path, raw) -> None:
    monkeypatch.setenv("RINGRIFT_MAX_EXPORT_SAMPLES", raw)
    out = tmp_path / "experimental_out.npz"
    with pytest.raises(ValueError, match="RINGRIFT_MAX_EXPORT_SAMPLES"):
        _export([tmp_path / "missing.db"], out)
    assert not out.exists()


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("option", ["max_games", "max_samples"])
@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_export_cap_does_not_replace_output(tmp_path, game, parallel, option, limit) -> None:
    from scripts.export_replay_dataset import export_replay_dataset_multi
    from scripts.export_replay_dataset_parallel import export_parallel

    path = _store(tmp_path / "a.db", game, "one")
    out = tmp_path / "experimental_prior.npz"
    out.write_bytes(b"prior")
    export = export_parallel if parallel else export_replay_dataset_multi
    options = {"num_workers": 1} if parallel else {}
    with pytest.raises(ValueError, match=option.replace("_", "-")):
        export([str(path)], BoardType.HEX8, 2, str(out), encoder_version="v2", **options, **{option: limit})
    assert out.read_bytes() == b"prior"


@BOTH
def test_the_report_counts_games_and_not_records(tmp_path, game, other_game, path_option, capsys, caplog) -> None:
    path = tmp_path / "games.db"
    for game_id in ("x1", "x2", "x3"):
        _store(path, game, game_id)
    _change(path, "UPDATE games SET winner = 3 - winner")
    _store(path, other_game, "good")
    cut = _store(tmp_path / "cut.db", other_game, "good")
    _change(cut, "DELETE FROM game_moves WHERE move_number > 30")
    caplog.set_level("INFO")
    assert _export([path, cut], tmp_path / "experimental_out.npz", *path_option) == 0
    log = capsys.readouterr().out + caplog.text  # Several processes report through the logger
    assert "left out 3 of 4 games (other_winner 3)" in log
    assert "left out 1 copies (damaged 1)" in log
    assert "from 1 games" in log


@pytest.mark.parametrize("parallel", [False, True])
def test_strict_export_names_damaged_opening(tmp_path, game, parallel) -> None:
    from app.db.move_data_validator import MoveDataValidationError
    from scripts.export_replay_dataset import export_replay_dataset_multi
    from scripts.export_replay_dataset_parallel import load_games_from_db

    path = _store(tmp_path / "games.db", game, "broken")
    _change(path, "UPDATE game_initial_state SET initial_state_json = 'private-data', compressed = 0")
    out = tmp_path / "experimental_out.npz"
    args = ([str(path)], BoardType.HEX8, 2)
    with pytest.raises(ValueError if parallel else MoveDataValidationError) as exc:
        if parallel:
            load_games_from_db(*args, strict_sources=True)
        else:
            export_replay_dataset_multi(*args, str(out))
    assert "initial state that can't be read" in str(exc.value)
    assert "broken" in str(exc.value)
    assert "private-data" not in str(exc.value)
    if not parallel:
        assert exc.value.game_ids == ["broken"]
    assert not out.exists()


def test_unreadable_records_are_counted_by_cause(tmp_path, game, capsys) -> None:
    from app.training.equal_games import Tally
    from scripts.export_replay_dataset_parallel import load_games_from_db

    path = tmp_path / "games.db"
    for name in ("good", "opening", "moves", "both"):
        _store(path, game, name)
    _change(
        path,
        "UPDATE game_initial_state SET initial_state_json = '{', compressed = 0 WHERE game_id IN ('opening', 'both')",
    )
    _change(path, "UPDATE game_moves SET move_json = '{' WHERE game_id IN ('moves', 'both') AND move_number = 1")

    out = tmp_path / "experimental_out.npz"
    assert _export([path], out, "--single-threaded") == 0
    rows, omitted, copies = _read(out)
    assert set(rows["game_ids"]) == {"good"}
    # One problem per game. Moves sort first when both are unreadable.
    assert omitted == {"unreadable_position": 1, "unreadable_moves": 2}
    assert not copies
    warning = capsys.readouterr().out
    assert "1 game has an initial state that can't be read" in warning
    assert "2 games have moves that can't be read" in warning

    tally = Tally()
    (loaded,) = load_games_from_db([str(path)], BoardType.HEX8, 2, tally=tally)
    assert loaded["game_id"] == "good"
    assert tally.games == omitted


def test_unreadable_openings_with_a_good_copy(tmp_path, game) -> None:
    path = _store(tmp_path / "games.db", game, "one")
    _store(path, game, "two")
    _change(path, "UPDATE game_initial_state SET compressed = -1")
    other = _store(tmp_path / "recovered.db", game, "one")
    out = tmp_path / "experimental_out.npz"
    assert _export([path, other], out, "--single-threaded") == 0
    rows, omitted, copies = _read(out)
    assert set(rows["game_ids"]) == {"one"}
    assert omitted == {"unreadable_position": 1}
    assert copies == {"damaged": 1}


@BOTH
def test_a_cap_does_not_hide_a_better_copy(tmp_path, game, other_game, path_option) -> None:
    plain = _store(tmp_path / "a.db", game, "q")
    searched = _store(tmp_path / "b.db", other_game, "other")
    _store(searched, game, "q")
    _add_probabilities(searched, game, "q", 5)
    out = tmp_path / "experimental_out.npz"
    assert _export([plain, searched], out, "--max-games", "1", *path_option) == 0
    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {"q"}
        assert sum(len(policy) > 1 for policy in data["policy_values"]) == 5


@pytest.mark.parametrize("damaged", [False, True])
def test_the_copy_with_the_most_search_data_is_used(tmp_path, game, damaged) -> None:
    """If it doesn't pass the replay filter, the next one is used. The data isn't mixed."""
    copies = []
    for game_id, count in (("a", 0), ("b", 3), ("c", 7)):
        copies.append(_store(tmp_path / f"{game_id}.db", game, game_id))
        _add_probabilities(copies[-1], game, game_id, count)
    if damaged:
        _change(copies[2], "UPDATE games SET winner = 3 - winner")

    for number, order in enumerate(permutations(copies)):
        out = tmp_path / f"experimental_{number}.npz"
        assert _export(order, out, "--workers", "2") == 0  # Changes to one process, for the search data
        with safe_load_npz(out) as data:
            assert set(map(str, data["game_ids"])) == {"b" if damaged else "c"}
            assert sum(len(policy) > 1 for policy in data["policy_values"]) == (3 if damaged else 7)
            assert json.loads(data["copies_left_out"].item()) == {"other_id": 2}


@BOTH
@pytest.mark.parametrize("kind", ["tournament", "excluded", "human"])
def test_a_game_equal_to_an_evaluation_game_is_left_out(tmp_path, game, other_game, path_option, kind) -> None:
    training = _store(tmp_path / "training.db", game, "copy")
    _store(training, game, "copy2")
    _store(training, other_game, "other")
    evaluation = _store(tmp_path / "evaluation.db", game, "match", source=kind if kind == "tournament" else "sandbox")
    if kind == "excluded":
        _exclude(evaluation)
    if kind == "human":
        _change(evaluation, "UPDATE games SET metadata_json = ?", json.dumps({"playerTypes": ["human", "ai"]}))

    for number, order in enumerate(([training, evaluation], [evaluation, training])):
        out = tmp_path / f"experimental_{number}.npz"
        assert _export(order, out, "--sources", "selfplay", *path_option) == 0
        rows, games, copies = _read(out)
        assert set(rows["game_ids"]) == {"other"}
        assert games == {}
        assert copies == {"equals_evaluation": 2}


@pytest.mark.parametrize(
    "damage",
    [
        "UPDATE game_moves SET move_json = '{' WHERE move_number = 3",
        "DELETE FROM game_moves WHERE move_number = (SELECT MAX(move_number) FROM game_moves)",
    ],
)
def test_an_incomplete_evaluation_game_gives_a_warning(tmp_path, game, caplog, damage) -> None:
    training = _store(tmp_path / "training.db", game, "copy")
    evaluation = _store(tmp_path / "evaluation.db", game, "match")
    _exclude(evaluation)
    _change(evaluation, damage)
    out = tmp_path / "experimental_out.npz"
    assert _export([training, evaluation], out, "--sources", "selfplay", "--single-threaded") == 0
    assert set(_read(out)[0]["game_ids"]) == {"copy"}
    assert "1 evaluation games can't be read completely" in caplog.text


def test_an_empty_moves_evaluation_game_gives_a_warning(tmp_path, game, other_game, caplog) -> None:
    """An evaluation game with zero stored moves (total_moves=0) must warn instead of silently skipping."""
    training = _store(tmp_path / "training.db", game, "copy")
    evaluation = _store(tmp_path / "evaluation.db", game, "match")
    _store(evaluation, other_game, "healthy_eval")
    _exclude(evaluation)
    _change(evaluation, "DELETE FROM game_moves WHERE game_id = 'match'")
    _change(evaluation, "UPDATE games SET game_status = 'active', total_moves = 0 WHERE game_id = 'match'")
    out = tmp_path / "experimental_out.npz"
    assert _export([training, evaluation], out, "--sources", "selfplay", "--single-threaded") == 0
    assert set(_read(out)[0]["game_ids"]) == {"copy"}
    assert "1 evaluation games can't be read completely" in caplog.text


def test_parallel_loader_closes_opened_replay_dbs(tmp_path, game, monkeypatch) -> None:
    """load_games_from_db must close every GameReplayDB it opens, both normally and on policy error."""
    from app.db.game_replay import GameReplayDB
    from app.training.export_source_policy import RequiresSerialPolicy
    from scripts.export_replay_dataset_parallel import load_games_from_db

    normal_db = _store(tmp_path / "normal.db", game, "g1")
    probs_db = _store(tmp_path / "probs.db", game, "g2")
    _add_probabilities(probs_db, game, "g2", count=1)

    opened: list[GameReplayDB] = []
    closed: list[GameReplayDB] = []
    orig_init = GameReplayDB.__init__
    orig_close = GameReplayDB.close

    def tracked_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        opened.append(self)

    def tracked_close(self):
        closed.append(self)
        return orig_close(self)

    monkeypatch.setattr(GameReplayDB, "__init__", tracked_init)
    monkeypatch.setattr(GameReplayDB, "close", tracked_close)

    loaded = load_games_from_db([str(normal_db)], BoardType.HEX8, 2, strict_sources=True)
    assert len(loaded) == 1
    assert len(opened) == 1
    assert len(closed) == 1

    with pytest.raises(RequiresSerialPolicy):
        load_games_from_db([str(probs_db)], BoardType.HEX8, 2, strict_sources=True)
    assert len(opened) == 2
    assert len(closed) == 2


@pytest.mark.parametrize("reserved", [False, True])
def test_append_recognizes_shifted_game_keys(tmp_path, game, monkeypatch, reserved) -> None:
    from app.ai import mcts_tree

    out = tmp_path / "experimental_shifted.npz"
    first = _store(tmp_path / "first.db", game, "old")
    original = mcts_tree.policy_move_key
    with monkeypatch.context() as patch:
        patch.setattr(mcts_tree, "policy_move_key", lambda move, **_: original(move, shifted_fields=True))
        assert _export([first], out, "--single-threaded") == 0
    assert game_key(*game[:2]) not in _names(out)
    before = out.read_bytes()

    if reserved:
        evaluation = _store(tmp_path / "evaluation.db", game, "match", source="tournament")
        with pytest.raises(ValueError, match="now excluded from training"):
            _export([evaluation], out, "--sources", "selfplay", "--single-threaded", "--append")
    else:
        copy = _store(tmp_path / "copy.db", game, "new")
        assert _export([copy], out, "--single-threaded", "--append") == 1
    assert out.read_bytes() == before


def test_appending_does_not_repeat_a_game(tmp_path, game, other_game) -> None:
    out = tmp_path / "experimental_out.npz"
    first = _store(tmp_path / "first.db", game, "g")
    assert _export([first], out, "--single-threaded") == 0
    before = out.read_bytes()

    second = _store(tmp_path / "second.db", game, "again")
    assert _export([second], out, "--single-threaded", "--append") == 1  # Nothing to add
    assert out.read_bytes() == before

    _store(second, other_game, "other")
    assert _export([second], out, "--single-threaded", "--append") == 0
    rows, games, copies = _read(out)
    assert set(rows["game_ids"]) == {"g", "other"}
    assert len(rows["game_ids"]) == len(game[1]) + len(other_game[1])
    assert (games, copies) == ({}, {"in_file": 1})

    # A game of the file that is now kept for evaluation stops the append
    evaluation = _store(tmp_path / "evaluation.db", other_game, "match", source="tournament")
    with pytest.raises(ValueError, match="now excluded from training"):
        _export([evaluation], out, "--sources", "selfplay", "--single-threaded", "--append")


@pytest.fixture(scope="module")
def three_games(game, other_game):
    return game, other_game, _play(3)


@pytest.mark.parametrize("searches", [(3, 0, 0), (0, 3, 0), (0, 0, 3), (0, 0, 0)])
def test_checksums_fit_after_each_append(tmp_path, three_games, searches) -> None:
    """Also if only one part has search results. The others have one move for each position."""
    parts = []
    for number, count in enumerate(searches):
        parts.append(_store(tmp_path / f"{number}.db", three_games[number], f"g{number}"))
        _add_probabilities(parts[-1], three_games[number], f"g{number}", count)
    out, at_once = tmp_path / "experimental_out.npz", tmp_path / "experimental_at_once.npz"
    for part in parts:
        assert _export([part], out, "--single-threaded", "--append") == 0
        valid, computed, errors = verify_npz_checksums(out)
        assert valid, errors
        with safe_load_npz(out) as data:
            assert set(json.loads(data["data_checksums"].item())) == set(computed)

    assert _export(parts, at_once, "--single-threaded") == 0
    with safe_load_npz(out) as data, safe_load_npz(at_once) as expected:
        assert data["max_policy_index"] == expected["max_policy_index"]
        for name in ("policy_indices", "policy_values"):
            rows, expected_rows = ([(row.dtype, row.tolist()) for row in file[name]] for file in (data, expected))
            assert rows == expected_rows


@pytest.mark.parametrize("fault", ["missing", "wrong"])
def test_a_file_with_faulty_checksums_is_not_extended(tmp_path, game, other_game, fault) -> None:
    """Earlier appends could leave such files."""
    out = tmp_path / "experimental_out.npz"
    assert _export([_store(tmp_path / "a.db", game, "a")], out, "--single-threaded") == 0
    with safe_load_npz(out) as data:
        columns = {name: data[name] for name in data.files}
    checksums = json.loads(columns["data_checksums"].item())
    if fault == "missing":
        del checksums["max_policy_index"]
    else:
        checksums["policy_indices"] = "0" * 64
    np.savez(out, **{**columns, "data_checksums": np.asarray(json.dumps(checksums))})
    before = out.read_bytes()
    with pytest.raises(ValueError, match="Incomplete source checksums|Checksum mismatch for policy_indices"):
        _export([_store(tmp_path / "b.db", other_game, "b")], out, "--single-threaded", "--append")
    assert out.read_bytes() == before


@pytest.mark.parametrize("cached", [False, True])
def test_serial_cli_reports_published_game_and_sample_counts(tmp_path, game, monkeypatch, cached):
    from unittest.mock import AsyncMock

    from app.training.export_cache import ExportCache
    from scripts import export_replay_dataset as cli

    cache = ExportCache(cache_dir=tmp_path / "cache")
    monkeypatch.setattr(cli, "get_export_cache", lambda: cache)
    emit = AsyncMock()
    monkeypatch.setattr("app.coordination.event_emission_helpers.safe_emit_event_async", emit)
    db = _store(tmp_path / "source.db", game, "one")
    target = tmp_path / "experimental_counts.npz"
    flags = ["--use-cache"] if cached else []
    assert _export([db], target, "--single-threaded", "--max-samples", "3", *flags) == 0
    rows, _, _ = _read(target)
    assert rows["game_ids"] == ["one"] * 3
    emit.assert_awaited_once()
    event, payload = emit.await_args.args
    assert event == "NPZ_EXPORT_COMPLETE"
    assert (payload["games_exported"], payload["samples_exported"]) == (1, 3)
    if cached:
        entry, = cache.cache_dir.glob("export_*.json")
        record = json.loads(entry.read_text())
        assert (record["games_exported"], record["samples_exported"]) == (1, 3)
        assert _export([db], target, "--single-threaded", "--max-samples", "3", *flags) == 0
        emit.assert_awaited_once()


def test_cached_serial_append_reports_the_joined_rows_once(tmp_path, game, other_game, monkeypatch):
    from unittest.mock import AsyncMock

    from app.training.export_cache import ExportCache
    from scripts import export_replay_dataset as cli

    cache = ExportCache(cache_dir=tmp_path / "cache")
    monkeypatch.setattr(cli, "get_export_cache", lambda: cache)
    emit = AsyncMock()
    monkeypatch.setattr("app.coordination.event_emission_helpers.safe_emit_event_async", emit)
    first = _store(tmp_path / "first.db", game, "first")
    second = _store(tmp_path / "second.db", other_game, "second")
    target = tmp_path / "experimental_append.npz"
    assert _export([first], target, "--single-threaded", "--max-samples", "3") == 0
    emit.reset_mock()
    flags = ["--single-threaded", "--append", "--use-cache", "--max-samples", "2"]
    assert _export([second], target, *flags) == 0
    rows, _, _ = _read(target)
    assert rows["game_ids"] == ["first"] * 3 + ["second"] * 2
    entry, = cache.cache_dir.glob("export_*.json")
    record = json.loads(entry.read_text())
    for report in (record, emit.await_args.args[1]):
        assert (report["games_exported"], report["samples_exported"]) == (2, 5)
    assert _export([second], target, *flags) == 0
    emit.assert_awaited_once()
