"""measure_game_quality.py: does it count the right turns, and does it notice games that can't be used?

The games are made very short by few rings and a low victory threshold, and play random legal moves.
"""

from __future__ import annotations

import itertools
import json
import random
import sqlite3
from types import SimpleNamespace

import pytest

from app.ai import fast_turn_search as fts
from app.ai.native import build
from app.ai.turn_tactics import _moves_for
from app.db.game_replay import GameReplayDB
from app.db.unified_recording import record_completed_game
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, Position, RingStack
from app.training.initial_state import create_initial_state
from app.utils.victory_type import derive_victory_type
from scripts import measure_game_quality as script

BOARDS = ["square8", "hex8"]


@pytest.fixture(scope="module")
def core(tmp_path_factory) -> fts.Core:
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fts.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


@pytest.fixture(autouse=True)
def judge(core, monkeypatch):
    monkeypatch.delenv("RINGRIFT_FAST_TURN_SEARCH", raising=False)
    monkeypatch.setattr(fts, "_core", core)
    monkeypatch.setattr(fts, "_tried", True)


def _game(board: str, seed: int):
    """Random legal moves to the end: first position, moves, last position."""
    rng = random.Random(seed)
    first = create_initial_state(BoardType(board), 2)
    for player in first.players:
        player.rings_in_hand = 5
    first.victory_threshold = 3
    state, moves = first, []
    while state.game_status == GameStatus.ACTIVE:
        moves.append(rng.choice(_moves_for(state)))
        state = GameEngine.apply_move(state, moves[-1], trace_mode=True)
    return first, moves, state


def _save(path, games, about=lambda moves: {"move_origins": ["search"] * len(moves)}):
    database = GameReplayDB(str(path))
    for number, (first, moves, last) in enumerate(games):
        assert record_completed_game(
            database, first, last, moves, game_id=f"game-{number}", store_history_entries=False,
            metadata={"termination_reason": derive_victory_type(last)[0], **about(moves)},
        )
    database.close()
    return path


def _measure(path, board, started, **changes):
    return script.measure_games(path, BoardType(board), started, **{"cpu_seconds": 300, "check_seconds": 10} | changes)


@pytest.mark.parametrize("board", BOARDS)
def test_whole_games_are_measured(board, tmp_path):
    games = [_game(board, seed) for seed in range(3)]
    report = _measure(_save(tmp_path / "games.db", games), board, 3, check_seconds=2, recheck=4)
    assert (report["games_usable"], report["problems"], report["stopped"]) == (3, {}, None)
    assert report["marks"]["all games usable"] == "passed"
    assert report["marks"]["takes wins"] == "undecided"  # Too few cases
    assert sum(report["wins_by_seat"].values()) == sum(report["endings"].values()) == 3
    assert report["move_origins"] == {"search": sum(len(moves) for _, moves, _ in games)}
    rechecked = report["rechecked_by_the_rules_engine"]
    assert rechecked["different"] == 0
    assert sum(rechecked.values()) == 4

    # Every game that a player wins in its own turn is one win taken
    won = 0
    for first, moves, last in games:
        turns, end = script.split_turns(first, moves, None)
        assert end.winner == last.winner
        won += turns[-1].state.current_player == last.winner
    assert report["wins_taken"]["right"] == won


def _turn(number, win):
    return SimpleNamespace(state=SimpleNamespace(current_player=number, answer=win), first_step=0, origins=set())


@pytest.mark.parametrize(("win", "next_win", "choices", "wins", "dangers"), [
    (True, False, set(), (0, 1, 0), (0, 0, 0)),  # A win was left
    (None, False, set(), (0, 0, 1), (0, 0, 0)),
    (False, True, {fts.SAFE, fts.LOSES}, (0, 0, 0), (0, 1, 0)),
    (False, True, {fts.SAFE}, (0, 0, 0), (0, 1, 0)),  # The danger was in a later step
    (False, False, {fts.SAFE, fts.LOSES}, (0, 0, 0), (1, 0, 0)),
    (False, False, {fts.OPEN, fts.LOSES}, (0, 0, 0), (1, 0, 0)),  # It has just found a safe way
    (False, None, {fts.SAFE, fts.LOSES}, (0, 0, 0), (0, 0, 1)),
    (False, True, {fts.OPEN, fts.LOSES}, (0, 0, 0), (0, 0, 1)),
    (False, False, {fts.SAFE}, (0, 0, 0), (0, 0, 0)),  # No danger
    (False, True, {fts.LOSES}, (0, 0, 0), (0, 0, 0)),  # Lost whatever it does
])
def test_what_counts_as_a_case(win, next_win, choices, wins, dangers, monkeypatch):
    turns = [_turn(1, win), _turn(2, next_win)]
    turns[1].origins = {"random"}  # Only the first turn is judged
    last = SimpleNamespace(winner=None)
    monkeypatch.setattr(script, "split_turns", lambda *_: (turns, last))
    monkeypatch.setattr(script, "position_key", lambda _: "")
    monkeypatch.setattr(script, "derive_victory_type", lambda _: ("territory", None))
    report = script.GamesReport(SimpleNamespace(can_win=lambda state: state.answer, choices=lambda _: choices))
    report.add(None, [], {"move_selection": "whole-turn-search"})
    assert (report.wins.right, report.wins.wrong, report.wins.unknown) == wins
    assert (report.dangers.right, report.dangers.wrong, report.dangers.unknown) == dangers
    assert report.left_out_turns == 1


@pytest.mark.parametrize("about", [
    lambda moves: {"move_origins": ["random"] * len(moves)},
    lambda moves: {"move_selection": "whole-turn-search", "random_opening_moves": len(moves)},
    lambda moves: {"move_selection": "heuristic-weights", "selection_settings": {"random_opening_moves": len(moves)}},
])
def test_random_turns_are_not_counted(about, tmp_path):
    game = _game("square8", 1)
    report = _measure(_save(tmp_path / "games.db", [game], about), "square8", 1)
    assert report["games_usable"] == 1
    assert report["wins_taken"]["cases"] == report["dangers_avoided"]["cases"] == 0
    assert report["turns_left_out_as_random"] == len(script.split_turns(game[0], game[1], None)[0])


def test_one_random_move_leaves_out_only_its_own_turn(tmp_path):
    first, moves, last = _game("square8", 1)
    turns = script.split_turns(first, moves, None)[0]
    origins = ["search"] * len(moves)
    origins[turns[1].first_step] = "random"
    path = _save(tmp_path / "games.db", [(first, moves, last)], lambda _: {"move_origins": origins})
    assert _measure(path, "square8", 1)["turns_left_out_as_random"] == 1


def test_repeated_and_missing_games(tmp_path):
    game = _game("square8", 1)
    file = tmp_path / "games.jsonl"
    file.write_text("{}\n{}\n{}\n")
    report = _measure(_save(tmp_path / "games.db", [game, game]), "square8", 4, game_file=file)
    assert report["repeated_games"] == 1
    assert report["marks"]["no repeated game"] == "failed"
    assert (report["games_started"], report["games_in_file"], report["games_in_database"]) == (4, 3, 2)
    assert report["marks"]["all games usable"] == "failed"
    with pytest.raises(RuntimeError, match="only 1 started"):
        _measure(tmp_path / "games.db", "square8", 1)


def test_a_damaged_game_is_a_problem_and_not_measured(tmp_path):
    path = _save(tmp_path / "games.db", [_game("square8", 1), _game("square8", 2)])
    with sqlite3.connect(path) as connection:
        connection.execute("DELETE FROM game_moves WHERE game_id = 'game-0' AND move_number = 2")
    connection.close()
    report = _measure(path, "square8", 2)
    assert report["games_usable"] == 1
    assert sum(report["problems"].values()) == 1
    assert report["marks"]["all games usable"] == "failed"


@pytest.mark.parametrize("about", [
    lambda moves: {"move_origins": ["search"]},
    lambda moves: {"move_origins": ["guess"] * len(moves)},
    lambda moves: {"move_selection": "unknown"},
    lambda moves: {},
])
def test_a_game_must_say_how_its_moves_were_chosen(about, tmp_path):
    path = _save(tmp_path / "games.db", [_game("square8", 1)], about)
    report = _measure(path, "square8", 1)
    assert report["games_usable"] == 0
    assert len(report["problems"]) == 1


def _with_stack(board, cell):
    state = create_initial_state(BoardType(board), 2)
    position = Position(**dict(zip("xyz", cell, strict=False)))
    state.board.stacks[position.to_key()] = RingStack(
        position=position, rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )
    return state


def test_turned_and_mirrored_positions_are_the_same():
    square = {(1, 0), (0, 1), (6, 0), (0, 6), (7, 1), (1, 7), (7, 6), (6, 7)}
    assert len({script.position_key(_with_stack("square8", cell)) for cell in square}) == 1
    # A cell of the hexagon has the same three distances after any turn or mirroring
    hexagon = {cell for sign in (1, -1) for cell in itertools.permutations((sign, 2 * sign, -3 * sign))}
    assert len(hexagon) == 12
    assert len({script.position_key(_with_stack("hex8", cell)) for cell in hexagon}) == 1
    assert script.position_key(_with_stack("square8", (1, 0))) != script.position_key(_with_stack("square8", (2, 0)))
    assert script.position_key(_with_stack("hex8", (1, 2, -3))) != script.position_key(_with_stack("hex8", (0, 3, -3)))


@pytest.mark.parametrize(("cases", "mark"), [
    (script.Cases(right=38, wrong=2), "passed"),
    (script.Cases(right=37, wrong=3), "failed"),
    (script.Cases(right=38, unknown=3), "failed"),  # Unknown counts as wrong
    (script.Cases(right=39), "undecided"),
])
def test_marks(cases, mark):
    assert cases.mark(0.95) == mark


@pytest.fixture(scope="module")
def positions(core, tmp_path_factory):
    """Turns from random games, sorted by what the judge says about them."""
    rows = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fts, "_core", core)
        patch.setattr(fts, "_tried", True)
        judge = script.Judge(300, 10)
        for seed in range(12):
            for turn in script.split_turns(*_game("square8", seed)[:2], None)[0]:
                kind = "win" if judge.can_win(turn.state) else None
                if kind is None and {fts.SAFE, fts.LOSES} <= judge.choices(turn.state):
                    kind = "pre"
                if kind and sum(row["kind"] == kind for row in rows) < 4:
                    state = json.loads(turn.state.model_dump_json(by_alias=True))
                    rows.append({"board": "square8", "kind": kind, "player": turn.state.current_player, "state": state})
    path = tmp_path_factory.mktemp("positions") / "positions.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


@pytest.mark.parametrize("player", ["random", "random-guarded", "whole-turn"])
def test_players_play_the_fixed_positions(player, positions, tmp_path, capsys):
    output = tmp_path / "result.json"
    arguments = ["positions", "--file", positions, "--board", "square8", "--player", player, "--think-ms", 100,
                 "--cpu-seconds", 300, "--output", output]
    assert script.main([str(argument) for argument in arguments]) == 0
    report = json.loads(output.read_text())
    assert json.loads(capsys.readouterr().out) == report
    assert report["faults"] == {}
    assert report["wins_taken"]["cases"] == report["dangers_avoided"]["cases"] == 4
    if player != "random":  # Both look for a win and for a safe turn first
        assert report["wins_taken"]["right"] == report["dangers_avoided"]["right"] == 4


def test_a_player_that_breaks_down_has_not_solved_the_position(positions, monkeypatch):
    class Broken:
        config = SimpleNamespace(turn_guard=None)
        player_number = 1

        def select_move(self, state):
            raise RuntimeError("no memory")

    monkeypatch.setattr(script, "make_player", lambda *_: Broken())
    options = SimpleNamespace(seed=1)
    report = script.measure_positions(positions, BoardType.SQUARE8, "random", options, 300, 10)
    assert report["faults"] == {"RuntimeError: no memory": 8}
    assert report["wins_taken"]["right"] == report["dangers_avoided"]["right"] == 0


def test_the_gumbel_player_needs_its_network():
    with pytest.raises(RuntimeError, match="--network"):
        script.make_player("gumbel", 1, BoardType.SQUARE8, SimpleNamespace(network=None), 1)


def test_limits_and_results_of_the_command(tmp_path, capsys):
    path, output = _save(tmp_path / "games.db", [_game("square8", 1)]), tmp_path / "result.json"
    arguments = ["games", "--db", path, "--board", "square8", "--started", 1, "--output", output, "--cpu-seconds"]
    assert script.main([str(argument) for argument in [*arguments, 1e-9]]) == 1
    report = json.loads(output.read_text())
    assert (report["stopped"], report["games_usable"]) == ("CPU limit", 0)
    assert report["marks"]["all games usable"] == "undecided"

    assert script.main([str(argument) for argument in [*arguments, 300]]) == 1  # Never writes over a result
    assert "exists" in capsys.readouterr().err
    assert json.loads(output.read_text()) == report


def test_without_the_compiled_search_nothing_is_measured(monkeypatch):
    monkeypatch.setattr(fts, "_core", None)
    with pytest.raises(RuntimeError, match="missing or switched off"):
        script.Judge(1, 1)
