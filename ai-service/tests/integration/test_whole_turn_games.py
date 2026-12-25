"""Games of the whole-turn player against itself: complete, marked, and good enough for the training export.

The games are made very short by few rings and a low victory threshold.
"""

from __future__ import annotations

import json
import random
from itertools import pairwise

import pytest

from app.ai import fast_turn_search as fts
from app.ai.native import build
from app.ai.turn_race import WEIGHTS, TurnRaceAI
from app.db.game_replay import GameReplayDB
from app.models import BoardType, GameStatus
from app.training.initial_state import create_initial_state
from app.training.replay_filter import replay_problem, stored_game_problem
from app.utils.numpy_utils import safe_load_npz
from app.utils.program_version import program_version
from scripts import run_whole_turn_selfplay as script
from scripts.export_replay_dataset import main as export

BOARDS = ["square8", "hex8"]


@pytest.fixture(scope="module")
def core(tmp_path_factory) -> fts.Core:
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fts.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


@pytest.fixture(autouse=True)
def short_games(core, monkeypatch):
    def few_rings(board, players):
        state = create_initial_state(board, players)
        for player in state.players:
            player.rings_in_hand = 5
        state.victory_threshold = 3
        return state

    monkeypatch.delenv("RINGRIFT_FAST_TURN_SEARCH", raising=False)
    monkeypatch.setattr(fts, "_core", core)
    monkeypatch.setattr(fts, "_tried", True)
    monkeypatch.setattr(script, "create_initial_state", few_rings)


def _arguments(output, board="square8", **changes):
    options = {"board": board, "games": 2, "cpu-seconds": 60, "seed": 7, "output": output, "think-ms": 20} | changes
    return [text for name, value in options.items() for text in (f"--{name}", str(value))]


def _counts(capsys):
    return json.loads(capsys.readouterr().out.splitlines()[-1])


def _games(path):
    return list(GameReplayDB(str(path)).iterate_games())


@pytest.mark.parametrize("board", BOARDS)
def test_games_are_complete_and_reach_the_training_file(board, tmp_path, capsys):
    database = tmp_path / "games.db"
    assert script.main(_arguments(database, board)) == 0
    counts = _counts(capsys)
    assert (counts["started"], counts["saved"], counts["discarded"]) == (2, 2, {})

    games = _games(database)
    assert len(games) == 2
    for meta, first, moves in games:
        assert stored_game_problem(database, meta["game_id"], first, moves) is None
        assert meta["game_status"] == "completed"
        about = json.loads(meta["metadata_json"])
        assert meta["source"] == about["source"] == "whole_turn_selfplay"
        assert about["move_selection"] == "whole-turn-search"
        assert about.items() >= program_version().items()
        assert (about["seed"], about["opening_turns"]) == (7, 4)
        assert about["player_settings"] == {
            "player": "turn_race", "think_time_ms": 20, "weights": list(WEIGHTS[BoardType(board)]),
            "search_options": {}, "compiled_search": build.source_hash(),
        }
        # Four turns of chance, and the step after them is the first of a turn
        opening = about["random_opening_moves"]
        assert about["chance_moves"] == list(range(opening))
        players = [move.player for move in moves[:opening + 1]]
        assert sum(one != two for one, two in pairwise(players)) == 4 and players[-1] != players[-2]
        # A value for each turn that was searched, all of them after the opening
        steps = [step for step, *_ in about["turn_values"]]
        assert steps and steps == sorted(set(steps))
        assert opening <= steps[0] and steps[-1] < len(moves)
        # The automatic steps are in the record, and nothing that looks like shares of a search
        assert {"no_line_action", "no_territory_action"} <= {move.type.value for move in moves}
        assert not GameReplayDB(str(database)).get_move_probs_batch([meta["game_id"]]).get(meta["game_id"])
    assert {json.loads(meta["metadata_json"])["game_index"] for meta, _, _ in games} == {0, 1}

    out = tmp_path / "experimental_out.npz"
    assert export([
        "--db", str(database), "--board-type", board, "--num-players", "2", "--output", str(out),
        "--board-aware-encoding", "--allow-noncanonical", "--min-moves", "2", "--single-threaded",
    ]) == 0
    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {meta["game_id"] for meta, _, _ in games}


def test_the_seed_decides_the_openings(tmp_path):
    def openings(name, seed):
        assert script.main(_arguments(tmp_path / name, seed=seed)) == 0
        found = {}
        for meta, _, moves in _games(tmp_path / name):
            about = json.loads(meta["metadata_json"])
            steps = moves[:about["random_opening_moves"]]
            found[about["game_index"]] = meta["rng_seed"], [(m.type, m.player, m.from_pos, m.to) for m in steps]
        return found

    first = openings("a.db", 1)
    assert first == openings("b.db", 1)
    assert first[0] != first[1]
    assert first != openings("c.db", 2)


def test_a_game_that_is_not_over_at_the_limit_is_not_stored(tmp_path, monkeypatch, capsys):
    checks = iter(range(10_000))
    monkeypatch.setattr(script.CpuLimit, "used", lambda self: 60.0 if next(checks) > 20 else 0.0)
    assert script.main(_arguments(tmp_path / "games.db")) == 0
    counts = _counts(capsys)
    assert (counts["started"], counts["saved"], counts["discarded"]) == (1, 0, {"CPU limit": 1})
    assert _games(tmp_path / "games.db") == []


def test_a_game_with_moves_of_another_player_is_not_stored(tmp_path, monkeypatch, capsys):
    def not_covered(*_):
        raise fts.Unsupported

    monkeypatch.setattr(TurnRaceAI, "_planned", not_covered)
    assert script.main(_arguments(tmp_path / "games.db")) == 0
    counts = _counts(capsys)
    assert (counts["started"], counts["saved"], counts["discarded"]) == (2, 0, {"position not covered": 2})
    assert _games(tmp_path / "games.db") == []


def test_a_search_that_switches_itself_off_stops_the_run(tmp_path, monkeypatch, capsys):
    def differs(*_):
        fts._switch_off("test")
        raise fts.Unsupported

    monkeypatch.setattr(TurnRaceAI, "_planned", differs)
    assert script.main(_arguments(tmp_path / "games.db")) == 1
    counts = _counts(capsys)
    assert (counts["started"], counts["saved"], counts["discarded"]) == (1, 0, {"position not covered": 1})
    assert "switched itself off" in counts["stopped"]


def test_a_game_that_does_not_replay_stops_the_run(tmp_path, monkeypatch, capsys):
    play = script.play_game

    def lose_a_step(*args):
        last, moves, about = play(*args)
        return last, [move for move in moves if move.type.value != "no_line_action"], about

    monkeypatch.setattr(script, "play_game", lose_a_step)
    assert script.main(_arguments(tmp_path / "games.db")) == 1
    counts = _counts(capsys)
    assert (counts["started"], counts["saved"], counts["discarded"]) == (1, 0, {"failed replay check": 1})
    assert "does not replay" in counts["stopped"]
    assert _games(tmp_path / "games.db") == []


def test_it_refuses_a_file_that_exists_and_a_missing_search(tmp_path, monkeypatch):
    file = tmp_path / "games.db"
    file.write_text("other games")
    assert script.main(_arguments(file)) == 1
    assert file.read_text() == "other games"
    monkeypatch.setattr(fts, "_core", None)
    assert script.main(_arguments(tmp_path / "new.db")) == 1
    assert not (tmp_path / "new.db").exists()


@pytest.mark.parametrize("missing", ["board", "games", "cpu-seconds", "seed", "output"])
def test_nothing_starts_without_its_limits(missing, tmp_path):
    arguments = _arguments(tmp_path / "games.db")
    at = arguments.index(f"--{missing}")
    with pytest.raises(SystemExit):
        script.main(arguments[:at] + arguments[at + 2:])


@pytest.mark.parametrize("changes", [{"games": 0}, {"cpu-seconds": 0}, {"cpu-seconds": "inf"}, {"board": "square19"}])
def test_limits_that_are_none_are_refused(changes, tmp_path):
    with pytest.raises(SystemExit):
        script.main(_arguments(tmp_path / "games.db", **changes))


@pytest.mark.parametrize("board", BOARDS)
def test_random_games_to_the_end_replay(board):
    """The way the steps are played leaves none out, also in full games with every kind of step."""
    for seed in range(3):
        state = first = create_initial_state(BoardType(board), 2)
        rng, moves = random.Random(seed), []
        while state.game_status == GameStatus.ACTIVE:
            moves.append(rng.choice(script._moves_for(state)))
            state = script._apply(state, moves[-1])
        assert replay_problem(first, moves, state.winner) is None
