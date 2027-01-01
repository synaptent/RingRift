"""The Python and TypeScript engines allow the same moves throughout recorded games."""

import json
import shutil
import sys
from io import StringIO

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, MoveType
from app.training.initial_state import create_initial_state
from scripts import compare_allowed_moves as comparison

GAMES = comparison.REPO / "tests/fixtures/py-differential/games.json"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not (comparison.REPO / "node_modules/tsx").exists(),
    reason="needs node and the repository's npm packages",
)


@pytest.mark.parametrize("board", ["square8", "hex8"])
def test_same_allowed_moves(board: str) -> None:
    report = comparison.compare([GAMES], only=f" {board} ")
    assert report["games"] == 3
    assert report["positions"] > 400
    assert report["stopped"] == []
    assert report["differences"] == []


@pytest.mark.parametrize(
    ("step", "change", "sides"),
    [
        pytest.param(43, lambda moves: moves[1:], (0, 1), id="a move missing"),
        pytest.param(43, lambda moves: [*moves, moves[0]], (1, 0), id="a move twice"),
        # Step 40 is a line phase without a line, where TypeScript itself returns an empty list.
        pytest.param(
            40,
            lambda moves: [moves[0].model_copy(update={"type": MoveType.NO_TERRITORY_ACTION})],
            (1, 1),
            id="the wrong entry when there is no choice",
        ),
        pytest.param(
            40,
            lambda moves: [moves[0].model_copy(update={"player": 3 - moves[0].player})],
            (1, 1),
            id="the wrong player when there is no choice",
        ),
    ],
)
def test_a_changed_list_is_reported(monkeypatch: pytest.MonkeyPatch, step, change, sides) -> None:
    real = comparison.allowed_moves

    def changed(state):
        moves = real(state)
        return change(moves) if len(state.move_history) == step else moves

    monkeypatch.setattr(comparison, "allowed_moves", changed)
    report = comparison.compare([GAMES], only="square8 2p")
    [difference] = report["differences"]
    assert difference["step"] == step
    assert (len(difference["onlyPython"]), len(difference["onlyTypeScript"])) == sides


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
def test_compare_preserves_the_recorded_turn_protocol(board, tmp_path, monkeypatch):
    # As in generate_py_differential_fixture.py --explicit-turns, use a short
    # prefix through a turn boundary. Evidence changes the cross-engine hash.
    state = create_initial_state(board_type=board, num_players=2)
    state = state.model_copy(update={"rules_options": {"turnProtocol": "explicit-v2"}})
    moves = []
    for _ in range(7):
        move = comparison.allowed_moves(state)[0]
        moves.append(
            move.model_dump(mode="json", by_alias=True, exclude_none=True, exclude={"id", "timestamp", "think_time"})
        )
        state = GameEngine.apply_move(state, move)
    assert state.turn_evidence

    classic = {"board": board.value, "players": 2, "seed": 1, "moves": []}
    explicit = {**classic, "seed": 2, "turnProtocol": "explicit-v2", "moves": moves}
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps([classic, explicit, classic]))
    observed = []
    real = comparison.allowed_moves

    def observe(state):
        observed.append((state.rules_options or {}).get("turnProtocol"))
        return real(state)

    monkeypatch.setattr(comparison, "allowed_moves", observe)
    report = comparison.compare([path])
    assert observed == [None, *(["explicit-v2"] * 8), None]
    assert report["positions"] == 10
    assert report["stopped"] == []
    assert report["differences"] == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"turnProtocol": "unknown"}, "turnProtocol"),
        ({"moves": [None, {}]}, "move 1"),
        ({"moves": [None]}, "move 1"),
        ({"moves": {}}, "moves"),
    ],
)
def test_cannot_report_a_match_for_bad_recordings(change, problem):
    game = {"board": "square8", "players": 2, "moves": [], **change}
    with pytest.raises(ValueError, match=problem):
        comparison.write_game("bad", game, StringIO())


def test_bad_suffix_fails_the_cli_without_a_partial_match(tmp_path, capfd, monkeypatch):
    valid = {"board": "square8", "players": 2, "seed": 1, "moves": []}
    broken = {**valid, "seed": 2, "moves": [None]}
    path = tmp_path / "broken.json"
    path.write_text(json.dumps([valid, broken]))
    monkeypatch.setattr(sys, "argv", ["compare_allowed_moves", str(path)])
    with pytest.raises(SystemExit) as error:
        comparison.main()
    assert error.value.code == 2
    out, err = capfd.readouterr()
    assert "positions differ" not in out
    assert "broken.json: square8 2p seed 2" in err and "move 1" in err
    assert "EPIPE" not in err
