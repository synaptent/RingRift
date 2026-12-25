"""The Python and TypeScript engines allow the same moves throughout recorded games."""

import shutil

import pytest

from app.models import MoveType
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
