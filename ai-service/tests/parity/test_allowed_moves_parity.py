"""The Python and TypeScript engines allow the same moves throughout recorded games."""

import shutil

import pytest

from app.game_engine import GameEngine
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
    assert report["differences"] == []


@pytest.mark.parametrize("change", ["one move missing", "one move twice"])
def test_a_changed_list_is_reported(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    real = GameEngine.get_valid_moves

    def changed(state, player):
        moves = real(state, player)
        if len(state.move_history) != 43:
            return moves
        return moves[1:] if change == "one move missing" else [*moves, moves[0]]

    monkeypatch.setattr(GameEngine, "get_valid_moves", staticmethod(changed))
    report = comparison.compare([GAMES], only="square8 2p")
    [difference] = report["differences"]
    assert difference["step"] == 43
    sides = (difference["onlyPython"], difference["onlyTypeScript"])
    assert [len(side) for side in sides] == ([0, 1] if change == "one move missing" else [1, 0])
