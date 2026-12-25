"""The searches must get the move lists of the rules engine.

Nearly every search asks the engine itself. This test covers what can still
give it another list, on recorded games:

- the compiled turn search (app/ai/native/turn_search.cpp) makes its own lists.
  test_fast_turn_search.py compares it on random games and made-up positions,
  also with a choice for a long line, which no recorded game for two has;
- the move cache may return an older list;
- minimax asks for the list of a board that it changes in place and restores.

MaxN, BRS and Gumbel keep the engine's own states (app/ai/search_state.py), so
there is nothing to compare. The simplified board of MutableGameState follows
other rules on purpose and is left out.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from app.ai import (
    fast_turn_search as fts,
    move_cache,
)
from app.ai.mcts_tree import _move_key
from app.ai.native import build
from app.models import BoardType, GamePhase, GameStatus, Move, MoveType
from app.rules.exact_mutable_state import ExactMutableGameState
from app.rules.factory import get_rules_engine
from app.training.initial_state import create_initial_state
from tests.unit.ai import turn_search_compare as tsc

REPO = Path(__file__).resolve().parents[4]


def _game(name: str) -> tuple[BoardType, int, list[dict], dict]:
    if name == "hosted":  # recovery slides, chains of captures, the pie rule
        game = json.loads((REPO / "tests/fixtures/hosted-recovery-712.json").read_text())
        return BoardType.SQUARE8, 2, game["moves"], game["rulesOptions"]
    if name == "puzzle":  # a line, recovery slides
        puzzles = json.loads((REPO / "src/shared/puzzles/hex8_2p_chain_capture.json").read_text())["puzzles"]
        state = next(p["state"] for p in puzzles if p["id"] == "hex8_2p_87a53fd7-eb5_67")
        return BoardType.HEX8, 2, state["moveHistory"], state["rulesOptions"]
    if name == "four players":  # three choices for a long line; today's rules refuse the 189th move
        games = json.loads((REPO / "tests/fixtures/search-qualification/lone-seat.json").read_text())
        game = next(g for g in games if g["seed"] == 54019)
        return BoardType.SQUARE8, 4, game["moves"][:188], {}
    games = json.loads((REPO / "tests/fixtures/py-differential/games.json").read_text())
    game = next(g for g in games if g["board"] == "hex8" and g["players"] == 3)
    return BoardType.HEX8, 3, game["moves"], {}


def _replay(name: str):
    """Each position of a recorded game with the move that was played there."""
    board, players, moves, options = _game(name)
    state = create_initial_state(board, players)
    state.rules_options = options
    for number, played in enumerate(moves, 1):
        move = Move.model_validate({**played, "id": str(number), "timestamp": "2026-01-01T00:00:00Z", "thinkTime": 0})
        yield state, move
        state = get_rules_engine().apply_move(state, move)
        if state.game_status != GameStatus.ACTIVE:
            return  # older records go on with the empty entries of the last turn


def _moves(state) -> list[Move]:
    return get_rules_engine().get_valid_moves(state, state.current_player)


def _contents(moves: list[Move]) -> list[str]:
    return [m.model_dump_json(exclude={"id", "timestamp"}) for m in moves]


def _choices(moves: list[Move]) -> list[tuple]:
    """In no order: a rebuilt board may hold its stacks in another one, and the skip names the first of them."""
    keys = (_move_key(m) for m in moves if m.type != MoveType.SKIP_PLACEMENT)
    return [*sorted(keys, key=repr), *(m.type for m in moves if m.type == MoveType.SKIP_PLACEMENT)]


@pytest.fixture(scope="module")
def core(tmp_path_factory) -> fts.Core:
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fts.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


def test_the_compiled_search_on_recorded_games(core):
    compare = tsc.Comparison(core)
    for name in ("hosted", "puzzle"):
        for state, _ in _replay(name):
            _, after = compare.node(state)
            for side in after.values():  # one move off the game: more chains and lines
                if side.game_status == GameStatus.ACTIVE and side.current_phase in (
                    GamePhase.CHAIN_CAPTURE, GamePhase.LINE_PROCESSING):
                    compare.node(side, pick=lambda moves: [])
    assert not compare.differences, [{k: v for k, v in d.items() if k != "state"} for d in compare.differences[:3]]
    for kind in ("move recovery_slide", "move process_line", "move continue_capture_segment"):
        assert compare.count[kind], kind
    # The core leaves the offer to swap sides to the engine, and nothing else.
    assert sum(n for kind, n in compare.count.items() if kind.startswith("unsupported")) == 1


@pytest.mark.parametrize(("name", "kinds"), [
    ("hosted", "recovery_slide continue_capture_segment"),
    ("puzzle", "recovery_slide process_line"),
    ("four players", "choose_line_option continue_capture_segment"),
    ("three players", "recovery_slide process_line continue_capture_segment"),
])
def test_the_cache_and_the_board_of_minimax_on_recorded_games(name, kinds, monkeypatch):
    seen: Counter[str] = Counter()
    board = None
    for number, (state, played) in enumerate(_replay(name)):
        monkeypatch.setattr(move_cache, "USE_MOVE_CACHE", False)
        moves = _moves(state)
        seen.update(m.type.value for m in moves)
        side = moves[number * 7 % len(moves)]
        after = get_rules_engine().apply_move(state, side)
        after_moves = _moves(after)

        board = board or ExactMutableGameState.from_immutable(state)
        undo = board.make_move(side)
        assert _choices(_moves(board._build_immutable())) == _choices(after_moves), (number, side)
        assert _contents(_moves(board.to_immutable())) == _contents(after_moves), (number, side)
        board.unmake_move(undo)
        assert _choices(_moves(board._build_immutable())) == _choices(moves), number
        assert _contents(_moves(board.to_immutable())) == _contents(moves), number
        board.make_move(played)

        monkeypatch.setattr(move_cache, "USE_MOVE_CACHE", True)
        for position, expected in ((state, moves), (after, after_moves)) * 2:  # stored, then read
            assert _contents(_moves(position)) == _contents(expected), number
    assert move_cache.get_move_cache().stats()["hits"] > number / 2
    assert all(seen[kind] for kind in kinds.split()), seen
