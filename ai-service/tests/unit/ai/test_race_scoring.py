"""AIConfig.race_scoring: minimax and Descent valuing positions by the ring race (off by default)."""

import math
import random

import pytest

from app.ai import fast_turn_search as fts
from app.ai import turn_race
from app.ai.descent_ai import DescentAI
from app.ai.minimax_ai import MinimaxAI
from app.ai.native import build
from app.ai.turn_race import static_value
from app.ai.turn_tactics import _moves_for
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus
from app.training.initial_state import create_initial_state
from tests.unit.ai.turn_search_compare import start

SCALE = {MinimaxAI: lambda v: 100 * v, DescentAI: lambda v: 0.99 * math.tanh(v / 2)}
METHODS = tuple(SCALE)


@pytest.fixture(scope="module")
def core(tmp_path_factory) -> fts.Core:
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fts.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


@pytest.fixture(autouse=True)
def use_core(core, monkeypatch):
    monkeypatch.setattr(fts, "_core", core)
    monkeypatch.setattr(fts, "_tried", True)


def positions(board, count, first=None):
    rng, state = random.Random(4), first or start(board)
    while count:
        state = GameEngine.apply_move(state, rng.choice(_moves_for(state)))
        if state.game_status != GameStatus.ACTIVE:
            state = start(board)
            continue
        count -= 1
        yield state


def player(method, seat=1, **options):
    return method(seat, AIConfig(difficulty=7, think_time=100, rngSeed=1, **options))


def test_it_is_off_unless_asked_for():
    assert AIConfig(difficulty=5).race_scoring is False


@pytest.mark.parametrize("board", (BoardType.SQUARE8, BoardType.HEX8))
@pytest.mark.parametrize("method", METHODS)
def test_values_come_from_the_ring_race(method, board):
    one, two = (player(method, seat, race_scoring=True) for seat in (1, 2))
    values = set()
    for state in positions(board, 40):
        value = one.evaluate_position(state)
        assert value == pytest.approx(SCALE[method](static_value(state, 1)))
        assert two.evaluate_position(state) == pytest.approx(-value)
        values.add(value)
    assert len(values) > 10


@pytest.mark.parametrize("method", METHODS)
def test_it_moves_without_loading_a_network(method):
    state = next(positions(BoardType.SQUARE8, 1))
    ai = player(method, state.current_player, race_scoring=True)
    assert ai.select_move(state) in _moves_for(state)
    assert getattr(ai, "nnue_evaluator", None) is None
    assert getattr(ai, "neural_net", None) is None


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("missing", ("board", "library", "3 players", "4 players"))
def test_what_the_scoring_does_not_cover_gets_the_hand_evaluation(method, missing, monkeypatch):
    if missing == "library":
        monkeypatch.setattr(fts, "_core", None)
    board = BoardType.SQUARE19 if missing == "board" else BoardType.SQUARE8
    first = create_initial_state(board, int(missing[0])) if "players" in missing else None
    race, hand = player(method, race_scoring=True), player(method, use_neural_net=False)
    warnings = []
    monkeypatch.setattr(turn_race.logger, "warning", lambda *args: warnings.append(args))
    for state in positions(board, 10, first):
        assert race.evaluate_position(state) == hand.evaluate_position(state)
    assert len(warnings) == 1  # once per player, not per position


@pytest.mark.parametrize("method", METHODS)
def test_a_state_that_cannot_be_read_gets_the_hand_evaluation(method, monkeypatch):
    def unreadable(_):
        raise KeyError("stacks")

    monkeypatch.setattr(fts, "encode", unreadable)
    race, hand = player(method, race_scoring=True), player(method, use_neural_net=False)
    state = next(positions(BoardType.SQUARE8, 1))
    assert race.evaluate_position(state) == hand.evaluate_position(state)
