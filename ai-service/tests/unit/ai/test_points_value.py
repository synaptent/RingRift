"""The judgement for games with points, and the searches that can use it (AIConfig.race_scoring)."""

import math
import random
import time

import pytest

from app.ai import fast_turn_search
from app.ai.descent_ai import DescentAI
from app.ai.heuristic_ai import HeuristicAI
from app.ai.maxn_ai import BRSAI, MaxNAI
from app.ai.mcts_ai import MCTSAI
from app.ai.minimax_ai import MinimaxAI
from app.ai.native import build
from app.ai.points_value import points_value
from app.ai.turn_race import scored_value, static_value
from app.ai.turn_tactics import _moves_for
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameState, GameStatus
from app.training.initial_state import create_initial_state

TARGETS = {BoardType.SQUARE8: 48, BoardType.HEX8: 56}


def start(board=BoardType.SQUARE8, players=2, **rules):
    options = {
        "swapRuleEnabled": False, "ringsPerPlayer": 24, "scoring": "multiplier",
        "pointsTarget": TARGETS.get(board, 48), "territoryClaim": "keep-a-stack", **rules,
    }
    state = create_initial_state(board, players, rings_per_player_override=24)
    return GameState.model_validate({**state.model_dump(by_alias=True), "rulesOptions": options})


def positions(count, board=BoardType.SQUARE8):
    rng, state = random.Random(4), start(board)
    while count:
        state = GameEngine.apply_move(state, rng.choice(_moves_for(state)))
        if state.game_status != GameStatus.ACTIVE:
            state = start(board)
            continue
        count -= 1
        yield state


def player(kind, seat=1):
    return kind(seat, AIConfig(difficulty=7, think_time=100, rngSeed=1, race_scoring=True, use_neural_net=False))


@pytest.mark.parametrize("board", TARGETS)
def test_one_players_gain_is_the_others_loss(board):
    values = [points_value(s, 1) for s in positions(60, board)]
    assert values == [pytest.approx(-points_value(s, 2)) for s in positions(60, board)]
    assert len(set(values)) > 30


@pytest.mark.parametrize("board", TARGETS)
def test_the_compiled_whole_turn_search_judges_the_same(board, tmp_path, monkeypatch):
    """Also in the middle of a turn, whose points are not counted yet."""
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    monkeypatch.setattr(fast_turn_search, "_core", fast_turn_search.Core(build.build(tmp_path / "_turn_search.so")))
    monkeypatch.setattr(fast_turn_search, "_tried", True)
    seen = set()
    for state in positions(400, board):
        compiled = static_value(state, 1)
        if compiled is None:
            continue
        seen.add(state.current_phase)
        assert compiled == pytest.approx(points_value(state, 1), abs=1e-4)
        assert static_value(state, 2) == pytest.approx(-compiled)
    assert len(seen) >= 4


def test_it_matches_the_offline_program_it_was_fitted_in():
    """Terms counted by hand for one small position; the weights are the ones of the program."""
    state = start()
    # No stacks and full hands on both sides: only the bonus for having just moved is left.
    assert points_value(state, 2) == pytest.approx(-0.18931)
    after = GameEngine.apply_move(state, next(m for m in _moves_for(state) if m.placement_count == 2))
    # Player 1 has 2 of 24 rings on the board in one stack of two of its own; the turn goes on.
    mine = 2.30007 * (22 / 24) + 0.06217 * (2 / 24) + 0.08685 + 0.70700 * 0.2 + 0.29638 * 0.2
    assert points_value(after, 1) == pytest.approx(mine - 2.30007 + 0.18931)


@pytest.mark.parametrize("what", ("no points", "three players", "square19"))
def test_other_games_are_not_covered(what):
    state = {
        "no points": lambda: create_initial_state(BoardType.SQUARE8, 2),
        "three players": lambda: start(players=3),
        "square19": lambda: start(BoardType.SQUARE19),
    }[what]()
    assert points_value(state, 1) is None


@pytest.mark.parametrize("kind", (HeuristicAI, MinimaxAI, DescentAI, MCTSAI, MaxNAI, BRSAI))
def test_every_search_can_judge_by_it(kind):
    ai = player(kind)
    for state in positions(12):
        value = scored_value(ai, state)
        assert value == points_value(state, 1)
        expected = 0.99 * math.tanh(value / 2) if kind is DescentAI else 100 * value
        assert ai.evaluate_position(state) == pytest.approx(expected)


def test_the_tree_search_reads_log_odds_as_a_winning_chance():
    ai = player(MCTSAI)
    assert ai._squashed(100 * math.log(3)) == pytest.approx(0.5)  # three to one: 75% wins
    plain = MCTSAI(1, AIConfig(difficulty=7, think_time=100, rngSeed=1, use_neural_net=False))
    assert plain._squashed(100.0) == pytest.approx(math.tanh(0.1))


@pytest.fixture(scope="module")
def core(tmp_path_factory):
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fast_turn_search.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


def about_to_win():
    """A position in which no single step wins, but the rest of the turn can, with 47 of 48 points."""
    rng, state = random.Random(9), start()
    for _ in range(4000):
        state = GameEngine.apply_move(state, rng.choice(_moves_for(state)))
        if state.game_status != GameStatus.ACTIVE:
            state = start()
            continue
        moves = _moves_for(state)
        if state.current_phase != "ring_placement" or len(moves) < 30:
            continue
        points = (47, 0) if state.current_player == 1 else (0, 47)
        near = state.model_copy(update={"turn_points": state.turn_points.model_copy(update={"points": points})})
        if any(GameEngine.apply_move(near, m).game_status != GameStatus.ACTIVE for m in moves):
            continue
        found = fast_turn_search.search(near, near.current_player, time.time() + 5, 2**62, True)
        if found and found[0]:
            return near
    raise AssertionError("no such position")


@pytest.mark.parametrize("scored", (True, False))
def test_max_n_finds_a_win_that_needs_the_rest_of_the_turn(scored, core, monkeypatch):
    monkeypatch.setattr(fast_turn_search, "_core", core)
    monkeypatch.setattr(fast_turn_search, "_tried", True)
    state = about_to_win()
    me = state.current_player
    ai = MaxNAI(me, AIConfig(difficulty=9, think_time=3000, rngSeed=1, race_scoring=scored))
    while state.game_status == GameStatus.ACTIVE and state.current_player == me:
        moves = _moves_for(state)
        state = GameEngine.apply_move(state, moves[0] if len(moves) == 1 else ai.select_move(state))
    assert state.game_status != GameStatus.ACTIVE
    assert state.winner == me
