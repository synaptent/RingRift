"""What the players make of points: the ring race is a race for points, and caches keep them apart."""

from __future__ import annotations

import pytest
import torch

from app.ai.evaluation_provider import HeuristicEvaluator
from app.ai.game_state_utils import victory_progress_for_player
from app.ai.gpu_batch_state import BatchGameState
from app.ai.heuristic_ai import HeuristicAI
from app.ai.tt_key import tt_key
from app.ai.line_reward import line_reward_prefers_elimination
from app.models import AIConfig, BoardType, GamePhase, GameState, Move, Position, RingStack
from app.rules.default_engine import DefaultRulesEngine
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state

RULES = {"swapRuleEnabled": False, "scoring": "multiplier", "pointsTarget": 48, "ringsPerPlayer": 24}


def _state(points=(0, 0), out=(0, 0), rules=RULES) -> GameState:
    state = create_initial_state(BoardType.SQUARE8, 2, rings_per_player_override=24)
    for player, rings in zip(state.players, out, strict=True):
        player.eliminated_rings = rings
    for x, y, owner in ((1, 1, 1), (1, 5, 1), (5, 5, 2), (6, 2, 2)):
        at = Position(x=x, y=y)
        state.board.stacks[at.to_key()] = RingStack(
            position=at, rings=[owner, owner], stackHeight=2, capHeight=2, controllingPlayer=owner
        )
    turn = {"points": list(points), "ringsAtTurnStart": out[0]} if "scoring" in rules else None
    return GameState.model_validate({**state.model_dump(by_alias=True), "rulesOptions": rules, "turnPoints": turn})


def _judges():
    config = AIConfig(difficulty=3, rngSeed=1)
    return [HeuristicAI(1, config).evaluate_position, HeuristicEvaluator(1, config).evaluate]


@pytest.mark.parametrize("judge", _judges())
def test_the_heuristic_values_points(judge):
    level = judge(_state((10, 10), (5, 5)))
    assert judge(_state((40, 10), (5, 5))) > level > judge(_state((10, 40), (5, 5)))


@pytest.mark.parametrize("judge", _judges())
def test_eliminated_rings_near_the_old_threshold_are_no_threat(judge):
    """23 of 24 rings would all but win without points."""
    few, many = (judge(_state((0, 0), (0, rings))) for rings in (0, 23))
    assert many == pytest.approx(few, abs=abs(few) * 0.05 + 1)
    classic = {"swapRuleEnabled": False, "ringsPerPlayer": 24}
    few, many = (judge(_state((0, 0), (0, rings), classic)) for rings in (0, 23))
    assert many < few - 10


def test_progress_to_victory_is_points_over_target():
    state = _state((24, 12), (20, 1))
    assert victory_progress_for_player(state, 1) == 0.5
    assert victory_progress_for_player(MutableGameState.from_immutable(state), 1) == 0.5


def test_positions_with_other_points_have_other_keys():
    one, two = _state((10, 0)), _state((12, 0))
    assert tt_key(one, 1) != tt_key(two, 1)
    mutable = [MutableGameState.from_immutable(s) for s in (one, two)]
    assert tt_key(mutable[0], 1) != tt_key(mutable[1], 1)


def test_the_gpu_engine_refuses_rules_it_does_not_know():
    BatchGameState.from_single_game(_state(rules={}), torch.device("cpu"))
    for rules in (
        RULES, {"territoryClaim": "keep-a-stack"}, {"territoryRules": "land-target"}, {"realMoves": "played"},
        {"leaveRing": "either"}, {"landTarget": "alone"}, {"claimStacks": "one-player"}, {"landSpaces": 32},
        {"territoryClaim": "stack-at-start"}, {"recovery": "empty-hand"},
    ):
        with pytest.raises(ValueError, match="does not know"):
            BatchGameState.from_single_game(_state(rules=rules), torch.device("cpu"))


@pytest.mark.parametrize("light", [False, True])
def test_the_heuristic_plays_with_and_without_its_light_states(light, monkeypatch):
    monkeypatch.setattr("app.ai.heuristic_ai.USE_MAKE_UNMAKE", light)
    monkeypatch.setattr("app.ai.heuristic_ai.USE_BATCH_EVAL", light)
    if light:
        monkeypatch.setattr("app.ai.heuristic_ai.LightweightState.from_game_state", lambda *_: pytest.fail("used"))
    state = _state((40, 10), (5, 5))
    move = HeuristicAI(1, AIConfig(difficulty=3, rngSeed=1)).select_move(state)
    assert isinstance(move, Move) and move in DefaultRulesEngine().get_valid_moves(state, 1)


def test_a_line_reward_is_weighed_in_points():
    ahead_in_points = _state((12, 10), (1, 9))
    ahead_in_points.current_phase = GamePhase.LINE_PROCESSING
    assert line_reward_prefers_elimination(ahead_in_points, 1)
    behind = _state((10, 12), (9, 1))
    behind.current_phase = GamePhase.LINE_PROCESSING
    assert not line_reward_prefers_elimination(behind, 1)
    behind.turn_points = behind.turn_points.model_copy(update={"points": (46, 47)})  # one ring times two stacks wins
    assert line_reward_prefers_elimination(behind, 1)
