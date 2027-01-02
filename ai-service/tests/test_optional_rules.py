"""Multiplier scoring and the keep-a-stack claim rule, as the TypeScript engine plays them.

tests/fixtures/optional-rules-games.json holds games of the shared engine with earlier rules of new
games, some with departures, and ruleset-games.json games with the three rulesets, as
``scripts/check_optional_rules_parity.py --standard expert --games 1 --seed 4003 --only "8 " --save FILE``
writes them. That script also compares any number of fresh games.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameState, GameStatus, Move, TurnPoints
from app.rules.core import hash_game_state
from app.rules.default_engine import DefaultRulesEngine
from app.rules.exact_mutable_state import ExactMutableGameState
from app.rules.multiplier_scoring import points_now, points_of, ring_progress
from app.rules.mutable_state import MutableGameState
from app.rules.serialization import deserialize_game_state, serialize_game_state
from app.training.initial_state import create_initial_state
from scripts.check_optional_rules_parity import replay, start

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
GAMES = json.loads((FIXTURES / "optional-rules-games.json").read_text())
RULESET_GAMES = json.loads((FIXTURES / "ruleset-games.json").read_text())
TWO_PLAYERS = GAMES[0]


def _name(game: dict) -> str:
    return f"{game['board']}-{game['players']}p-{game['rules']['pointsTarget']}-{game['seed']}"


def _moves(game: dict) -> list[Move]:
    extra = {"timestamp": "2026-01-01T00:00:00Z", "thinkTime": 0}
    return [Move.model_validate({**step["move"], "id": str(i), **extra}) for i, step in enumerate(game["steps"], 1)]


@pytest.mark.parametrize("trace_mode", [False, True])
@pytest.mark.parametrize("game", GAMES + RULESET_GAMES, ids=_name)
def test_games_of_the_shared_engine(game, trace_mode):
    assert replay(game, trace_mode=trace_mode) is None


@pytest.mark.parametrize("option", ["scoring", "territoryClaim", "recovery"])
def test_without_the_option_the_same_games_differ(option):
    assert any(replay(game, drop=option) for game in GAMES + RULESET_GAMES if option in game["rules"])


@pytest.mark.parametrize("game", GAMES + RULESET_GAMES, ids=_name)
def test_other_ways_to_apply_a_move_agree(game):
    """The mutator path, the exact search state (with undo) and a round trip as JSON."""
    engine = DefaultRulesEngine()
    state = start(game)
    exact = ExactMutableGameState.from_immutable(state)
    undo = []
    before = []
    for move in _moves(game):
        after = GameEngine.apply_move(state, move)
        if move.type.value not in ("resign", "timeout"):
            other = engine.apply_move(state, move)
            assert (hash_game_state(other), other.turn_points) == (hash_game_state(after), after.turn_points)
        before.append(hash_game_state(exact.to_immutable()))
        undo.append(exact.make_move(move))
        reached = exact.to_immutable()
        assert (hash_game_state(reached), reached.turn_points) == (hash_game_state(after), after.turn_points)
        wire = json.loads(json.dumps(serialize_game_state(after)))
        assert deserialize_game_state(wire).turn_points == after.turn_points
        assert MutableGameState.from_immutable(after).to_immutable().turn_points == after.turn_points
        state = after
    assert state.game_status == GameStatus.COMPLETED
    for token, expected in zip(reversed(undo), reversed(before), strict=True):
        exact.unmake_move(token)
        assert hash_game_state(exact.to_immutable()) == expected


def test_the_simplified_search_state_scores_too():
    """MutableGameState ends a turn after one action, so compare it only where a turn has one."""
    state = start(TWO_PLAYERS)
    scored = 0
    for move in _moves(TWO_PLAYERS):
        after = GameEngine.apply_move(state, move)
        mutable = MutableGameState.from_immutable(state)
        points = dict(enumerate(points_of(state)))
        token = mutable.make_move(move)
        if mutable.current_player == after.current_player and after.current_phase == GamePhase.RING_PLACEMENT:
            assert points_of(mutable.to_immutable()) == points_of(after)
            scored += points_of(after) != tuple(points.values())
        mutable.unmake_move(token)
        assert mutable.to_immutable().turn_points == state.turn_points
        state = after
    assert scored


def _with(rules: dict, **fields) -> GameState:
    state = create_initial_state(BoardType.SQUARE8, 2)
    return GameState.model_validate({**state.model_dump(by_alias=True), "rulesOptions": rules, **fields})


@pytest.mark.parametrize(
    "rules",
    [
        {"boardEdges": "joined"},
        {"territoryJoins": "corners"},
        {"scoring": "something else"},
        {"territoryClaim": "something else"},
        {"recovery": "something else"},
        {"landTarget": "something else"},
        {"claimStacks": "something else"},
        {"territoryRules": "something else"},
        {"realMoves": "something else"},
        {"leaveRing": "something else"},
        {"scoring": "multiplier", "pointsTarget": 0},
        {"scoring": "multiplier", "pointsTarget": 1001},
        {"scoring": "multiplier", "pointsTarget": 36.5},
        {"scoring": "multiplier", "pointsTarget": True},
        {"landSpaces": 0},
        {"landTarget": "alone", "landSpaces": 21.5},
    ],
)
def test_unknown_rules_are_refused(rules):
    with pytest.raises(ValidationError):
        _with(rules)


def test_points_need_one_number_for_each_seat():
    rules = {"scoring": "multiplier", "pointsTarget": 1000}
    assert _with(rules, turnPoints={"points": [3, 4], "ringsAtTurnStart": 1}).turn_points == TurnPoints(
        points=(3, 4), ringsAtTurnStart=1
    )
    with pytest.raises(ValidationError):
        _with(rules, turnPoints={"points": [3], "ringsAtTurnStart": 1})


def test_rings_alone_do_not_win_with_points():
    state = _with({"scoring": "multiplier", "pointsTarget": 36})
    state.players[0].eliminated_rings = state.victory_threshold + 5
    classic = _with({})
    classic.players[0].eliminated_rings = classic.victory_threshold + 5
    GameEngine._check_victory(state)
    GameEngine._check_victory(classic)
    assert (state.winner, classic.winner) == (None, 1)


def test_progress_is_points_and_not_rings():
    rules = {"scoring": "multiplier", "pointsTarget": 36}
    state = _with(rules, turnPoints={"points": [18, 0], "ringsAtTurnStart": 0})
    state.players[1].eliminated_rings = 17
    one, two = state.players
    assert ring_progress(state, one) == state.victory_threshold / 2
    assert ring_progress(state, two) == points_now(state, 2) == 0
    state.rules_options = {}
    assert (ring_progress(state, one), ring_progress(state, two)) == (0, 17)
