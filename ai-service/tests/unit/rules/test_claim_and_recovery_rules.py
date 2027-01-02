"""When territory may be claimed and when a marker may slide (``territoryClaim`` and ``recovery``).

The positions are those of tests/unit/claimAndRecoveryRules.test.ts. Whole games are compared with
TypeScript by scripts/check_optional_rules_parity.py --option recovery=... --option territoryClaim=...
"""

from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from app.ai.fast_turn_search import Unsupported, encode
from app.ai.tt_key import tt_key
from app.game_engine import GameEngine
from app.models import BoardType, GameState, GameStatus, MarkerInfo, Move, MoveType, Position, RingStack
from app.rules.core import get_territory_victory_minimum, hash_game_state
from app.rules.default_engine import DefaultRulesEngine
from app.rules.exact_mutable_state import ExactMutableGameState
from app.rules.multiplier_scoring import far_ahead_player
from app.rules.mutable_state import MutableGameState
from app.rules.serialization import deserialize_game_state, serialize_game_state
from app.training.initial_state import create_initial_state

TARGET = 40


def _position(rules, hands, markers=(), stacks=(), opened=None, points=None) -> GameState:
    """8x8, player 1 to move. ``opened``: the spaces that are not collapsed; the rest is player 2's."""
    state = create_initial_state(BoardType.SQUARE8, len(hands))
    rules = {"scoring": "multiplier", "pointsTarget": TARGET, "realMoves": "played", **rules}
    turn = {"points": points, "ringsAtTurnStart": 0} if points else None
    state = GameState.model_validate({**state.model_dump(by_alias=True), "rulesOptions": rules, "turnPoints": turn})
    for n in range(64) if opened else ():
        if (n % 8, n // 8) not in opened:
            state.board.collapsed_spaces[f"{n % 8},{n // 8}"] = 2
    for x, y, who in markers:
        at = Position(x=x, y=y)
        state.board.markers[at.to_key()] = MarkerInfo(player=who, position=at, type="regular")
    for x, y, *rings in stacks:  # from the top down, as TypeScript writes them
        cap = next((i for i, ring in enumerate(rings) if ring != rings[0]), len(rings))
        state.board.stacks[f"{x},{y}"] = RingStack(
            position=Position(x=x, y=y), rings=rings[::-1], stackHeight=len(rings), capHeight=cap,
            controllingPlayer=rings[0],
        )
    for seat, hand in zip(state.players, hands, strict=True):
        seat.rings_in_hand = hand
    return state


def _types(state: GameState) -> set[str]:
    return {m.type.value for m in _moves(state)}


def _moves(state: GameState) -> list[Move]:
    player = state.current_player
    moves = DefaultRulesEngine().get_valid_moves(state, player)
    if not moves:
        moves = [GameEngine.synthesize_bookkeeping_move(GameEngine.get_phase_requirement(state, player), state)]
    return moves


def _play(state: GameState, *steps) -> GameState:
    """Each step: the type of the move and, if it matters, where it ends and starts."""
    for kind, *places in steps:
        move = next(
            m for m in _moves(state)
            if m.type.value == kind and [p.to_key() for p in (m.to, m.from_pos)[:len(places)]] == places
        )
        state = GameEngine.apply_move(state, move)
    return state


RING_BELOW = {"markers": [(0, 0, 1)], "stacks": [(5, 5, 2, 1)]}
WITH_STACK = {"markers": [(0, 0, 1)], "stacks": [(5, 5, 2, 1), (3, 6, 1)]}
OTHER = (6, 6, 2)
LINES = ("no_line_action",)


@pytest.mark.parametrize("recovery", ["no-placement", "empty-hand"])
def test_without_a_stack_a_ring_has_to_be_placed_if_it_can_be(recovery):
    assert _types(_position({"recovery": recovery}, [1, 5], **RING_BELOW)) == {"place_ring"}
    empty = _play(_position({"recovery": recovery}, [0, 5], **RING_BELOW), ("no_placement_action",))
    assert _types(empty) == {"skip_recovery", "recovery_slide"}


@pytest.mark.parametrize("recovery", ["no-placement", "empty-hand", "empty-hand-or-no-stack"])
def test_a_player_who_cannot_place_may_slide_with_rings_in_hand(recovery):
    state = _position(
        {"recovery": recovery}, [1, 5], markers=[(0, 0, 1)], stacks=[(0, 1, 2, 2, 1)], opened={(0, 0), (0, 1)}
    )
    assert _types(state) == {"no_placement_action"}
    assert _types(_play(state, ("no_placement_action",))) == {"skip_recovery", "recovery_slide"}


def test_sliding_may_replace_placing_but_then_there_is_no_pass():
    rules = {"recovery": "empty-hand-or-no-stack"}
    state = _position(rules, [1, 5], **RING_BELOW)
    assert _types(state) == {"place_ring", "skip_placement"}
    sliding = _play(state, ("skip_placement",))
    assert _types(sliding) == {"recovery_slide"}
    forged = next(iter(_moves(sliding))).model_copy(update={"type": MoveType.SKIP_RECOVERY, "from_pos": None})
    with pytest.raises(ValueError):
        GameEngine.apply_move(sliding, forged)
    assert _types(_position(rules, [1, 5], stacks=RING_BELOW["stacks"])) == {"place_ring"}
    earlier = _play(_position({}, [1, 5], **RING_BELOW), ("skip_placement",))
    assert _types(earlier) == {"skip_recovery", "recovery_slide"}


@pytest.mark.parametrize(
    "recovery, may", [(None, False), ("no-placement", False), ("empty-hand", True), ("empty-hand-or-no-stack", True)]
)
def test_a_player_with_stacks_and_an_empty_hand(recovery, may):
    rules = {"recovery": recovery} if recovery else {}
    state = _play(_position(rules, [0, 5], **WITH_STACK), ("no_placement_action",))
    assert _types(state) == ({"move_stack", "recovery_slide"} if may else {"move_stack"})


def test_the_hand_has_to_be_empty_when_the_turn_begins():
    state = _position({"recovery": "empty-hand"}, [1, 5], **WITH_STACK)
    assert "recovery_slide" not in _types(_play(state, ("skip_placement",)))
    assert "recovery_slide" not in _types(_play(state, ("place_ring", "6,1")))


def test_a_ring_below_an_own_ring_can_pay_for_the_slide():
    state = _position({"recovery": "empty-hand"}, [0, 5], markers=[(0, 0, 1)], stacks=[(3, 6, 1, 2, 1), (6, 2, 2)])
    state = _play(state, ("no_placement_action",), ("recovery_slide",))
    assert state.board.stacks["3,6"].rings == [2, 1]
    assert state.players[0].eliminated_rings == 1


def test_a_blocked_player_with_stacks_may_slide_or_pass_and_lose_a_cap():
    state = _position(
        {"recovery": "empty-hand", "territoryClaim": "keep-a-stack"}, [0, 5], markers=[(7, 7, 1)],
        stacks=[(0, 0, 1, 2, 1), (4, 4, 2)], opened={(0, 0), (4, 4), (7, 7), (7, 6)},
    )
    blocked = _play(state, ("no_placement_action",))
    assert _types(blocked) == {"skip_recovery", "recovery_slide"}
    passed = _play(blocked, ("skip_recovery",), LINES)
    assert _types(passed) == {"forced_elimination"}
    assert _play(blocked, ("recovery_slide",), LINES, ("no_territory_action",)).current_player == 2


def test_a_slide_is_no_real_move_and_by_choice_it_starts_the_count_again():
    state = _position({"recovery": "empty-hand"}, [0, 5], **WITH_STACK)
    data = {**state.model_dump(by_alias=True), "realMoves": {"idle": [2], "solo": 2, "soloTurns": 1}}
    state = _play(
        GameState.model_validate(data), ("no_placement_action",), ("recovery_slide",), LINES, ("no_territory_action",)
    )
    assert (state.real_moves.idle, state.real_moves.solo, state.real_moves.solo_turns) == ((), 2, 1)
    assert state.game_status == GameStatus.ACTIVE


@pytest.mark.parametrize(
    "claim, points, may",
    [
        ("keep-a-stack", [39, 0], False),
        ("stack-at-start", [39, 0], False),
        ("any-when-ahead", [39, 20], False),
        ("any-when-ahead", [20, 0], False),
        ("any-when-ahead", [21, 10], True),
        ("any-when-ahead", [10, 21], True),
    ],
)
def test_a_claim_by_a_player_who_began_without_a_stack(claim, points, may):
    state = _position(
        {"territoryClaim": claim}, [1, 5], markers=[(1, 0, 1), (0, 1, 1)], stacks=[OTHER], points=points
    )
    state = _play(state, ("place_ring", "4,3"), ("move_stack", "4,5"), LINES)
    assert ("choose_territory_option" in _types(state)) == may


@pytest.mark.parametrize("claim, may", [("keep-a-stack", False), ("stack-at-start", True), ("any-when-ahead", True)])
def test_the_only_stack_may_pay_if_it_was_there_at_the_start(claim, may):
    state = _position(
        {"territoryClaim": claim}, [0, 5], markers=[(1, 0, 1), (0, 1, 1)], stacks=[OTHER, (4, 3, 1)]
    )
    state = _play(state, ("no_placement_action",), ("move_stack", "4,5"), LINES)
    assert ("choose_territory_option" in _types(state)) == may


@pytest.mark.parametrize(
    "stacks, price",
    [([OTHER, (4, 3, 1, 1, 2, 1)], {("territory", "4,3")}), ([(6, 6, 2, 1, 1), (4, 3, 2)], {("recovery", "6,6")})],
)
def test_the_price_of_a_claim_after_a_slide(stacks, price):
    """A cap for a player who had a stack when the turn began, otherwise a ring below another."""
    rules = {"territoryClaim": "stack-at-start", "recovery": "empty-hand"}
    state = _position(rules, [0, 5], markers=[(1, 0, 1), (0, 2, 1)], stacks=stacks)
    state = _play(
        state, ("no_placement_action",), ("recovery_slide", "0,1", "0,2"), LINES, ("choose_territory_option",)
    )
    assert {(m.elimination_context, m.to.to_key()) for m in _moves(state)} == price


@pytest.mark.parametrize(
    "points, ahead", [([20, 0], None), ([21, 11], None), ([21, 10], 1), ([10, 3, 21], 3), ([10, 11, 21], None)]
)
def test_who_is_far_ahead(points, ahead):
    state = _position({}, [1] * len(points), points=points)
    assert far_ahead_player(state) == ahead
    assert far_ahead_player(MutableGameState.from_immutable(state)) == ahead


ALL = {"territoryClaim": "any-when-ahead", "recovery": "empty-hand-or-no-stack", "landSpaces": 32}


def test_what_the_turn_began_with_is_saved_and_tells_positions_apart():
    state = _play(_position(ALL, [5, 5]), ("place_ring", "4,3"))
    assert state.turn_points.stack_at_turn_start is False
    wire = serialize_game_state(state)
    assert wire["turnPoints"] == {"points": [0, 0], "ringsAtTurnStart": 0, "stackAtTurnStart": False}
    assert deserialize_game_state(wire).turn_points == state.turn_points
    other = state.model_copy(
        update={"turn_points": state.turn_points.model_copy(update={"stack_at_turn_start": True})}
    )
    assert hash_game_state(other) != hash_game_state(state)
    assert tt_key(other, 1) != tt_key(state, 1)
    plain = _play(_position({"territoryClaim": "keep-a-stack"}, [5, 5]), ("place_ring", "4,3"))
    assert serialize_game_state(plain)["turnPoints"] == {"points": [0, 0], "ringsAtTurnStart": 0}


def test_land_spaces_work_without_the_land_target():
    assert get_territory_victory_minimum(BoardType.SQUARE8, 2, {"landSpaces": 32}) == 32
    assert get_territory_victory_minimum(BoardType.SQUARE8, 2, {}) == 33


@pytest.mark.parametrize("name", ["territoryClaim", "recovery"])
def test_unknown_values_are_refused(name):
    with pytest.raises(ValidationError):
        _position({name: "other"}, [5, 5])


@pytest.mark.parametrize(
    "rules", [{"territoryClaim": "stack-at-start"}, {"territoryClaim": "any-when-ahead"}, {"recovery": "no-placement"}]
)
def test_the_compiled_search_declines_rules_it_does_not_know(rules):
    encode(_position({"territoryClaim": "keep-a-stack"}, [5, 5]))
    with pytest.raises(Unsupported):
        encode(_position(rules, [5, 5]))


@pytest.mark.parametrize("seed", range(6))
def test_the_mutators_and_the_exact_search_state_agree_with_the_engine(seed):
    rng, engine = random.Random(seed), DefaultRulesEngine()
    rules = {"scoring": "multiplier", "pointsTarget": 20, "realMoves": "played", **ALL}
    if seed % 2:
        rules |= {"territoryClaim": "stack-at-start", "recovery": "empty-hand"}
    state = create_initial_state(BoardType.SQUARE8, 2, rings_per_player_override=8)
    state = GameState.model_validate({**state.model_dump(by_alias=True), "rulesOptions": rules})
    exact = ExactMutableGameState.from_immutable(state)
    slides = 0
    for _ in range(300):
        if state.game_status != GameStatus.ACTIVE:
            break
        moves = _moves(state)
        rare = [m for m in moves if m.type in (MoveType.RECOVERY_SLIDE, MoveType.CHOOSE_TERRITORY_OPTION)]
        move = rng.choice(rare if rare and rng.random() < 0.5 else moves)
        slides += move.type == MoveType.RECOVERY_SLIDE
        assert engine.validate_move(state, move)
        mutated = engine._apply_move_with_mutators(state, move)
        light = MutableGameState.from_immutable(state)
        before = light.turn_points
        light.unmake_move(light.make_move(move))
        assert light.turn_points == before
        exact.make_move(move)
        state = GameEngine.apply_move(state, move)
        assert hash_game_state(exact.to_immutable()) == hash_game_state(state)
        assert mutated.board.stacks == state.board.stacks and mutated.board.markers == state.board.markers
    assert slides
