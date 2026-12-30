"""Rounds counted by the real moves players made (RR-CANON-R174).

The positions are those of tests/unit/realMoves.test.ts. Whole games are compared with
TypeScript by scripts/check_optional_rules_parity.py --real-moves.
"""

from __future__ import annotations

import random

import pytest

from app.ai.tt_key import tt_key
from app.game_engine import GameEngine
from app.models import (
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    MarkerInfo,
    MoveType,
    Position,
    RealMoveCount,
    RingStack,
)
from app.rules.core import hash_game_state
from app.rules.default_engine import DefaultRulesEngine
from app.rules.final_ranking import final_ranking
from app.rules.mutable_state import MutableGameState
from app.rules.real_moves import has_real_move
from app.rules.serialization import deserialize_game_state, serialize_game_state
from app.training.initial_state import create_initial_state
from app.utils.victory_type import derive_victory_type

PLAYED = {"scoring": "multiplier", "pointsTarget": 1000, "realMoves": "played"}


def _count(idle=(), solo=0, solo_turns=0, turn=None) -> RealMoveCount:
    return RealMoveCount(idle=idle, solo=solo, soloTurns=solo_turns, turn=turn)


def _position(hands, opened=None, markers=(), stacks=(), rules=PLAYED, count=None, player=1) -> GameState:
    """An 8x8 board. ``opened``: the spaces that are not collapsed; the rest belongs to the players in turn."""
    state = create_initial_state(BoardType.SQUARE8, len(hands))
    state = GameState.model_validate(
        {**state.model_dump(by_alias=True), "rulesOptions": rules, "realMoves": count, "currentPlayer": player}
    )
    owner = 0
    for n in range(64) if opened else ():
        at = (n % 8, n // 8)
        if at not in opened:
            state.board.collapsed_spaces[f"{at[0]},{at[1]}"] = owner % len(hands) + 1
            owner += 1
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


def _name(move) -> str:
    at = lambda p: f"{p.x},{p.y}" if p else ""  # noqa: E731
    if move.type == MoveType.PLACE_RING:
        return f"place {at(move.to)} x{move.placement_count or 1}"
    if move.type == MoveType.SKIP_PLACEMENT:
        return "place nothing"
    return f"{at(move.from_pos)}>{at(move.to)}"


def _turn(state: GameState, *wanted: str) -> GameState:
    """One turn: at each step the first legal move that ``wanted`` names, or else the first one.

    The light search state has to reach the same count and the same ending.
    """
    player = state.current_player
    while True:
        moves = DefaultRulesEngine().get_valid_moves(state, player)
        if not moves:
            moves = [GameEngine.synthesize_bookkeeping_move(GameEngine.get_phase_requirement(state, player), state)]
        move = next((m for m in moves if _name(m) in wanted), moves[0])
        light = MutableGameState.from_immutable(state)
        undo = light.make_move(move)
        state = GameEngine.apply_move(state, move)
        # The last player with rings has one turn after another.
        over = (
            state.game_status != GameStatus.ACTIVE
            or state.current_player != player
            or state.current_phase == GamePhase.RING_PLACEMENT
        )
        if over:
            assert light.real_moves == state.real_moves
            assert (light.winner, light.is_game_over()) == (state.winner, state.game_status != GameStatus.ACTIVE)
        light.unmake_move(undo)
        if over:
            return state


PIT = {"opened": {(0, 0), (1, 0)}, "markers": [(1, 0, 2)]}
LOSE = ("place 0,0 x1", "0,0>1,0")
PLACE_NOTHING = "place nothing"


def test_a_single_ring_lost_on_a_marker_is_no_real_move():
    state = _position([3, 3], **PIT)
    assert not has_real_move(state, 1)
    after = _turn(state, *LOSE)
    assert after.game_status == GameStatus.ACTIVE
    assert after.players[0].eliminated_rings == 1
    assert after.real_moves == _count([1])


def test_the_count_starts_again_if_there_was_a_real_move():
    opened = PIT["opened"] | {(7, 7), (6, 7)}
    state = _position([3, 3], opened, PIT["markers"], count=_count([2], 2, 1))
    assert has_real_move(state, 1)
    assert _turn(state, *LOSE).real_moves == _count([], 2, 1)


def test_two_rings_are_a_real_move():
    state = _position([3, 3], {(0, 0), (1, 0), (2, 0)}, [(1, 0, 2), (2, 0, 2)], count=_count([2], 2, 2))
    assert has_real_move(state, 1)
    after = _turn(state, "place 0,0 x2", "0,0>2,0")
    assert after.players[0].eliminated_rings == 1
    assert after.real_moves == _count([], 1, 1)


def test_a_line_makes_the_turn_a_real_move():
    markers = [(1, 0, 1), (2, 0, 1), (3, 0, 1), (0, 1, 2)]
    after = _turn(_position([3, 3], {(0, 0), (1, 0), (2, 0), (3, 0), (0, 1)}, markers), "place 0,0 x1", "0,0>0,1")
    assert after.players[0].eliminated_rings == 1
    assert after.board.collapsed_spaces["0,0"] == 1
    assert after.real_moves == _count([], 1, 1)


def test_a_forced_elimination_starts_the_count_again():
    state = _position([0, 3], {(0, 0)}, stacks=[(0, 0, 1, 1, 2)], count=_count([2], 1, 2))
    after = _turn(state)
    assert after.move_history[-1].type == MoveType.FORCED_ELIMINATION
    assert after.real_moves == _count()


@pytest.mark.parametrize("seats", [2, 3, 4])
def test_a_round_without_a_real_move_ends_the_game_by_territory(seats):
    state = _position([3] * seats, **PIT)
    for key in list(state.board.collapsed_spaces)[:2]:
        state.board.collapsed_spaces[key] = seats
    for seat in range(1, seats + 1):
        assert (state.game_status, state.current_player) == (GameStatus.ACTIVE, seat)
        a, b = (0, 1) if seat % 2 else (1, 0)
        state = _turn(state, f"place {a},0 x1", f"{a},0>{b},0")
    assert (state.game_status, state.winner) == (GameStatus.COMPLETED, seats)
    assert derive_victory_type(state) == ("stalemate", "territory")
    assert final_ranking(state).ranks[seats] == 1


def test_rings_in_hand_count_as_eliminated_in_the_tiebreak():
    opened = PIT["opened"] | {(7, 7), (5, 7)}
    after = _turn(_position([2, 1], opened, PIT["markers"], [(7, 7, 2, 2)], count=_count([2])), *LOSE)
    assert after.winner == 1
    assert derive_victory_type(after) == ("stalemate", "eliminated_rings")


LOSE_BACK = ("place 1,0 x1", "1,0>0,0")


def _with_stack_of(player: int) -> dict:
    """Beside the pit a stack of two of ``player``, the only one with a real move. Too few stacks to claim."""
    rules = {**PLAYED, "territoryClaim": "keep-a-stack"}
    opened, markers = PIT["opened"] | {(7, 7), (6, 7), (5, 7)}, [*PIT["markers"], (6, 7, player)]
    return {"opened": opened, "markers": markers, "stacks": [(7, 7, player, player)], "rules": rules}


def test_the_other_player_has_a_full_turn_after_a_last_ring_is_lost():
    state = _turn(_position([1, 3], **PIT), *LOSE)
    assert (state.game_status, state.current_player) == (GameStatus.ACTIVE, 2)
    assert state.real_moves == _count([1])
    state = _turn(state, *LOSE_BACK)
    assert (state.game_status, state.winner) == (GameStatus.COMPLETED, 2)
    assert derive_victory_type(state) == ("stalemate", "eliminated_rings")


def test_the_game_goes_on_when_that_turn_has_a_real_move():
    state = _turn(_position([1, 3], **_with_stack_of(2)), *LOSE)
    assert (state.game_status, state.current_player) == (GameStatus.ACTIVE, 2)
    state = _turn(state, PLACE_NOTHING, "7,7>5,7")
    assert state.game_status == GameStatus.ACTIVE
    assert state.real_moves == _count([], 2, 1)


def test_the_third_player_has_a_full_turn_when_the_second_drops_out():
    state = _turn(_position([3, 1, 3], **PIT), *LOSE)
    state = _turn(state, *LOSE_BACK)
    # Two turns without a real move and two players still in, but one of these turns was
    # the turn of the player who is out.
    assert state.players[1].rings_in_hand == 0
    assert (state.game_status, state.current_player) == (GameStatus.ACTIVE, 3)
    assert state.real_moves == _count([1, 2])
    state = _turn(state, *LOSE)
    assert state.game_status == GameStatus.COMPLETED
    assert derive_victory_type(state)[0] == "stalemate"


def test_a_real_move_of_the_third_player_starts_the_round_again():
    state = _turn(_position([3, 1, 3], **_with_stack_of(3)), *LOSE)
    state = _turn(state, *LOSE_BACK)
    state = _turn(state, PLACE_NOTHING, "7,7>5,7")
    assert (state.game_status, state.current_player) == (GameStatus.ACTIVE, 1)
    assert state.real_moves == _count([], 3, 1)
    state = _turn(state, *LOSE)
    assert (state.game_status, state.current_player) == (GameStatus.ACTIVE, 3)
    assert state.real_moves == _count([1], 3, 1)


def test_without_the_option_nothing_is_counted():
    rules = {k: v for k, v in PLAYED.items() if k != "realMoves"}
    state = _turn(_position([3, 3], rules=rules, **PIT), *LOSE)
    state = _turn(state, "place 1,0 x1", "1,0>0,0")
    assert (state.game_status, state.real_moves) == (GameStatus.ACTIVE, None)


@pytest.mark.parametrize("rounds, winner", [(2, None), (3, 1)])
def test_the_last_player_with_real_moves_wins_although_the_other_could_move(rounds, winner):
    state = _position(
        [3, 3], markers=[(4, 5, 1)], stacks=[(0, 0, 1, 1), (7, 7, 2, 2)], count=_count([], 1, rounds), player=2
    )
    assert has_real_move(state, 2)
    after = _turn(state, "place 4,4 x1", "4,4>4,5")
    assert after.winner == winner
    assert after.real_moves == _count([], 1, rounds)
    if winner:
        assert derive_victory_type(after) == ("lps", None)


def test_the_last_player_wins_as_such_also_without_a_stack_left():
    opened = PIT["opened"] | {(7, 7), (6, 7)}
    state = _position([0, 1], opened, PIT["markers"], [(0, 0, 2)], count=_count([1], 2, 2), player=2)
    after = _turn(state, PLACE_NOTHING, "0,0>1,0")
    assert not after.board.stacks
    assert (after.game_status, after.winner) == (GameStatus.COMPLETED, 2)
    assert derive_victory_type(after) == ("lps", None)


def test_the_count_is_saved_and_tells_positions_apart():
    one, two = (_position([3, 3], count=_count([2], 1, n, "lost")) for n in (1, 2))
    assert deserialize_game_state(serialize_game_state(one)).real_moves == one.real_moves
    assert hash_game_state(one) != hash_game_state(two)
    assert tt_key(one, 1) != tt_key(two, 1)


@pytest.mark.parametrize("seed", range(6))
def test_the_light_search_state_counts_as_the_engine_does(seed):
    rng = random.Random(seed)
    players = 2 + seed % 3
    state = create_initial_state(BoardType.HEX8, players, rings_per_player_override=5)
    state = GameState.model_validate({**state.model_dump(by_alias=True), "rulesOptions": PLAYED})
    turns = 0
    while state.game_status == GameStatus.ACTIVE and turns < 40:
        player = state.current_player
        moves = DefaultRulesEngine().get_valid_moves(state, player)
        if not moves:
            moves = [GameEngine.synthesize_bookkeeping_move(GameEngine.get_phase_requirement(state, player), state)]
        lost = [m for m in moves if m.type == MoveType.MOVE_STACK and m.to.to_key() in state.board.markers]
        single = [m for m in moves if m.type == MoveType.PLACE_RING and (m.placement_count or 1) == 1]
        move = rng.choice((lost or single or moves) if rng.random() < 0.6 else moves)
        light = MutableGameState.from_immutable(state)
        light.make_move(move)
        state = GameEngine.apply_move(state, move)
        # Only the engine stops for each empty phase, so compare once the turn has passed on in both.
        if state.current_player != player and light.current_player != player:
            turns += 1
            assert light.real_moves == state.real_moves
            assert light.is_game_over() == (state.game_status != GameStatus.ACTIVE)
