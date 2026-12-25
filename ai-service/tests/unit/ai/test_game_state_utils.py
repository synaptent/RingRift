"""Tests for the input guards and the threat choice in app.ai.game_state_utils."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from app.ai.game_state_utils import (
    _infer_board_type,
    infer_num_players,
    infer_rings_per_player,
    select_threat_opponent,
    select_threat_opponent_half_board_goal,
    victory_progress_for_player,
)
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, MarkerInfo, MoveType, Position, RingStack
from app.rules.core import BOARD_CONFIGS
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state

BOARDS = [BoardType.SQUARE8, BoardType.HEX8, BoardType.SQUARE19, BoardType.HEXAGONAL]


def position(board: BoardType, territory: list[int], eliminated: list[int] | None = None):
    """A position in which each player holds this many spaces and eliminated rings."""
    state = create_initial_state(board, num_players=len(territory))
    owners = [n for n, spaces in enumerate(territory, start=1) for _ in range(spaces)]
    state.board.collapsed_spaces = {f"{i},0": owner for i, owner in enumerate(owners)}
    # With a stack on the board the game can't end as a stalemate
    corner = Position(x=0, y=1)
    state.board.stacks[corner.to_key()] = RingStack(
        position=corner, rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1)
    for player, spaces, rings in zip(state.players, territory, eliminated or [0] * len(territory), strict=True):
        player.territory_spaces = spaces
        player.eliminated_rings = rings
    return state


def random_territory(rng: random.Random, board: BoardType, num_players: int) -> list[int]:
    cuts = sorted(rng.randint(0, BOARD_CONFIGS[board].total_spaces) for _ in range(num_players))
    spaces = [high - low for low, high in zip([0, *cuts], cuts, strict=False)]
    rng.shuffle(spaces)
    return spaces


@pytest.mark.parametrize("board", BOARDS)
@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_full_progress_means_that_the_victory_check_gives_the_win(board, num_players):
    rng = random.Random(205)
    wins = 0
    for _ in range(100):
        state = position(board, random_territory(rng, board, num_players))
        for minimum in (state.territory_victory_minimum, None):
            state.territory_victory_minimum = minimum
            rules = MutableGameState.from_immutable(state)
            winners = {rules.winner} if rules._check_victory_conditions() else set()
            for source in (state, rules):
                full = {n for n in range(1, num_players + 1) if victory_progress_for_player(source, n) == 1.0}
                assert full == winners
            wins += bool(winners)
    assert 20 < wins < 200


@pytest.mark.parametrize("territory, eliminated, threat", [
    # One space short of the 17 needed with 4 players, against 18 of 30 rings
    ([0, 16, 0, 0], [0, 0, 18, 0], 2),
    # The same 16 spaces, but the others hold 28 together: 29 would be needed
    ([12, 16, 0, 16], [0, 0, 18, 0], 3),
])
def test_threat_follows_the_goal_for_four_players(territory, eliminated, threat):
    assert select_threat_opponent(position(BoardType.SQUARE8, territory, eliminated), 1) == threat


@pytest.mark.parametrize("held, rings", [(15, 28), (16, 29)])
def test_spaces_collapsed_by_a_search_step_count(held, rings):
    """Player 2 slides over an own marker, which collapses. The search's state doesn't
    add that space to territory_spaces, but the victory check counts it."""
    state = position(BoardType.SQUARE8, [0, 0, 0, 0], [0, 0, rings, 0])
    state.board.stacks.clear()
    state.board.collapsed_spaces = {f"{n % 8},{6 + n // 8}": 2 for n in range(held)}
    state.players[1].territory_spaces = held
    for x, y, owner, height in ((0, 0, 2, 2), (7, 3, 1, 1), (5, 4, 3, 1), (7, 0, 4, 1)):
        space = Position(x=x, y=y)
        state.board.stacks[space.to_key()] = RingStack(
            position=space, rings=[owner] * height, stackHeight=height, capHeight=height, controllingPlayer=owner)
    marker = Position(x=1, y=0)
    state.board.markers[marker.to_key()] = MarkerInfo(player=2, position=marker, type="regular")
    state.current_player, state.current_phase = 2, GamePhase.MOVEMENT
    state.players[1].rings_in_hand = 0
    move = next(
        move for move in GameEngine.get_valid_moves(state, 2)
        if move.type == MoveType.MOVE_STACK and move.to.to_key() == "2,0"
    )
    search = MutableGameState.from_immutable(state)
    search.make_move(move)
    for after in (GameEngine.apply_move(state, move, trace_mode=True), search, search.to_immutable()):
        assert victory_progress_for_player(after, 2) == (held + 1) / 17
        assert select_threat_opponent(after, 1) == 2


def test_old_choice_for_existing_networks_ignores_the_board():
    """It has to stay as it was, fault included: half the board, and territory_spaces."""
    state = position(BoardType.SQUARE8, [0, 16, 0, 0], [0, 0, 18, 0])
    assert select_threat_opponent(state, 1) == 2
    assert select_threat_opponent_half_board_goal(state, 1) == 3
    state.players[1].territory_spaces = 20  # Now 20 of 33 against 18 of 30
    assert select_threat_opponent_half_board_goal(state, 1) == 2


def test_own_minimum_of_the_state_counts():
    state = position(BoardType.SQUARE8, [0, 6, 0])
    state.territory_victory_minimum = 8
    for source in (state, MutableGameState.from_immutable(state)):
        assert victory_progress_for_player(source, 2) == 6 / 8


def test_goal_is_derived_when_the_state_lacks_it():
    """hex8 with 3 players: 61 // 3 + 1 = 21 spaces, not 31. A lowered goal stays."""
    players = {n: SimpleNamespace(eliminated_rings=0, territory_spaces=spaces) for n, spaces in ((1, 0), (2, 10), (3, 0))}
    state = SimpleNamespace(board_type="HEX8", players=players, victory_threshold=24, territory_victory_threshold=31)
    assert victory_progress_for_player(state, 2) == pytest.approx(10 / 21)
    state.territory_victory_threshold = 12
    assert victory_progress_for_player(state, 2) == pytest.approx(10 / 12)


@pytest.mark.parametrize("board", BOARDS)
@pytest.mark.parametrize("threshold", [None, 12])
def test_two_players_are_measured_as_before(board, threshold):
    """Half the board, or the state's own goal, whatever the opponent holds."""
    rng = random.Random(205)
    for _ in range(200):
        rings = [rng.randint(0, 40), rng.randint(0, 40)]
        state = position(board, random_territory(rng, board, 2), rings)
        if threshold:
            state.territory_victory_threshold = threshold
        goal = threshold or BOARD_CONFIGS[board].total_spaces // 2 + 1
        for source in (state, MutableGameState.from_immutable(state)):
            for player in state.players:
                expected = max(
                    min(1.0, player.eliminated_rings / state.victory_threshold),
                    min(1.0, player.territory_spaces / goal),
                )
                assert victory_progress_for_player(source, player.player_number) == expected
                assert select_threat_opponent(source, player.player_number) == 3 - player.player_number


def test_infer_board_type_accepts_case_whitespace_and_hex_alias():
    assert _infer_board_type(SimpleNamespace(board_type="HEX8")) == BoardType.HEX8
    assert _infer_board_type(SimpleNamespace(board_type=" square8 ")) == BoardType.SQUARE8
    assert _infer_board_type(SimpleNamespace(board_type="hex")) == BoardType.HEXAGONAL
    assert (
        _infer_board_type(SimpleNamespace(board=SimpleNamespace(type="SQUARE19")))
        == BoardType.SQUARE19
    )


def test_bool_and_nonpositive_overrides_do_not_corrupt_thresholds():
    """Booleans must not be treated as threshold=1; <=0 ringsPerPlayer must fall back."""
    state = SimpleNamespace(
        board_type=BoardType.SQUARE8,
        max_players=True,
        players={
            1: SimpleNamespace(eliminated_rings=1, territory_spaces=1),
            2: SimpleNamespace(eliminated_rings=0, territory_spaces=0),
        },
        victory_threshold=True,
        territory_victory_minimum=True,
        territory_victory_threshold=True,
        rules_options={"ringsPerPlayer": 0},
    )
    # max_players=True ignored when players list empty
    assert infer_num_players(SimpleNamespace(players=[], max_players=True)) == 2
    # ringsPerPlayer=0 or True falls back to canonical 18
    assert infer_rings_per_player(state) == 18
    assert (
        infer_rings_per_player(
            SimpleNamespace(board_type=BoardType.SQUARE8, rules_options={"ringsPerPlayer": True})
        )
        == 18
    )
    # 1 ring / 18 and 1 territory / 33 (NOT 1/1 = 1.0!)
    prog = victory_progress_for_player(state, 1)
    assert prog == pytest.approx(1.0 / 18.0)
