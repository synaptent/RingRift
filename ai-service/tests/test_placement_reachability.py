"""Positive placement shortcuts must agree with movement and capture generation."""

import random

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, MarkerInfo, RingStack
from app.training.initial_state import create_initial_state

BOARDS = [BoardType.SQUARE8, BoardType.HEX8, BoardType.SQUARE19, BoardType.HEXAGONAL]


@pytest.mark.parametrize("board_type", BOARDS)
def test_empty_board_needs_no_hypothetical_models(board_type, monkeypatch):
    state = create_initial_state(board_type)
    positions = GameEngine._generate_all_positions(board_type, state.board.size)
    expected = [(p.to_key(), count) for p in positions for count in (1, 2, 3)]

    def unexpected(*args, **kwargs):
        pytest.fail("An unobstructed ordinary landing needs no hypothetical game state")

    monkeypatch.setattr(GameEngine, "_create_hypothetical_board_with_placement", unexpected)
    assert _choices(state) == expected
    assert GameEngine._has_any_valid_placement_fast(state, 1)


def _choices(state, limit=None):
    return [
        (m.to.to_key(), m.placement_count)
        for m in GameEngine._get_ring_placement_moves(state, 1, limit=limit)
    ]


@pytest.mark.parametrize("board_type", BOARDS)
@pytest.mark.parametrize("players", (2, 3, 4))
def test_full_ordered_surface_matches_independent_simulation(board_type, players):
    state = create_initial_state(board_type, num_players=players)
    board = state.board
    rng = random.Random(9701 + players)
    positions = GameEngine._generate_all_positions(board_type, board.size)
    cells = rng.sample(positions, len(positions))
    # Force dense edges, mixed caps, friendly and foreign marker landings.
    for pos in cells[:len(cells)//4]:
        board.collapsed_spaces[pos.to_key()] = rng.randint(1, players)
    for pos in cells[len(cells)//4:len(cells)//3]:
        board.markers[pos.to_key()] = MarkerInfo(position=pos, player=rng.randint(1, players), type="regular")
    for n, pos in enumerate(cells[-8:]):
        height = 1 + n % 5
        owner = rng.randint(2, players)
        board.stacks[pos.to_key()] = RingStack(
            position=pos, rings=[1] * (height-1) + [owner], stackHeight=height, capHeight=1,
            controllingPlayer=owner,
        )
        state.players[owner - 1].rings_in_hand -= 1
        state.players[0].rings_in_hand -= height - 1
    assert state.players[0].rings_in_hand >= 3
    before = state.model_dump()
    expected = []
    for pos in positions:
        key = pos.to_key()
        if key in board.collapsed_spaces or key in board.markers:
            continue
        for count in ((1,) if key in board.stacks else (1, 2, 3)):
            trial = GameEngine._create_hypothetical_board_with_placement(board, pos, 1, count)
            if GameEngine._has_any_movement_or_capture_after_hypothetical_placement(state, 1, pos, trial):
                expected.append((key, count))
    assert _choices(state) == expected
    assert _choices(state, 1) == expected[:1]
    assert GameEngine._has_any_valid_placement_fast(state, 1) == bool(expected)
    assert state.model_dump() == before
