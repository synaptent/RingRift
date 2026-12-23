"""The cached cell list, early placement check and region cache change no result."""

import random

import pytest

from app.ai.territory_cache import find_disconnected_regions_fast
from app.board_manager import BoardManager
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.rules.factory import get_rules_engine
from app.training.initial_state import create_initial_state


def _regions(regions):
    return [([p.to_key() for p in r.spaces], r.controlling_player, r.is_disconnected) for r in regions]


@pytest.mark.parametrize(
    "board,players,seed",
    [(BoardType.SQUARE8, 2, 1), (BoardType.HEX8, 2, 2), (BoardType.SQUARE8, 3, 3)],
)
def test_shortcuts_match_the_full_computation_along_a_game(board, players, seed):
    engine, rng = get_rules_engine(), random.Random(seed)
    state = create_initial_state(board, players)
    found_regions = False
    while state.game_status == GameStatus.ACTIVE:
        for player in range(1, players + 1):
            placements = GameEngine._get_ring_placement_moves(state, player)
            assert GameEngine._has_any_valid_placement_fast(state, player) == bool(placements)
            uncached = _regions(find_disconnected_regions_fast(state.board, player))
            found_regions |= bool(uncached)
            for _ in range(2):  # a miss, then a hit
                assert _regions(BoardManager.find_disconnected_regions(state.board, player)) == uncached
        state = engine.apply_move(state, rng.choice(engine.get_valid_moves(state, state.current_player)))
    assert found_regions


def test_callers_cannot_change_the_shared_cells_or_regions():
    state = create_initial_state(BoardType.SQUARE8, 2)
    cells = GameEngine._generate_all_positions(BoardType.SQUARE8, 8)
    cells.clear()
    assert len(GameEngine._generate_all_positions(BoardType.SQUARE8, 8)) == 64

    rng, engine = random.Random(1), get_rules_engine()
    while not (regions := BoardManager.find_disconnected_regions(state.board, 1)):
        state = engine.apply_move(state, rng.choice(engine.get_valid_moves(state, state.current_player)))
    before = _regions(regions)
    regions[0].spaces.clear()
    regions[0].controlling_player = 99
    assert _regions(BoardManager.find_disconnected_regions(state.board, 1)) == before
