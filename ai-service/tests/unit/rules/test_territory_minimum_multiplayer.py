"""3-4 player games use floor(totalSpaces / players) + 1 as the territory minimum.

Python-created states used to leave territory_victory_minimum unset, and the
victory check then fell back to the 2-player threshold (more than half the
board), so 3-4 player self-play and evaluation games kept going after a
territory win and could end with a different winner than the TS engine.
"""

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.rules.core import (
    BOARD_CONFIGS,
    get_state_territory_victory_minimum,
)
from app.training.initial_state import create_initial_state


@pytest.mark.parametrize("board_type", [BoardType.SQUARE8, BoardType.SQUARE19, BoardType.HEX8, BoardType.HEXAGONAL])
@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_initial_state_sets_territory_minimum(board_type, num_players):
    state = create_initial_state(board_type=board_type, num_players=num_players)
    expected = BOARD_CONFIGS[board_type].total_spaces // num_players + 1
    assert state.territory_victory_minimum == expected
    assert get_state_territory_victory_minimum(state) == expected


def test_minimum_derived_when_field_missing():
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=3)
    state = state.model_copy(update={"territory_victory_minimum": None})
    assert get_state_territory_victory_minimum(state) == 64 // 3 + 1


@pytest.mark.parametrize("field_set", [True, False])
def test_three_player_territory_win_at_23_of_64(field_set):
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=3)
    if not field_set:
        state = state.model_copy(update={"territory_victory_minimum": None})
    cells = [f"{x},{y}" for y in range(8) for x in range(8)]
    # P3 owns 23 collapsed cells, opponents 11 together: 23 >= 22 and 23 > 11.
    collapsed = dict.fromkeys(cells[:23], 3)
    collapsed.update(dict.fromkeys(cells[23:29], 1))
    collapsed.update(dict.fromkeys(cells[29:34], 2))
    state.board.collapsed_spaces.clear()
    state.board.collapsed_spaces.update(collapsed)
    GameEngine._check_victory(state)
    assert state.game_status == GameStatus.COMPLETED
    assert state.winner == 3
