"""Tests for app.ai.game_state_utils multiplayer territory threat & input guards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.ai.game_state_utils import (
    _infer_board_type,
    infer_num_players,
    infer_rings_per_player,
    select_threat_opponent,
    victory_progress_for_player,
)
from app.models import BoardType
from app.training.initial_state import create_initial_state


def test_select_threat_opponent_uses_4p_territory_victory_minimum():
    """In 4p square8 (minimum=17, legacy=33), 16 territory must outrank 18/30 elims."""
    state = create_initial_state(BoardType.SQUARE8, num_players=4)
    assert state.territory_victory_minimum == 17
    assert state.territory_victory_threshold == 33

    # P2 is 1 cell from immediate territory win (16/17 = 94.1%)
    state.players[1].territory_spaces = 16
    # P3 is at 18/30 = 60% elimination progress
    state.players[2].eliminated_rings = 18

    p2_prog = victory_progress_for_player(state, 2)
    p3_prog = victory_progress_for_player(state, 3)
    assert p2_prog == pytest.approx(16.0 / 17.0)
    assert p2_prog > p3_prog
    assert select_threat_opponent(state, perspective_player_number=1) == 2


def test_victory_progress_derives_3p_hex8_territory_minimum_when_field_absent():
    """Synthetic 3p hex8 state without territory_victory_minimum derives floor(61/3)+1=21."""
    players = {
        1: SimpleNamespace(eliminated_rings=0, territory_spaces=0),
        2: SimpleNamespace(eliminated_rings=0, territory_spaces=20),
        3: SimpleNamespace(eliminated_rings=12, territory_spaces=0),
    }
    state = SimpleNamespace(
        board_type="HEX8",
        players=players,
        victory_threshold=24,
        territory_victory_threshold=31,  # legacy 2p threshold
    )
    assert _infer_board_type(state) == BoardType.HEX8
    # 20 / 21 = 0.952 vs legacy 20 / 31 = 0.645
    assert victory_progress_for_player(state, 2) == pytest.approx(20.0 / 21.0)
    assert select_threat_opponent(state, perspective_player_number=1) == 2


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
