"""Tests for the input guards in app.ai.game_state_utils."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.ai.game_state_utils import (
    _infer_board_type,
    infer_num_players,
    infer_rings_per_player,
    victory_progress_for_player,
)
from app.models import BoardType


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
