"""Regression tests for app.ai.numba_eval."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.ai.numba_eval import (
    decode_key,
    encode_key,
    evaluate_line_potential_numba,
    prepare_marker_arrays,
)


def test_prepare_marker_arrays_excludes_opponent_markers_from_line_potential():
    """Line potential must only count the player's own markers, not opponent markers."""
    markers = {
        "0,0": SimpleNamespace(player=1),
        "1,0": SimpleNamespace(player=2),
        "2,0": SimpleNamespace(player=2),
        "3,0": SimpleNamespace(player=2),
    }
    p1_pos, p1_keys = prepare_marker_arrays(markers, player_id=1)
    score = evaluate_line_potential_numba(
        p1_pos,
        p1_keys,
        board_type_is_hex=False,
        board_size=8,
        weight_two=1.0,
        weight_three=2.0,
        weight_four=5.0,
    )
    assert score == pytest.approx(0.0)


def test_encode_decode_key_handles_negative_hex_coordinates():
    """encode_key / decode_key round-trip must hold for negative hex axial coordinates."""
    for q, r in [(-12, -12), (-4, 4), (0, 0), (12, -12), (-1, -1)]:
        assert decode_key(encode_key(q, r)) == (q, r)
