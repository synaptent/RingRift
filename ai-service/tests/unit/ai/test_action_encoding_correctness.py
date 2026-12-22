"""Regression tests for ActionEncoderHex and ActionEncoderSquare correctness."""

from __future__ import annotations

import pytest

from app.ai.neural_net.constants import INVALID_MOVE_INDEX
from app.ai.neural_net.hex_encoding import ActionEncoderHex
from app.ai.neural_net.square_encoding import ActionEncoderSquare8
from app.models import BoardState, BoardType, Move, MoveType, Position


def _make_move(
    move_type: MoveType,
    *,
    to: Position | None = None,
    from_pos: Position | None = None,
    placement_count: int | None = None,
) -> Move:
    return Move(
        id="m",
        type=move_type,
        player=1,
        to=to,
        from_pos=from_pos,
        placementCount=placement_count,
        timestamp="2026-01-01T00:00:00Z",
        thinkTime=0,
        moveNumber=1,
    )


def test_hex_encoder_rejects_non_collinear_moves():
    """Non-collinear hex displacements like (2, 1) or (2, -1) must return INVALID_MOVE_INDEX."""
    enc = ActionEncoderHex(board_size=9)
    board = BoardState(type=BoardType.HEX8, size=9)

    for to_pos in (Position(x=2, y=1, z=-3), Position(x=2, y=-1, z=-1), Position(x=-1, y=2, z=-1)):
        move = _make_move(
            MoveType.MOVE_STACK,
            from_pos=Position(x=0, y=0, z=0),
            to=to_pos,
        )
        assert enc.encode_move(move, board) == INVALID_MOVE_INDEX


def test_hex_encoder_handles_none_to_and_invalid_placement_count():
    """Hex encoder must return INVALID_MOVE_INDEX instead of crashing on to=None or count=0."""
    enc = ActionEncoderHex(board_size=9)
    board = BoardState(type=BoardType.HEX8, size=9)

    assert enc.encode_move(_make_move(MoveType.PLACE_RING, to=None), board) == INVALID_MOVE_INDEX
    assert (
        enc.encode_move(
            _make_move(MoveType.MOVE_STACK, from_pos=Position(x=0, y=0, z=0), to=None),
            board,
        )
        == INVALID_MOVE_INDEX
    )
    assert (
        enc.encode_move(
            _make_move(MoveType.PLACE_RING, to=Position(x=0, y=0, z=0), placement_count=0),
            board,
        )
        == INVALID_MOVE_INDEX
    )


def test_square_encoder_rejects_non_collinear_moves():
    """Non-collinear square displacements like (2, 1) or (2, -1) must return INVALID_MOVE_INDEX."""
    enc = ActionEncoderSquare8()
    board = BoardState(type=BoardType.SQUARE8, size=8)

    for from_pos, to_pos in [
        (Position(x=0, y=0), Position(x=2, y=1)),
        (Position(x=0, y=2), Position(x=2, y=1)),
        (Position(x=3, y=3), Position(x=1, y=4)),
    ]:
        move = _make_move(MoveType.MOVE_STACK, from_pos=from_pos, to=to_pos)
        assert enc.encode_move(move, board) == INVALID_MOVE_INDEX


def test_square_encoder_handles_none_to_and_invalid_placement_count():
    """Square encoder must reject to=None and out-of-range placement_count (0, 4, -1)."""
    enc = ActionEncoderSquare8()
    board = BoardState(type=BoardType.SQUARE8, size=8)

    assert enc.encode_move(_make_move(MoveType.PLACE_RING, to=None), board) == INVALID_MOVE_INDEX
    assert (
        enc.encode_move(
            _make_move(MoveType.MOVE_STACK, from_pos=Position(x=0, y=0), to=None),
            board,
        )
        == INVALID_MOVE_INDEX
    )
    for bad_count in (0, -1, 4):
        assert (
            enc.encode_move(
                _make_move(MoveType.PLACE_RING, to=Position(x=2, y=2), placement_count=bad_count),
                board,
            )
            == INVALID_MOVE_INDEX
        )


def test_valid_collinear_moves_still_encode():
    """Sanity check that valid collinear hex & square moves still encode cleanly."""
    hex_enc = ActionEncoderHex(board_size=9)
    hex_board = BoardState(type=BoardType.HEX8, size=9)
    valid_hex = _make_move(
        MoveType.MOVE_STACK,
        from_pos=Position(x=0, y=0, z=0),
        to=Position(x=2, y=-2, z=0),
    )
    assert hex_enc.encode_move(valid_hex, hex_board) != INVALID_MOVE_INDEX

    sq_enc = ActionEncoderSquare8()
    sq_board = BoardState(type=BoardType.SQUARE8, size=8)
    valid_sq = _make_move(
        MoveType.MOVE_STACK,
        from_pos=Position(x=1, y=1),
        to=Position(x=4, y=4),
    )
    assert sq_enc.encode_move(valid_sq, sq_board) != INVALID_MOVE_INDEX


@pytest.mark.parametrize("is_hex", [False, True])
def test_all_small_board_movement_rays_have_unique_indices(is_hex):
    """Test every pair of board cells against independent row, column and diagonal rules."""
    if is_hex:
        encoder = ActionEncoderHex(board_size=9)
        board = BoardState(type=BoardType.HEX8, size=9)
        cells = [Position(x=x, y=y, z=-x - y) for x in range(-4, 5) for y in range(-4, 5) if abs(x + y) <= 4]
    else:
        encoder = ActionEncoderSquare8()
        board = BoardState(type=BoardType.SQUARE8, size=8)
        cells = [Position(x=x, y=y) for x in range(8) for y in range(8)]
    used = set()
    for origin in cells:
        for dest in cells:
            dx, dy = dest.x - origin.x, dest.y - origin.y
            diagonal = dx + dy == 0 if is_hex else abs(dx) == abs(dy)
            on_ray = origin != dest and (dx == 0 or dy == 0 or diagonal)
            move = _make_move(MoveType.MOVE_STACK, from_pos=origin, to=dest)
            index = encoder.encode_move(move, board)
            if on_ray:
                assert index != INVALID_MOVE_INDEX and index not in used
                used.add(index)
            else:
                assert index == INVALID_MOVE_INDEX
