import pytest

from app.models import BoardType, Move, MoveType, Position
from app.models.game_record import (
    MoveRecord,
    RRNCoordinate,
    _generate_rrn,
    parse_rrn_move,
    rrn_to_moves,
)


def test_signed_coordinates_and_canonical_decisions():
    src = Position(x=-2, y=1, z=1)
    target = Position(x=-1, y=0, z=1)
    dest = Position(x=0, y=-1, z=1)
    for board in (BoardType.HEX8, BoardType.HEXAGONAL):
        for notation, kind, start, end in [
            ("(-2,1,1)x(-1,0,1)-(0,-1,1)+", MoveType.CONTINUE_CAPTURE_SEGMENT, src, dest),
            ("R(-2,1,1)-(0,-1,1)/2", MoveType.RECOVERY_SLIDE, src, dest),
            ("F(0,-1,1)", MoveType.FORCED_ELIMINATION, None, dest),
            ("?no_movement_action", MoveType.NO_MOVEMENT_ACTION, None, None),
            ("?skip_capture", MoveType.SKIP_CAPTURE, None, None),
        ]:
            record = MoveRecord(moveNumber=1, player=1, thinkTimeMs=0, type=kind,
                                from_pos=start, to=end, captureTarget=target, recoveryOption=2)
            assert _generate_rrn(record, board) == notation
            assert parse_rrn_move(notation, board) == (kind, start, end)
        assert parse_rrn_move("O2", board)[0] == MoveType.CHOOSE_LINE_OPTION


@pytest.mark.parametrize("kind", [MoveType.RESIGN, MoveType.TIMEOUT])
def test_departure_tokens_in_compact_record(kind):
    record = MoveRecord(moveNumber=3, player=1, thinkTimeMs=0, type=kind)
    token = _generate_rrn(record, BoardType.SQUARE8)
    assert token == f"?{kind.value}"
    board, players, seed, moves = rrn_to_moves(f"square8:2:12345:Pa1 Ph8 {token}")
    assert (board, players, seed) == (BoardType.SQUARE8, 2, 12345)
    assert moves[2] == (kind, None, None)


@pytest.mark.parametrize("token", ["?claim", "?resign2", "?timeout+", "?move_ring", "?place_ring"])
def test_unknown_or_spatial_tokens_are_not_bare_actions(token):
    with pytest.raises(ValueError):
        parse_rrn_move(token, BoardType.SQUARE8)


def test_move_record_from_move_defaults_missing_think_time():
    move = Move(
        id="m-1",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=0, y=0),
        move_number=1,
    )
    assert move.think_time is None
    record = MoveRecord.from_move(move)
    assert record.move_number == 1
    assert record.think_time_ms == 0


@pytest.mark.parametrize("bad_coord", ["11", "!2", "a0", "a-1", "a+1", "a 1", ""])
def test_rrn_coordinate_parse_rejects_invalid_square_coordinates(bad_coord):
    with pytest.raises(ValueError):
        RRNCoordinate.parse(bad_coord, BoardType.SQUARE8)


@pytest.mark.parametrize("column", ["\u0130", "\u212a"])
def test_rrn_rejects_non_ascii_columns_before_lowercasing(column):
    with pytest.raises(ValueError, match="Invalid square coordinate"):
        rrn_to_moves(f"square19:2:_:P{column}1")


def test_rrn_keeps_ascii_column_case_compatibility():
    assert RRNCoordinate.parse("K1", BoardType.SQUARE19) == Position(x=10, y=0)


@pytest.mark.parametrize("bad_hex", ["(\u0661,\u0662)", "(1_0,0)", "(+1,0)", "(1, 2)", "(1,2,3,4)"])
def test_rrn_coordinate_parse_rejects_non_canonical_hex_coordinates(bad_hex):
    with pytest.raises(ValueError, match="Invalid hex coordinate"):
        RRNCoordinate.parse(bad_hex, BoardType.HEX8)
