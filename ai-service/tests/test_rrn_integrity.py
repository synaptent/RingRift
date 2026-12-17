from app.models import BoardType, MoveType, Position
from app.models.game_record import MoveRecord, _generate_rrn, parse_rrn_move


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
