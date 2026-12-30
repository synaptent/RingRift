"""Board indices shared by NNUE policy inference, search and dataset workers."""

from ..models import BoardType, Position


def pos_to_flat_index(pos: Position, board_size: int, board_type: BoardType) -> int:
    """Map a board position to the row-major policy grid, centering hex coordinates."""
    offset = (board_size - 1) // 2 if board_type in (BoardType.HEXAGONAL, BoardType.HEX8) else 0
    return (pos.y + offset) * board_size + (pos.x + offset)


def policy_move_indices(move: object, board_size: int, board_type: BoardType) -> tuple[int, int]:
    """Absent sources use the center. Absent destinations repeat the source index."""
    source = getattr(move, "from_pos", None)
    target = getattr(move, "to", None)
    start = (
        (board_size // 2) * (board_size + 1) if source is None else pos_to_flat_index(source, board_size, board_type)
    )
    end = start if target is None else pos_to_flat_index(target, board_size, board_type)
    return start, end
