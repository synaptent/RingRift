import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from app.models import BoardType, Position
from app.rules.geometry import BoardGeometry


@pytest.mark.parametrize(
    "board_type, from_pos, to_pos, expected",
    [
        # Square boards use Chebyshev (king-move) distance
        (
            BoardType.SQUARE8,
            Position(x=0, y=0),
            Position(x=3, y=4),
            4,
        ),
        (
            BoardType.SQUARE8,
            Position(x=2, y=2),
            Position(x=5, y=2),
            3,
        ),
        (
            BoardType.SQUARE19,
            Position(x=8, y=8),
            Position(x=10, y=13),
            5,
        ),
        # Hex boards use cube distance
        (
            BoardType.HEXAGONAL,
            Position(x=0, y=0, z=0),
            Position(x=1, y=-1, z=0),
            1,
        ),
        (
            BoardType.HEXAGONAL,
            Position(x=0, y=0, z=0),
            Position(x=2, y=-1, z=-1),
            2,
        ),
    ],
)
def test_calculate_distance(
    board_type: BoardType,
    from_pos: Position,
    to_pos: Position,
    expected: int,
) -> None:
    """BoardGeometry.calculate_distance mirrors TS core.calculateDistance.

    These cases cover Chebyshev distance on square boards and cube distance
    on hex boards.
    """
    dist = BoardGeometry.calculate_distance(board_type, from_pos, to_pos)
    assert dist == expected


def test_get_path_positions_square_straight_and_diagonal() -> None:
    """Path positions on square boards should match TS getPathPositions."""
    start = Position(x=0, y=0)

    # Horizontal ray
    end_horizontal = Position(x=3, y=0)
    path_h = BoardGeometry.get_path_positions(start, end_horizontal)
    assert [p.to_key() for p in path_h] == [
        "0,0",
        "1,0",
        "2,0",
        "3,0",
    ]

    # Diagonal ray
    end_diagonal = Position(x=3, y=3)
    path_d = BoardGeometry.get_path_positions(start, end_diagonal)
    assert [p.to_key() for p in path_d] == [
        "0,0",
        "1,1",
        "2,2",
        "3,3",
    ]


def test_get_path_positions_hexagonal() -> None:
    """Hexagonal paths should step in cube coordinates like TS
    getPathPositions.

    For a move from (0,0,0) to (2,-1,-1), the intermediate cube
    coordinate should be (1,0,0) after rounding.
    """
    start = Position(x=0, y=0, z=0)
    end = Position(x=2, y=-1, z=-1)

    path = BoardGeometry.get_path_positions(start, end)

    # Endpoints preserved
    assert path[0] == start
    assert path[-1] == end

    # One intermediate step with rounded cube coordinates
    assert len(path) == 3
    assert path[1] == Position(x=1, y=0, z=0)


def test_get_path_positions_degenerate_single_point() -> None:
    """When from == to, the path should contain exactly that position."""
    pos = Position(x=5, y=7)
    path = BoardGeometry.get_path_positions(pos, pos)
    assert path == [pos]


@pytest.mark.parametrize("board_type", [BoardType.HEX8, BoardType.HEXAGONAL])
def test_calculate_distance_hex_infers_missing_z(board_type: BoardType) -> None:
    """2D hex positions (z=None) must infer z = -x - y instead of z = 0."""
    assert BoardGeometry.calculate_distance(board_type, Position(x=0, y=0), Position(x=2, y=0)) == 2
    assert BoardGeometry.calculate_distance(board_type, Position(x=0, y=0), Position(x=1, y=1)) == 2
    assert BoardGeometry.calculate_distance(board_type, Position(x=-2, y=0), Position(x=2, y=0)) == 4
    assert BoardGeometry.calculate_distance(board_type, Position(x=2, y=0), Position(x=0, y=0, z=0)) == 2


def test_get_path_positions_mixed_2d_and_3d_hex() -> None:
    """Mixed 2D/3D hex endpoints must infer z=-x-y and preserve z on steps."""
    path_2d_to_3d = BoardGeometry.get_path_positions(Position(x=2, y=0), Position(x=0, y=0, z=0))
    assert path_2d_to_3d[1] == Position(x=1, y=0, z=-1)
    assert path_2d_to_3d[2] == Position(x=0, y=0, z=0)

    path_3d_to_2d = BoardGeometry.get_path_positions(Position(x=0, y=0, z=0), Position(x=2, y=0))
    assert path_3d_to_2d == [
        Position(x=0, y=0, z=0),
        Position(x=1, y=0, z=-1),
        Position(x=2, y=0, z=-2),
    ]
