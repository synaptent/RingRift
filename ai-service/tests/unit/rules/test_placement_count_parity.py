"""Placement legality matches the TS engine (15 Dec rules survey R3, R4).

R3: placement offered every count up to the largest legal one, assuming
lower counts are legal too. They need not be: a taller stack can capture
a stack a shorter one cannot, so in a hemmed-in corner only 2 or 3 rings
may be placeable.

R4: the no-dead-placement check counted a move that lands on a stack as
legal. In RingRift a stack never lands on another stack (that is a
capture, which needs cap height >= the target's cap); stacks block the
ray, as in the TS hasAnyLegalMoveOrCaptureFromOnBoard.
"""

from app._game_engine_legacy import GameEngine
from app.models import BoardType, GamePhase, Position


def _hemmed_corner(game_state_factory, board_state_factory, ring_stack_factory):
    """Square8; P2 [2,2] at (1,0); (0,1) and (1,1) collapsed.

    A stack at the corner (0,0) can only act along row 0, where (1,0) holds
    a cap-2 enemy stack: one ring can neither move nor capture, two or
    three rings can capture it.
    """
    board = board_state_factory(
        BoardType.SQUARE8,
        stacks={"1,0": ring_stack_factory(1, 0, [2, 2])},
        collapsed_spaces={"0,1": 2, "1,1": 2},
    )
    return game_state_factory(
        board=board, current_phase=GamePhase.RING_PLACEMENT, rings_in_hand=10
    )


def test_corner_offers_only_the_counts_that_can_act(
    game_state_factory, board_state_factory, ring_stack_factory
):
    state = _hemmed_corner(game_state_factory, board_state_factory, ring_stack_factory)
    moves = GameEngine._get_ring_placement_moves(state, 1)
    corner = sorted(m.placement_count for m in moves if m.to.x == 0 and m.to.y == 0)
    assert corner == [2, 3]


def test_landing_on_a_stack_is_not_a_move(board_state_factory, ring_stack_factory):
    # Own single ring at (0,0); its only open ray holds a cap-2 enemy stack
    # at distance 1. No non-capture landing and no capture (cap 1 < 2).
    board = board_state_factory(
        BoardType.SQUARE8,
        stacks={
            "0,0": ring_stack_factory(0, 0, [1]),
            "1,0": ring_stack_factory(1, 0, [2, 2]),
        },
        collapsed_spaces={"0,1": 2, "1,1": 2},
    )
    assert not GameEngine._has_any_legal_move_or_capture_from_on_board(
        BoardType.SQUARE8, Position(x=0, y=0), 1, board
    )


def test_open_cell_still_offers_all_counts(
    game_state_factory, board_state_factory, ring_stack_factory
):
    state = _hemmed_corner(game_state_factory, board_state_factory, ring_stack_factory)
    moves = GameEngine._get_ring_placement_moves(state, 1)
    centre = sorted(m.placement_count for m in moves if m.to.x == 4 and m.to.y == 4)
    assert centre == [1, 2, 3]


def test_placement_generator_agrees(game_state_factory, board_state_factory, ring_stack_factory):
    from app.rules.generators.placement import PlacementGenerator

    state = _hemmed_corner(game_state_factory, board_state_factory, ring_stack_factory)
    moves = PlacementGenerator().generate(state, 1)
    corner = sorted(m.placement_count for m in moves if m.to.x == 0 and m.to.y == 0)
    assert corner == [2, 3]


def test_hex8_generator_stays_on_the_61_cell_board(game_state_factory, board_state_factory):
    from app.rules.generators.placement import PlacementGenerator

    from app.rules.core import BOARD_CONFIGS

    board = board_state_factory(BoardType.HEX8)
    board.size = BOARD_CONFIGS[BoardType.HEX8].size
    state = game_state_factory(board_type=BoardType.HEX8, board=board, rings_in_hand=18)
    candidates = PlacementGenerator().generate(state, 1)
    counts = {(m.to.to_key(), m.placement_count) for m in candidates}
    expected = {(m.to.to_key(), m.placement_count) for m in GameEngine._get_ring_placement_moves(state, 1)}
    assert len(expected) == 61 * 3
    assert counts == expected
    assert PlacementGenerator().generate(state, 1, limit=0) == []
    assert len(PlacementGenerator().generate(state, 1, limit=1)) == 1


def test_custom_supply_caps_buried_and_controlled_rings(
    game_state_factory, board_state_factory, ring_stack_factory
):
    board = board_state_factory(
        BoardType.SQUARE8,
        stacks={"1,0": ring_stack_factory(1, 0, [1, 2]), "2,0": ring_stack_factory(2, 0, [1])},
    )
    state = game_state_factory(board=board, rings_in_hand=10)
    state.rules_options = {"ringsPerPlayer": 3}
    moves = GameEngine._get_ring_placement_moves(state, 1)
    assert {m.placement_count for m in moves} == {1}
    state.rules_options = {"ringsPerPlayer": 2}
    assert not GameEngine._has_valid_placements(state, 1)
    assert not GameEngine._get_ring_placement_moves(state, 1)
