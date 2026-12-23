"""Unit tests for batch_eval.py HEX8/HEXAGONAL 3D-key parity and bookkeeping move safety."""

from __future__ import annotations

import numpy as np

from app.ai.batch_eval import (
    BOARD_HEX,
    BoardArrays,
    batch_evaluate_positions,
    get_or_update_board_arrays,
    prepare_moves_for_batch,
)
from app.ai.lightweight_state import LightweightState
from app.models import BoardType, MarkerInfo, Move, MoveType, Position, RingStack
from app.training.initial_state import create_initial_state


def test_board_arrays_hex8_and_hexagonal_populate_from_canonical_3d_keys() -> None:
    """BoardArrays must populate stacks/markers/collapsed spaces from 3D 'x,y,z' hex keys."""
    for board_type, expected_cells in ((BoardType.HEX8, 61), (BoardType.HEXAGONAL, 469)):
        state = create_initial_state(board_type, num_players=2)
        state.board.stacks["0,0,0"] = RingStack(
            position=Position(x=0, y=0, z=0),
            rings=[1, 1],
            stack_height=2,
            cap_height=2,
            controlling_player=1,
        )
        state.board.markers["1,-1,0"] = MarkerInfo(
            player=2,
            position=Position(x=1, y=-1, z=0),
            type="regular",
        )
        state.board.collapsed_spaces["-1,1,0"] = 1

        lw = LightweightState.from_game_state(state)
        arrays = BoardArrays.from_lightweight_state(lw)

        assert arrays.board_type == BOARD_HEX
        assert arrays.num_positions == expected_cells
        assert np.sum(arrays.stack_owner == 1) == 1, f"{board_type}: 3D hex stack key was dropped!"
        assert np.sum(arrays.stack_height == 2) == 1
        assert np.sum(arrays.marker_owner == 2) == 1, f"{board_type}: 3D hex marker key was dropped!"
        assert np.sum(arrays.is_collapsed) == 1, f"{board_type}: 3D hex collapsed key was dropped!"

        # Also verify in-place update_from_lightweight_state preserves 3D key parity
        reused = get_or_update_board_arrays(lw, cached_arrays=arrays)
        assert reused is arrays
        assert np.sum(reused.stack_owner == 1) == 1
        assert np.sum(reused.marker_owner == 2) == 1
        assert np.sum(reused.is_collapsed) == 1


def test_batch_evaluate_positions_scores_hex_center_placement_higher_than_edge() -> None:
    """batch_evaluate_positions must resolve canonical 3D hex move keys from prepare_moves_for_batch."""
    state = create_initial_state(BoardType.HEX8, num_players=2)
    lw = LightweightState.from_game_state(state)
    arrays = BoardArrays.from_lightweight_state(lw)

    center_move = Move(
        id="m-center",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=0, y=0, z=0),
    )
    edge_move = Move(
        id="m-edge",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=4, y=0, z=-4),
    )

    prepared = prepare_moves_for_batch([center_move, edge_move], arrays.position_to_idx)
    scores = batch_evaluate_positions(arrays, prepared, player_number=1, weights={})

    assert len(scores) == 2
    assert scores[0] > scores[1], (
        f"Expected HEX8 center placement ({scores[0]}) to outscore edge placement ({scores[1]})"
    )


def test_prepare_moves_for_batch_handles_positionless_bookkeeping_moves() -> None:
    """prepare_moves_for_batch must not crash with AttributeError when move.to is None."""
    state = create_initial_state(BoardType.SQUARE8, num_players=2)
    lw = LightweightState.from_game_state(state)
    arrays = BoardArrays.from_lightweight_state(lw)

    bookkeeping = [
        Move(id="skip", type=MoveType.SKIP_PLACEMENT, player=1, to=None),
        Move(id="nma", type=MoveType.NO_MOVEMENT_ACTION, player=1, to=None),
        Move(id="swap", type=MoveType.SWAP_SIDES, player=2, to=None),
    ]

    prepared = prepare_moves_for_batch(bookkeeping, arrays.position_to_idx)
    assert len(prepared) == 3
    assert all(to_key == "" and move_type == -1 for _, to_key, _, move_type in prepared)
    scores = batch_evaluate_positions(arrays, prepared, player_number=1, weights={})
    assert len(scores) == 3


def test_lightweight_state_handles_game_over_phase_and_territory_objects() -> None:
    """LightweightState & BoardArrays must handle GAME_OVER phase and Territory objects safely."""
    from app.models import GamePhase, Territory

    state = create_initial_state(BoardType.HEX8, num_players=2)
    state = state.model_copy(update={"current_phase": GamePhase.GAME_OVER})
    state.board.territories["t1"] = Territory(
        spaces=[Position(x=0, y=0, z=0), Position(x=1, y=-1, z=0)],
        controlling_player=1,
        is_disconnected=False,
    )

    lw = LightweightState.from_game_state(state)
    arrays = BoardArrays.from_lightweight_state(lw)
    assert np.sum(arrays.territory_owner == 1) == 2

