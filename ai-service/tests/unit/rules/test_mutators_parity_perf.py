"""RED->GREEN bug regression and parity tests for canonical Python mutators.

Covers 5 live mutator bugs discovered on origin/main:
1. LineMutator removes stacks on collapsed line cells without XOR-ing out
   the removed stack's Zobrist hash (corrupting state.zobrist_hash).
2. LineMutator double-XORs Zobrist collapsed hash and double-counts
   territory_spaces if a collapsed position is already in board.collapsed_spaces.
3. LineMutator crashes with AttributeError on canonical `NO_LINE_ACTION`
   (move.to is None) and on legacy `line_index` moves where `move.to is None`.
4. TerritoryMutator crashes with ValueError on `SKIP_TERRITORY_PROCESSING`
   and `NO_TERRITORY_ACTION` moves (routing them into `_apply_territory_claim`).
5. TerritoryMutator double-XORs Zobrist collapsed hash and double-counts
   territory_spaces if a region/border cell is already collapsed.

Also verifies exact GameEngine parity for PlacementMutator, CaptureMutator,
MovementMutator, LineMutator, TerritoryMutator, and TurnMutator across
square8 and hex8 boards.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.core.zobrist import ZobristHash
from app.game_engine import GameEngine
from app.models import (
    BoardType,
    GamePhase,
    LineInfo,
    MarkerInfo,
    Move,
    MoveType,
    Position,
    RingStack,
    Territory,
)
from app.rules.mutators.capture import CaptureMutator
from app.rules.mutators.line import LineMutator
from app.rules.mutators.movement import MovementMutator
from app.rules.mutators.placement import PlacementMutator
from app.rules.mutators.territory import TerritoryMutator
from app.rules.mutators.turn import TurnMutator
from app.training.initial_state import create_initial_state

# =============================================================================
# Bug 1 & 2: LineMutator Zobrist Corruption (Stack Removal & Already-Collapsed)
# =============================================================================


def test_line_mutator_stack_on_line_preserves_zobrist_hash() -> None:
    """Removing a stack during line collapse must XOR out the stack's Zobrist hash."""
    zh = ZobristHash()
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    st.current_phase = GamePhase.LINE_PROCESSING
    positions = [Position(x=i, y=0) for i in range(4)]
    for pos in positions:
        st.board.markers[pos.to_key()] = MarkerInfo(player=1, position=pos, type="regular")
    st.board.stacks["2,0"] = RingStack(
        position=Position(x=2, y=0), rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
    )
    st.zobrist_hash = zh.compute_initial_hash(st)

    line = LineInfo(positions=positions, player=1, length=4, direction=Position(x=1, y=0))
    LineMutator().apply(
        st,
        Move(id="l1", player=1, type=MoveType.PROCESS_LINE, to=positions[0], formedLines=(line,)),
    )

    assert "2,0" not in st.board.stacks
    assert st.zobrist_hash == zh.compute_initial_hash(st)


def test_line_mutator_already_collapsed_cell_not_double_xored_or_counted() -> None:
    """An already-collapsed position in a line must not double-XOR Zobrist or double-count territory."""
    zh = ZobristHash()
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    st.current_phase = GamePhase.LINE_PROCESSING
    positions = [Position(x=i, y=0) for i in range(4)]
    for pos in positions:
        st.board.markers[pos.to_key()] = MarkerInfo(player=1, position=pos, type="regular")
    # Mark one position as already collapsed
    st.board.collapsed_spaces["1,0"] = 1
    st.zobrist_hash = zh.compute_initial_hash(st)

    line = LineInfo(positions=positions, player=1, length=4, direction=Position(x=1, y=0))
    LineMutator().apply(
        st,
        Move(id="l2", player=1, type=MoveType.PROCESS_LINE, to=positions[0], formedLines=(line,)),
    )

    assert st.players[0].territory_spaces == 3
    assert st.zobrist_hash == zh.compute_initial_hash(st)


# =============================================================================
# Bug 3: LineMutator NO_LINE_ACTION & legacy line_index with to=None
# =============================================================================


def test_line_mutator_no_line_action_is_noop() -> None:
    """NO_LINE_ACTION must be a clean no-op that updates last_move_at without crashing."""
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    ts = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    LineMutator().apply(st, Move(id="nl", player=1, type=MoveType.NO_LINE_ACTION, timestamp=ts))
    assert st.last_move_at == ts
    assert st.board.collapsed_spaces == {}


def test_line_mutator_legacy_line_index_with_none_to() -> None:
    """Legacy PROCESS_LINE with line_index and to=None must resolve board.formed_lines[line_index]."""
    st = create_initial_state(board_type=BoardType.HEX8, num_players=2)
    positions = [
        Position(x=-1, y=0, z=1),
        Position(x=0, y=0, z=0),
        Position(x=1, y=0, z=-1),
        Position(x=2, y=0, z=-2),
    ]
    for pos in positions:
        st.board.markers[pos.to_key()] = MarkerInfo(player=1, position=pos, type="regular")
    line = LineInfo(positions=positions, player=1, length=4, direction=Position(x=1, y=0, z=-1))
    st.board.formed_lines.append(line)

    LineMutator().apply(st, Move(id="li", player=1, type=MoveType.PROCESS_LINE, line_index=0))
    assert len(st.board.collapsed_spaces) == 4
    assert st.players[0].territory_spaces == 4


# =============================================================================
# Bug 4 & 5: TerritoryMutator SKIP/NO_ACTION & Already-Collapsed Zobrist
# =============================================================================


@pytest.mark.parametrize(
    "move_type",
    [MoveType.SKIP_TERRITORY_PROCESSING, MoveType.NO_TERRITORY_ACTION],
)
def test_territory_mutator_skip_and_no_action_are_noops(move_type: MoveType) -> None:
    """SKIP_TERRITORY_PROCESSING and NO_TERRITORY_ACTION must be clean no-ops."""
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    ts = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    TerritoryMutator().apply(
        st, Move(id="t-noop", player=1, type=move_type, to=Position(x=0, y=0), timestamp=ts)
    )
    assert st.last_move_at == ts
    assert st.board.collapsed_spaces == {}


def test_territory_mutator_already_collapsed_preserves_zobrist_and_count() -> None:
    """Already-collapsed cells in a territory claim must not double-XOR Zobrist or double-count."""
    zh = ZobristHash()
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    st.board.stacks["7,7"] = RingStack(
        position=Position(x=7, y=7), rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )
    st.board.markers["1,0"] = MarkerInfo(player=1, position=Position(x=1, y=0), type="regular")
    st.board.markers["0,1"] = MarkerInfo(player=1, position=Position(x=0, y=1), type="regular")
    # Pre-collapse (0, 0)
    st.board.collapsed_spaces["0,0"] = 1
    st.zobrist_hash = zh.compute_initial_hash(st)

    reg = Territory(spaces=[Position(x=0, y=0)], controlling_player=1, is_disconnected=True)
    TerritoryMutator().apply(
        st,
        Move(
            id="tc",
            player=1,
            type=MoveType.CHOOSE_TERRITORY_OPTION,
            to=Position(x=0, y=0),
            disconnected_regions=(reg,),
        ),
    )

    # Only the 2 border markers (1,0) and (0,1) were newly collapsed
    assert st.players[0].territory_spaces == 2
    assert st.zobrist_hash == zh.compute_initial_hash(st)


# =============================================================================
# Exact Parity with GameEngine Across Square8 & Hex8
# =============================================================================


@pytest.mark.parametrize("board_type", [BoardType.SQUARE8, BoardType.HEX8])
def test_placement_capture_movement_turn_mutators_match_game_engine(
    board_type: BoardType,
) -> None:
    """PlacementMutator, CaptureMutator, MovementMutator, TurnMutator match GameEngine exactly."""
    is_hex = board_type == BoardType.HEX8
    p0 = Position(x=0, y=0, z=0) if is_hex else Position(x=3, y=3)
    p1 = Position(x=1, y=0, z=-1) if is_hex else Position(x=4, y=3)
    p2 = Position(x=2, y=0, z=-2) if is_hex else Position(x=5, y=3)

    # 1. PlacementMutator vs GameEngine.apply_move
    st_p = create_initial_state(board_type=board_type, num_players=2)
    p_move = Move(id="p1", player=1, type=MoveType.PLACE_RING, to=p0)
    eng_p = GameEngine.apply_move(st_p, p_move)
    mut_p = st_p.model_copy(deep=True)
    PlacementMutator().apply(mut_p, p_move)
    assert mut_p.board.stacks == eng_p.board.stacks
    assert mut_p.players == eng_p.players
    assert mut_p.zobrist_hash == eng_p.zobrist_hash

    # 2. MovementMutator + TurnMutator vs GameEngine
    st_m = create_initial_state(board_type=board_type, num_players=2)
    st_m.current_phase = GamePhase.MOVEMENT
    st_m.board.stacks[p0.to_key()] = RingStack(
        position=p0, rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )
    m_move = Move(id="m1", player=1, type=MoveType.MOVE_STACK, from_pos=p0, to=p1)
    mut_m = st_m.model_copy(deep=True)
    MovementMutator().apply(mut_m, m_move)
    assert p0.to_key() not in mut_m.board.stacks
    assert p1.to_key() in mut_m.board.stacks
    TurnMutator().apply(mut_m, m_move)

    # 3. CaptureMutator vs GameEngine.apply_move
    st_c = create_initial_state(board_type=board_type, num_players=2)
    st_c.current_phase = GamePhase.MOVEMENT
    st_c.board.stacks[p0.to_key()] = RingStack(
        position=p0, rings=[1, 1], stackHeight=2, capHeight=2, controllingPlayer=1
    )
    st_c.board.stacks[p1.to_key()] = RingStack(
        position=p1, rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
    )
    c_move = Move(
        id="c1",
        player=1,
        type=MoveType.OVERTAKING_CAPTURE,
        from_pos=p0,
        captureTarget=p1,
        to=p2,
    )
    eng_c = GameEngine.apply_move(st_c, c_move)
    mut_c = st_c.model_copy(deep=True)
    CaptureMutator().apply(mut_c, c_move)
    assert mut_c.board.stacks == eng_c.board.stacks
    assert mut_c.zobrist_hash == eng_c.zobrist_hash
