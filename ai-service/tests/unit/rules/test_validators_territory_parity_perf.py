"""RED->GREEN bug regression and parity tests for TerritoryGenerator & validators.

Covers 4 live correctness bugs discovered on origin/main:
1. LineValidator legacy line_index path strips `z` via `_position_to_marker_key`,
   rejecting ALL valid hex8/hexagonal lines whose markers use canonical 3D keys.
2. LineValidator `_validate_line_reward_choice` Option 1 accepts duplicate
   positions (e.g., [p0, p0, p0, p0]) as a full-line collapse.
3. LineValidator (default allow_legacy_index=True) unconditionally rejects
   canonical `NO_LINE_ACTION` moves during LINE_PROCESSING instead of delegating
   to `matches_line_decision`.
4. TerritoryValidator `payment_due` omits the `disconnected_regions` emptiness
   check that `TerritoryGenerator._check_pending_elimination` uses, deadlocking
   validation when a prior territory move has no `disconnected_regions`.

Also verifies exact parity and monkeypatch safety for TerritoryGenerator and
all 6 validators across square8, hex8, square19, and hexagonal boards.
"""

from __future__ import annotations

import pytest

from app.board_manager import BoardManager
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
from app.rules.generators.territory import TerritoryGenerator
from app.rules.validators.capture import CaptureValidator
from app.rules.validators.line import LineValidator
from app.rules.validators.movement import MovementValidator
from app.rules.validators.placement import PlacementValidator
from app.rules.validators.recovery import RecoveryValidator
from app.rules.validators.territory import TerritoryValidator
from app.training.initial_state import create_initial_state

# =============================================================================
# Bug 1: LineValidator legacy line_index rejects hex 3D marker keys
# =============================================================================


@pytest.mark.parametrize("board_type", [BoardType.HEX8, BoardType.HEXAGONAL])
def test_line_validator_legacy_index_supports_hex_3d_marker_keys(
    board_type: BoardType,
) -> None:
    """LineValidator with line_index must find canonical 3D hex marker keys."""
    st = create_initial_state(board_type=board_type, num_players=2)
    st.current_phase = GamePhase.LINE_PROCESSING
    positions = [
        Position(x=-1, y=0, z=1),
        Position(x=0, y=0, z=0),
        Position(x=1, y=0, z=-1),
        Position(x=2, y=0, z=-2),
    ]
    line = LineInfo(
        positions=positions,
        player=1,
        length=4,
        direction=Position(x=1, y=0, z=-1),
    )
    st.board.formed_lines.append(line)
    for pos in positions:
        st.board.markers[pos.to_key()] = MarkerInfo(player=1, position=pos, type="regular")

    move = Move(id="hex-line", player=1, type=MoveType.PROCESS_LINE, line_index=0)
    assert LineValidator().validate(st, move) is True


@pytest.mark.parametrize("board_type", [BoardType.SQUARE8, BoardType.HEX8])
@pytest.mark.parametrize(
    ("players", "length", "cells", "valid"),
    [
        (2, 3, [0, 1, 2], False),
        (2, 4, [0, 1, 2], False),
        (2, 4, [0, 1, 2, 2], False),
        (2, 4, [0, 1, 2, 3], True),
        (3, 3, [0, 1, 2], True),
        (4, 3, [0, 1, 2], True),
    ],
)
def test_legacy_line_index_requires_enough_distinct_markers(
    board_type: BoardType, players: int, length: int, cells: list[int], valid: bool
) -> None:
    state = create_initial_state(board_type=board_type, num_players=players)
    state.current_phase = GamePhase.LINE_PROCESSING
    positions = [Position(x=x, y=0, z=-x if board_type == BoardType.HEX8 else None) for x in cells]
    direction = Position(x=1, y=0, z=-1 if board_type == BoardType.HEX8 else None)
    state.board.formed_lines.append(
        LineInfo(positions=positions, player=1, length=length, direction=direction)
    )
    for pos in positions:
        state.board.markers[pos.to_key()] = MarkerInfo(player=1, position=pos, type="regular")
    for kind in (MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION, MoveType.CHOOSE_LINE_REWARD):
        move = Move(id="legacy-line", player=1, type=kind, line_index=0)
        assert LineValidator().validate(state, move) is valid


# =============================================================================
# Bug 2: LineValidator Option 1 accepts duplicate collapsed_markers positions
# =============================================================================


def test_line_validator_option1_rejects_duplicate_collapsed_positions() -> None:
    """Option 1 full-line collapse must reject duplicate positions like [p0, p0, p0, p0]."""
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    st.current_phase = GamePhase.LINE_PROCESSING
    positions = [Position(x=i, y=0) for i in range(4)]
    line = LineInfo(positions=positions, player=1, length=4, direction=Position(x=1, y=0))
    st.board.formed_lines.append(line)
    for pos in positions:
        st.board.markers[pos.to_key()] = MarkerInfo(player=1, position=pos, type="regular")

    dup_move = Move(
        id="dup-opt1",
        player=1,
        type=MoveType.CHOOSE_LINE_OPTION,
        line_index=0,
        collapsed_markers=(positions[0], positions[0], positions[0], positions[0]),
    )
    assert LineValidator().validate(st, dup_move) is False

    # Valid distinct full-line collapse still passes
    valid_move = Move(
        id="ok-opt1",
        player=1,
        type=MoveType.CHOOSE_LINE_OPTION,
        line_index=0,
        collapsed_markers=tuple(positions),
    )
    assert LineValidator().validate(st, valid_move) is True


# =============================================================================
# Bug 3: LineValidator(allow_legacy_index=True) rejects valid NO_LINE_ACTION
# =============================================================================


def test_line_validator_accepts_no_line_action_when_no_lines_exist() -> None:
    """Default LineValidator must accept NO_LINE_ACTION iff player has no legal line decisions."""
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    st.current_phase = GamePhase.LINE_PROCESSING
    no_line = Move(id="no-line", player=1, type=MoveType.NO_LINE_ACTION)

    # No lines on board -> NO_LINE_ACTION is valid
    assert LineValidator().validate(st, no_line) is True

    # Add a 4-marker line for player 1 -> NO_LINE_ACTION must be rejected
    for i in range(4):
        pos = Position(x=i, y=0)
        st.board.markers[pos.to_key()] = MarkerInfo(player=1, position=pos, type="regular")
    assert LineValidator().validate(st, no_line) is False


# =============================================================================
# Bug 4: TerritoryValidator deadlocks when prior territory move has empty regions
# =============================================================================


def test_territory_validator_empty_regions_last_move_not_deadlocked() -> None:
    """When last territory move has empty disconnected_regions, payment is NOT due."""
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    st.current_phase = GamePhase.TERRITORY_PROCESSING
    st.board.stacks["3,3"] = RingStack(
        position=Position(x=3, y=3), rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )
    st.move_history.append(
        Move(
            id="prev-empty-terr",
            player=1,
            type=MoveType.CHOOSE_TERRITORY_OPTION,
            to=Position(x=0, y=0),
            disconnected_regions=(),
        )
    )

    # TerritoryGenerator sees no pending elimination and no regions -> []
    assert TerritoryGenerator().generate(st, 1) == []

    # TerritoryValidator must agree: NO_TERRITORY_ACTION valid, ELIMINATE invalid
    tv = TerritoryValidator()
    assert tv.validate(st, Move(id="no-terr", player=1, type=MoveType.NO_TERRITORY_ACTION)) is True
    assert (
        tv.validate(
            st,
            Move(
                id="bad-elim",
                player=1,
                type=MoveType.ELIMINATE_RINGS_FROM_STACK,
                to=Position(x=3, y=3),
            ),
        )
        is False
    )


# =============================================================================
# Parity & Monkeypatch Safety for TerritoryGenerator & All Validators
# =============================================================================


def test_territory_generator_prefilter_and_monkeypatch_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TerritoryGenerator pre-filters empty/zero-stack boards cleanly and respects monkeypatches."""
    st = create_initial_state(board_type=BoardType.SQUARE19, num_players=2)
    st.current_phase = GamePhase.TERRITORY_PROCESSING
    st.board.stacks["9,9"] = RingStack(
        position=Position(x=9, y=9), rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )
    tg = TerritoryGenerator()
    # 0 collapsed spaces, 0 markers -> cannot have disconnected region
    assert tg.generate(st, 1) == []

    # Player 2 controls 0 stacks -> cannot pay territory self-elimination
    st.board.collapsed_spaces["0,1"] = 1
    st.board.collapsed_spaces["1,0"] = 1
    assert tg.generate(st, 2) == []

    # Player 1 controls stack at (9,9) outside isolated corner (0,0) -> eligible!
    p1_moves = tg.generate(st, 1)
    assert any(m.type == MoveType.CHOOSE_TERRITORY_OPTION for m in p1_moves)
    assert any(m.type == MoveType.SKIP_TERRITORY_PROCESSING for m in p1_moves)

    # Monkeypatching BoardManager.find_disconnected_regions bypasses pre-filter
    fake_region = Territory(
        spaces=[Position(x=0, y=0)], controlling_player=1, is_disconnected=True
    )
    st_empty = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    st_empty.board.stacks["4,4"] = RingStack(
        position=Position(x=4, y=4), rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )
    monkeypatch.setattr(
        BoardManager,
        "find_disconnected_regions",
        staticmethod(lambda _b, _p: [fake_region]),
    )
    mock_moves = tg.generate(st_empty, 1)
    assert len(mock_moves) == 2
    assert mock_moves[0].type == MoveType.CHOOSE_TERRITORY_OPTION
    assert mock_moves[1].type == MoveType.SKIP_TERRITORY_PROCESSING


def test_all_validators_smoke_parity_square_and_hex() -> None:
    """Placement, Movement, Capture, Territory, Recovery validators work cleanly on sq8 & hex8."""
    for bt in (BoardType.SQUARE8, BoardType.HEX8):
        is_hex = bt == BoardType.HEX8
        st = create_initial_state(board_type=bt, num_players=2)
        p_pos = Position(x=0, y=0, z=0) if is_hex else Position(x=3, y=3)
        assert PlacementValidator().validate(
            st, Move(id="p1", player=1, type=MoveType.PLACE_RING, to=p_pos)
        ) is True

        # Movement validator
        st.current_phase = GamePhase.MOVEMENT
        st.board.stacks[p_pos.to_key()] = RingStack(
            position=p_pos, rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
        )
        m_to = Position(x=1, y=0, z=-1) if is_hex else Position(x=4, y=3)
        assert MovementValidator().validate(
            st, Move(id="m1", player=1, type=MoveType.MOVE_STACK, from_pos=p_pos, to=m_to)
        ) is True

        # Capture validator
        t_pos = m_to
        l_pos = Position(x=2, y=0, z=-2) if is_hex else Position(x=5, y=3)
        st.board.stacks[t_pos.to_key()] = RingStack(
            position=t_pos, rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
        )
        assert CaptureValidator().validate(
            st,
            Move(
                id="c1",
                player=1,
                type=MoveType.OVERTAKING_CAPTURE,
                from_pos=p_pos,
                captureTarget=t_pos,
                to=l_pos,
            ),
        ) is True

        # Recovery validator rejects non-recovery move quickly
        assert RecoveryValidator().validate(
            st, Move(id="r0", player=1, type=MoveType.MOVE_STACK, from_pos=p_pos, to=m_to)
        ) is False
