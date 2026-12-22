"""RED->GREEN correctness, parity, and performance tests for rules-core modules.

Covers:
1. elimination.py: negative buried_ring_index wraparound & stack duplication bug
2. default_engine.py: SKIP_CAPTURE validation on COMPLETED games
3. default_engine.py: mutator-first RESIGN / TIMEOUT parity with GameEngine
4. fsm.py: TurnFSM.get_required_bookkeeping_move vs validate_move_for_phase
   contradiction for recovery-eligible players and must_move_from_stack_key
5. fsm.py: compute_fsm_orchestration stuck in TERRITORY_PROCESSING after
   ELIMINATE_RINGS_FROM_STACK payment
6. recovery.py: apply_recovery_slide Zobrist hash consistency across line,
   fallback, and stack_strike modes
7. recovery.py: hex 2D/3D z=None adjacency + alternate hex key lookup parity
8. phase_machine.py + fsm.py + recovery.py + default_engine.py: exact parity
   across all 4 canonical board types (square8, hex8, square19, hexagonal)
"""

from __future__ import annotations

from datetime import datetime

import pytest

from app.core.zobrist import ZobristHash
from app.game_engine import GameEngine
from app.models import (
    BoardType,
    GamePhase,
    GameStatus,
    MarkerInfo,
    Move,
    MoveType,
    Position,
    RingStack,
)
from app.rules.default_engine import DefaultRulesEngine
from app.rules.elimination import (
    EliminationContext,
    eliminate_from_stack,
)
from app.rules.fsm import (
    TurnFSM,
    compute_fsm_orchestration,
    validate_move_for_phase,
)
from app.rules.phase_machine import PhaseTransitionInput, advance_phases
from app.rules.recovery import (
    _is_adjacent,
    apply_recovery_slide,
    enumerate_expanded_recovery_targets,
    enumerate_recovery_slide_targets,
    has_any_recovery_move,
    validate_recovery_slide,
)
from app.training.initial_state import create_initial_state


def _now() -> datetime:
    return datetime(2026, 12, 21, 21, 0, 0)


# ---------------------------------------------------------------------------
# Bug 1: elimination.py negative buried_ring_index wraparound / duplication
# ---------------------------------------------------------------------------


def test_eliminate_from_stack_rejects_negative_buried_ring_index() -> None:
    """Negative buried_ring_index (e.g. -1) must be rejected, never wrap to top ring or duplicate."""
    # rings=[1, 2, 1]: index 0 is buried p1 ring, index -1 (2) is TOP ring.
    # Previously buried_ring_index=-1 passed `extract_index >= len(rings) - 1`,
    # indexed the top ring, and computed rings[:-1] + rings[0:] -> [1, 2, 1, 2, 1]!
    res = eliminate_from_stack(
        rings=[1, 2, 1],
        controlling_player=1,
        context=EliminationContext.RECOVERY,
        player=1,
        buried_ring_index=-1,
    )
    assert res.success is False
    assert res.rings_eliminated == 0
    assert res.updated_stack == [1, 2, 1]

    res_neg2 = eliminate_from_stack(
        rings=[1, 1, 2],
        controlling_player=2,
        context=EliminationContext.RECOVERY,
        player=1,
        buried_ring_index=-2,
    )
    assert res_neg2.success is False
    assert res_neg2.rings_eliminated == 0
    assert res_neg2.updated_stack == [1, 1, 2]


# ---------------------------------------------------------------------------
# Bug 2: default_engine.py SKIP_CAPTURE accepted on COMPLETED game
# ---------------------------------------------------------------------------


def test_default_engine_rejects_skip_capture_on_completed_game() -> None:
    """SKIP_CAPTURE must be rejected when game_status is not ACTIVE."""
    state = create_initial_state(BoardType.SQUARE8, 2)
    state.current_phase = GamePhase.CAPTURE
    state.current_player = 1
    state.game_status = GameStatus.COMPLETED

    move = Move(
        id="skip-cap-completed",
        type=MoveType.SKIP_CAPTURE,
        player=1,
        timestamp=_now(),
        thinkTime=0,
        moveNumber=1,
    )
    engine = DefaultRulesEngine()
    assert engine.validate_move(state, move) is False


# ---------------------------------------------------------------------------
# Bug 3: default_engine.py mutator-first RESIGN / TIMEOUT divergence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("move_type", [MoveType.RESIGN, MoveType.TIMEOUT])
def test_default_engine_mutator_first_handles_terminal_moves(
    monkeypatch: pytest.MonkeyPatch,
    move_type: MoveType,
) -> None:
    """Mutator-first apply_move must match GameEngine on RESIGN and TIMEOUT."""
    monkeypatch.setenv("RINGRIFT_SERVER_ENABLE_MUTATOR_FIRST", "1")
    engine = DefaultRulesEngine(mutator_first=True, skip_shadow_contracts=False)

    state = create_initial_state(BoardType.SQUARE8, 2)
    state.rules_options = {
        **(state.rules_options or {}),
        "departureProtocol": "r185-v1",
        "turnProtocol": "explicit-v2",
    }
    state.zobrist_hash = ZobristHash().compute_initial_hash(state)
    move = Move(
        id=f"term-{move_type.value}",
        type=move_type,
        player=1,
        timestamp=_now(),
        thinkTime=0,
        moveNumber=1,
    )
    next_state = engine.apply_move(state, move)
    assert next_state.game_status == GameStatus.COMPLETED
    assert next_state.current_phase == GamePhase.GAME_OVER
    assert next_state.winner == 2


def test_default_engine_mutator_first_place_ring_progress_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutator-first apply_move must read ProgressSnapshot attributes (not dict subscripts)."""
    monkeypatch.setenv("RINGRIFT_SERVER_ENABLE_MUTATOR_FIRST", "1")
    engine = DefaultRulesEngine(mutator_first=True, skip_shadow_contracts=False)

    state = create_initial_state(BoardType.SQUARE8, 2)
    move = Move(
        id="mf-place",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=3, y=3),
        placement_count=1,
        timestamp=_now(),
        thinkTime=0,
        moveNumber=1,
    )
    next_state = engine.apply_move(state, move)
    assert "3,3" in next_state.board.stacks


# ---------------------------------------------------------------------------
# Bug 4: fsm.py TurnFSM.get_required_bookkeeping_move contradictions
# ---------------------------------------------------------------------------


def test_turn_fsm_required_bookkeeping_agrees_with_validator_for_recovery() -> None:
    """For a recovery-eligible player in MOVEMENT, NO_MOVEMENT_ACTION must NOT be required."""
    state = create_initial_state(BoardType.SQUARE8, 2)
    state.current_phase = GamePhase.MOVEMENT
    state.current_player = 1
    state.players[0].rings_in_hand = 0
    # Player 1 has 0 controlled stacks, 0 rings in hand, 1 buried ring, 1 marker -> recovery eligible
    p_stack = Position(x=0, y=0)
    state.board.stacks[p_stack.to_key()] = RingStack(
        position=p_stack,
        rings=[1, 2],
        stackHeight=2,
        capHeight=1,
        controllingPlayer=2,
    )
    p_marker = Position(x=3, y=3)
    state.board.markers[p_marker.to_key()] = MarkerInfo(
        position=p_marker,
        player=1,
        type="regular",
    )

    fsm = TurnFSM(mode="active")
    req = fsm.get_required_bookkeeping_move(GamePhase.MOVEMENT, state)
    assert req is None


def test_turn_fsm_required_bookkeeping_respects_must_move_from_stack_key() -> None:
    """When must_move_from_stack_key is trapped, NO_MOVEMENT_ACTION must be required."""
    state = create_initial_state(BoardType.SQUARE8, 2)
    state.current_phase = GamePhase.MOVEMENT
    state.current_player = 1

    # Stack A at (0,0) is completely boxed in by collapsed spaces (cannot move/capture)
    p_trapped = Position(x=0, y=0)
    state.board.stacks[p_trapped.to_key()] = RingStack(
        position=p_trapped,
        rings=[1],
        stackHeight=1,
        capHeight=1,
        controllingPlayer=1,
    )
    for cx, cy in [(1, 0), (0, 1), (1, 1)]:
        state.board.collapsed_spaces[f"{cx},{cy}"] = 2

    # Stack B at (5,5) is free to move
    p_free = Position(x=5, y=5)
    state.board.stacks[p_free.to_key()] = RingStack(
        position=p_free,
        rings=[1],
        stackHeight=1,
        capHeight=1,
        controllingPlayer=1,
    )
    state.must_move_from_stack_key = p_trapped.to_key()

    fsm = TurnFSM(mode="active")
    req = fsm.get_required_bookkeeping_move(GamePhase.MOVEMENT, state)
    assert req == MoveType.NO_MOVEMENT_ACTION

    # And the validator must accept the required move!
    no_move = Move(
        id="no-move",
        type=MoveType.NO_MOVEMENT_ACTION,
        player=1,
        timestamp=_now(),
        thinkTime=0,
        moveNumber=1,
    )
    assert validate_move_for_phase(GamePhase.MOVEMENT, no_move, state).ok is True


# ---------------------------------------------------------------------------
# Bug 5: fsm.py compute_fsm_orchestration stuck on ELIMINATE_RINGS_FROM_STACK
# ---------------------------------------------------------------------------


def test_compute_fsm_orchestration_advances_after_territory_elimination() -> None:
    """ELIMINATE_RINGS_FROM_STACK in TERRITORY_PROCESSING must exit when no regions remain."""
    state = create_initial_state(BoardType.SQUARE8, 2)
    state.current_phase = GamePhase.TERRITORY_PROCESSING
    state.current_player = 1

    # Player 1 already made a move this turn and paid territory elimination at (6,6)
    state.move_history.append(
        Move(
            id="m1",
            type=MoveType.PLACE_RING,
            player=1,
            to=Position(x=6, y=6),
            timestamp=_now(),
            thinkTime=0,
            moveNumber=1,
        )
    )
    elim_move = Move(
        id="elim-1",
        type=MoveType.ELIMINATE_RINGS_FROM_STACK,
        player=1,
        to=Position(x=6, y=6),
        eliminationContext="territory",
        timestamp=_now(),
        thinkTime=0,
        moveNumber=2,
    )
    state.move_history.append(elim_move)

    # Compare compute_fsm_orchestration with canonical phase_machine.advance_phases
    pm_state = state.model_copy(deep=True)
    advance_phases(PhaseTransitionInput(game_state=pm_state, last_move=elim_move))

    fsm_res = compute_fsm_orchestration(state, elim_move)
    assert fsm_res.next_phase == pm_state.current_phase == GamePhase.RING_PLACEMENT
    assert fsm_res.next_player == pm_state.current_player == 2


# ---------------------------------------------------------------------------
# Bug 6: recovery.py apply_recovery_slide Zobrist hash consistency
# ---------------------------------------------------------------------------


def _make_recovery_state(mode: str, board_type: BoardType = BoardType.SQUARE8):
    state = create_initial_state(board_type, 2)
    state.current_phase = GamePhase.MOVEMENT
    state.current_player = 1
    state.players[0].rings_in_hand = 0

    if board_type == BoardType.SQUARE8:
        # Buried p1 ring under p2 at (7,7)
        p_buried = Position(x=7, y=7)
        state.board.stacks[p_buried.to_key()] = RingStack(
            position=p_buried,
            rings=[1, 2],
            stackHeight=2,
            capHeight=1,
            controllingPlayer=2,
        )
        if mode == "line":
            # Line of 4 on square8 2p: markers at (0,0), (1,0), (2,0) and (3,1) sliding to (3,0)
            for x in (0, 1, 2):
                p = Position(x=x, y=0)
                state.board.markers[p.to_key()] = MarkerInfo(position=p, player=1, type="regular")
            from_p = Position(x=3, y=1)
            to_p = Position(x=3, y=0)
            state.board.markers[from_p.to_key()] = MarkerInfo(position=from_p, player=1, type="regular")
        elif mode == "fallback":
            from_p = Position(x=2, y=2)
            to_p = Position(x=2, y=3)
            state.board.markers[from_p.to_key()] = MarkerInfo(position=from_p, player=1, type="regular")
        elif mode == "stack_strike":
            from_p = Position(x=2, y=2)
            to_p = Position(x=2, y=3)
            state.board.markers[from_p.to_key()] = MarkerInfo(position=from_p, player=1, type="regular")
            state.board.stacks[to_p.to_key()] = RingStack(
                position=to_p,
                rings=[2, 2],
                stackHeight=2,
                capHeight=2,
                controllingPlayer=2,
            )
        else:
            raise ValueError(mode)
    else:
        raise ValueError(board_type)

    state.zobrist_hash = ZobristHash().compute_initial_hash(state)
    move = Move(
        id=f"rec-{mode}",
        type=MoveType.RECOVERY_SLIDE,
        player=1,
        from_pos=from_p,
        to=to_p,
        recoveryMode=mode,
        recoveryOption=1 if mode == "line" else None,
        extractionStacks=(p_buried.to_key(),),
        timestamp=_now(),
        thinkTime=0,
        moveNumber=1,
    )
    return state, move


@pytest.mark.parametrize("mode", ["line", "fallback", "stack_strike"])
def test_apply_recovery_slide_maintains_exact_zobrist_hash(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """apply_recovery_slide must keep state.zobrist_hash identical to full recomputation."""
    monkeypatch.setenv("RINGRIFT_RECOVERY_STACK_STRIKE_V1", "1")
    state, move = _make_recovery_state(mode)
    outcome = apply_recovery_slide(state, move)
    assert outcome.success is True

    expected_hash = ZobristHash().compute_initial_hash(state)
    assert state.zobrist_hash == expected_hash


# ---------------------------------------------------------------------------
# Bug 7: recovery.py hex z=None adjacency & alternate hex key lookup parity
# ---------------------------------------------------------------------------


def test_recovery_hex_2d_3d_adjacency_and_alternate_keys() -> None:
    """Hex recovery helpers must handle z=None positions and 2D/3D dict key mismatches."""
    # _is_adjacent must treat Position(x=1, y=0) (z=None) as adjacent to Position(x=0, y=0, z=0)
    assert _is_adjacent(BoardType.HEX8, Position(x=0, y=0, z=0), Position(x=1, y=0)) is True
    assert _is_adjacent(BoardType.HEXAGONAL, Position(x=0, y=0), Position(x=1, y=0, z=-1)) is True

    # Marker stored under 2D key "0,0" while marker.position has z=0 ("0,0,0")
    state = create_initial_state(BoardType.HEX8, 2)
    state.current_phase = GamePhase.MOVEMENT
    state.current_player = 1
    state.players[0].rings_in_hand = 0

    p_buried = Position(x=-2, y=0, z=2)
    state.board.stacks[p_buried.to_key()] = RingStack(
        position=p_buried,
        rings=[1, 2],
        stackHeight=2,
        capHeight=1,
        controllingPlayer=2,
    )
    p_marker = Position(x=0, y=0, z=0)
    # Intentionally store under 2D key "0,0" (matching TS/legacy hex key format)
    state.board.markers["0,0"] = MarkerInfo(position=p_marker, player=1, type="regular")
    state.zobrist_hash = ZobristHash().compute_initial_hash(state)

    # Enumeration & has_any_recovery_move must not KeyError
    assert has_any_recovery_move(state, 1) is True
    targets = enumerate_expanded_recovery_targets(state, 1)
    assert len(targets) > 0
    _ = enumerate_recovery_slide_targets(state, 1)

    # Validation & application with 3D Move.from_pos must also succeed cleanly
    move = Move(
        id="hex-alt-key-rec",
        type=MoveType.RECOVERY_SLIDE,
        player=1,
        from_pos=Position(x=0, y=0, z=0),
        to=Position(x=1, y=0, z=-1),
        recoveryMode="fallback",
        extractionStacks=(p_buried.to_key(),),
        timestamp=_now(),
        thinkTime=0,
        moveNumber=1,
    )
    assert validate_recovery_slide(state, move).valid is True
    outcome = apply_recovery_slide(state, move)
    assert outcome.success is True
    assert "0,0" not in state.board.markers
    assert "1,0,-1" in state.board.markers
    assert state.zobrist_hash == ZobristHash().compute_initial_hash(state)


# ---------------------------------------------------------------------------
# Cross-board parity check (square8, hex8, square19, hexagonal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "board_type",
    [BoardType.SQUARE8, BoardType.HEX8, BoardType.SQUARE19, BoardType.HEXAGONAL],
)
def test_phase_machine_no_line_action_parity_all_boards(board_type: BoardType) -> None:
    """NO_LINE_ACTION advances to TERRITORY_PROCESSING when action occurred, or FE when ANM+stacks."""
    # Case 1: player made a board-changing move this turn -> TERRITORY_PROCESSING
    st_acted = create_initial_state(board_type, 2)
    is_hex = board_type in (BoardType.HEX8, BoardType.HEXAGONAL)
    p0 = Position(x=0, y=0, z=0) if is_hex else Position(x=0, y=0)
    st_acted.current_phase = GamePhase.LINE_PROCESSING
    st_acted.current_player = 1
    st_acted.move_history.append(
        Move(
            id="act",
            type=MoveType.PLACE_RING,
            player=1,
            to=p0,
            timestamp=_now(),
            thinkTime=0,
            moveNumber=1,
        )
    )
    no_line = Move(
        id="nl",
        type=MoveType.NO_LINE_ACTION,
        player=1,
        timestamp=_now(),
        thinkTime=0,
        moveNumber=2,
    )
    advance_phases(PhaseTransitionInput(game_state=st_acted, last_move=no_line))
    assert st_acted.current_phase == GamePhase.TERRITORY_PROCESSING

    # Case 2: player had NO board-changing move this turn and controls a stack -> FORCED_ELIMINATION
    st_anm = create_initial_state(board_type, 2)
    st_anm.current_phase = GamePhase.LINE_PROCESSING
    st_anm.current_player = 1
    st_anm.board.stacks[p0.to_key()] = RingStack(
        position=p0,
        rings=[1],
        stackHeight=1,
        capHeight=1,
        controllingPlayer=1,
    )
    advance_phases(PhaseTransitionInput(game_state=st_anm, last_move=no_line))
    assert st_anm.current_phase == GamePhase.FORCED_ELIMINATION
