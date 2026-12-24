"""Regression tests for GPU move generation and move application parity bugs.

Covers 11 live rules-parity and state-corruption defects across
``app/ai/gpu_move_generation.py`` and ``app/ai/gpu_move_application.py``:
1. ``_check_can_capture_after_placement`` hardcoding ``my_cap = 1`` on own stacks.
2. ``_validate_paths_vectorized`` ignoring ``state.is_collapsed`` on intermediate cells.
3. ``compute_cap_from_ring_stack`` raising ``IndexError`` when ``height > MAX_RING_STACK_DEPTH``.
4. ``apply_single_chain_capture`` 3p/4p cap-elim ownership transfer & ``buried_at`` corruption.
5. ``apply_single_initial_capture`` 3p/4p cap-elim & multi-color target cap height.
6. ``apply_single_initial_capture`` / ``apply_single_chain_capture`` skipping ``ring_stack``
   when ``new_height == MAX_RING_STACK_DEPTH`` (16).
7. ``apply_capture_moves_batch_vectorized`` never updating ``state.ring_stack``.
8. ``apply_capture_moves_batch_vectorized`` never collapsing own markers along path (R102/R092).
9. ``apply_capture_moves_batch_vectorized`` 3p/4p target transfer, 3p/4p attacker cap-elim,
   and self-capture falsely incrementing ``buried_rings``.
10. ``apply_capture_moves_vectorized`` 3p/4p cap-elim, ``buried_at`` origin copy corruption,
    and missing ``ring_stack`` updates.
11. ``apply_movement_moves_vectorized`` missing ownership transfer on cap-eliminating landing,
    missing ``ring_stack`` transfer, and ``buried_at`` leak on elimination.
12. ``check_and_apply_forced_elimination_batch`` leaving dead cap/stale owner/``ring_stack``
    when forced elimination exposes buried rings.
13. ``apply_recovery_moves_vectorized`` stack-strike ignoring ``ring_stack``/``ring_under_cap``
    and raising ``IndexError`` on stacks taller than ``MAX_RING_STACK_DEPTH``.
"""

from __future__ import annotations

import torch

from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_game_types import MAX_RING_STACK_DEPTH, GamePhase, MoveType
from app.ai.gpu_move_application import (
    apply_capture_moves_batch,
    apply_capture_moves_batch_vectorized,
    apply_capture_moves_vectorized,
    apply_movement_moves_batch,
    apply_movement_moves_vectorized,
    apply_recovery_moves_vectorized,
    check_and_apply_forced_elimination_batch,
)
from app.ai.gpu_move_generation import (
    BatchMoves,
    _validate_paths_vectorized,
    apply_single_chain_capture,
    apply_single_initial_capture,
    compute_cap_from_ring_stack,
    generate_placement_moves_batch,
)

HAS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def _make_single_move(
    device: torch.device,
    move_type: int,
    fy: int,
    fx: int,
    ty: int,
    tx: int,
) -> BatchMoves:
    return BatchMoves(
        game_idx=torch.tensor([0], dtype=torch.int32, device=device),
        move_type=torch.tensor([move_type], dtype=torch.int8, device=device),
        from_y=torch.tensor([fy], dtype=torch.int8, device=device),
        from_x=torch.tensor([fx], dtype=torch.int8, device=device),
        to_y=torch.tensor([ty], dtype=torch.int8, device=device),
        to_x=torch.tensor([tx], dtype=torch.int8, device=device),
        moves_per_game=torch.tensor([1], dtype=torch.int32, device=device),
        move_offsets=torch.tensor([0], dtype=torch.int32, device=device),
        total_moves=1,
        device=device,
    )


def _clone_state_to_device(state: BatchGameState, device: torch.device) -> BatchGameState:
    cloned = BatchGameState.create_batch(
        batch_size=state.batch_size,
        board_size=state.board_size,
        num_players=state.num_players,
        device=device,
        max_history_moves=state.max_history_moves,
    )
    for k, v in vars(state).items():
        if isinstance(v, torch.Tensor):
            setattr(cloned, k, v.to(device).clone())
    return cloned


def _assert_states_equal(s1: BatchGameState, s2: BatchGameState) -> None:
    diffs = []
    for k, v in vars(s1).items():
        if isinstance(v, torch.Tensor):
            t1 = v.cpu()
            t2 = getattr(s2, k).cpu()
            if not torch.equal(t1, t2):
                diffs.append(f"{k}: cpu={t1[t1 != t2].tolist()} vs other={t2[t1 != t2].tolist()}")
    assert not diffs, "BatchGameState divergence:\n" + "\n".join(diffs)


# =============================================================================
# gpu_move_generation.py regression tests
# =============================================================================


def test_placement_no_dead_check_uses_increased_cap_on_own_stack() -> None:
    """Placing 1 ring onto an own cap-1 stack raises cap to 2, enabling cap-2 capture."""
    state = BatchGameState.create_batch(1, 8, 2, device=torch.device("cpu"))
    state.current_phase[0] = GamePhase.RING_PLACEMENT
    state.current_player[0] = 1

    # Collapse the entire board except (3,3) own stack, (3,4) enemy cap-2 stack, and (3,5) landing.
    state.is_collapsed[0, :, :] = True
    state.is_collapsed[0, 3, 3] = False
    state.is_collapsed[0, 3, 4] = False
    state.is_collapsed[0, 3, 5] = False

    # Own stack at (3,3): height=1, cap=1. Placing 1 ring -> height=2, cap=2.
    state.stack_owner[0, 3, 3] = 1
    state.stack_height[0, 3, 3] = 1
    state.cap_height[0, 3, 3] = 1
    state.ring_stack[0, 3, 3, 0] = 1

    # Enemy stack at (3,4): height=2, cap=2. Capturable iff attacker cap >= 2.
    state.stack_owner[0, 3, 4] = 2
    state.stack_height[0, 3, 4] = 2
    state.cap_height[0, 3, 4] = 2
    state.ring_stack[0, 3, 4, 0:2] = 2

    moves = generate_placement_moves_batch(state)
    coords = set(zip(moves.from_y.tolist(), moves.from_x.tolist(), strict=True))
    assert (3, 3) in coords


def test_validate_paths_vectorized_blocks_collapsed_intermediate_cells() -> None:
    """_validate_paths_vectorized must reject paths crossing collapsed cells."""
    device = torch.device("cpu")
    state = BatchGameState.create_batch(1, 8, 2, device=device)
    state.is_collapsed[0, 2, 2] = True  # Collapsed cell on ray (2,1) -> (2,4)

    valid = _validate_paths_vectorized(
        state=state,
        game_indices=torch.tensor([0], dtype=torch.long, device=device),
        from_positions=torch.tensor([[2, 1]], dtype=torch.long, device=device),
        to_positions=torch.tensor([[2, 4]], dtype=torch.long, device=device),
        players=torch.tensor([1], dtype=torch.long, device=device),
    )
    assert not bool(valid[0].item())


def test_compute_cap_from_ring_stack_clamps_height_above_max_depth() -> None:
    """compute_cap_from_ring_stack must not raise IndexError when height > MAX_RING_STACK_DEPTH."""
    state = BatchGameState.create_batch(1, 8, 2, device=torch.device("cpu"))
    state.stack_owner[0, 2, 2] = 1
    state.stack_height[0, 2, 2] = MAX_RING_STACK_DEPTH + 2
    state.ring_stack[0, 2, 2, :] = 1

    cap = compute_cap_from_ring_stack(state, 0, 2, 2)
    assert cap == MAX_RING_STACK_DEPTH


def test_apply_single_chain_capture_3p_cap_elim_transfers_to_buried_and_clears_buried() -> None:
    """3p chain capture cap-elim with buried P2 capturing P3 must expose P2 and clear buried_at."""
    state = BatchGameState.create_batch(1, 8, 3, device=torch.device("cpu"))
    state.current_player[0] = 1

    # Attacker P1 at (2,1): ring_stack bottom->top [2, 1]
    state.stack_owner[0, 2, 1] = 1
    state.stack_height[0, 2, 1] = 2
    state.cap_height[0, 2, 1] = 1
    state.ring_under_cap[0, 2, 1] = 2
    state.buried_at[0, 2, 2, 1] = 1
    state.buried_rings[0, 2] = 1
    state.ring_stack[0, 2, 1, 0] = 2
    state.ring_stack[0, 2, 1, 1] = 1

    # Target P3 at (2,2): [3]
    state.stack_owner[0, 2, 2] = 3
    state.stack_height[0, 2, 2] = 1
    state.cap_height[0, 2, 2] = 1
    state.ring_stack[0, 2, 2, 0] = 3

    # Landing marker at (2,3) eliminates P1's cap of 1 -> remaining stack [3, 2]
    state.marker_owner[0, 2, 3] = 3

    apply_single_chain_capture(state, 0, 2, 1, 2, 3)

    assert int(state.stack_owner[0, 2, 3].item()) == 2
    assert int(state.stack_height[0, 2, 3].item()) == 2
    assert int(state.cap_height[0, 2, 3].item()) == 1
    assert int(state.ring_under_cap[0, 2, 3].item()) == 3
    assert int(state.buried_at[0, 2, 2, 3].item()) == 0
    assert int(state.buried_rings[0, 2].item()) == 0
    assert state.ring_stack[0, 2, 3, :2].tolist() == [3, 2]


def test_apply_single_initial_capture_3p_cap_elim_and_multicolor_target() -> None:
    """3p initial capture must expose ring_under_cap on cap-elim and preserve multicolor target cap."""
    # Case A: Attacker P1 [2, 1] captures P3 [3] landing on marker -> [3, 2] owned by P2
    st_a = BatchGameState.create_batch(1, 8, 3, device=torch.device("cpu"))
    st_a.current_player[0] = 1
    st_a.stack_owner[0, 2, 1] = 1
    st_a.stack_height[0, 2, 1] = 2
    st_a.cap_height[0, 2, 1] = 1
    st_a.ring_under_cap[0, 2, 1] = 2
    st_a.buried_at[0, 2, 2, 1] = 1
    st_a.buried_rings[0, 2] = 1
    st_a.ring_stack[0, 2, 1, 0] = 2
    st_a.ring_stack[0, 2, 1, 1] = 1
    st_a.stack_owner[0, 2, 2] = 3
    st_a.stack_height[0, 2, 2] = 1
    st_a.cap_height[0, 2, 2] = 1
    st_a.ring_stack[0, 2, 2, 0] = 3
    st_a.marker_owner[0, 2, 3] = 3

    apply_single_initial_capture(st_a, 0, 2, 1, 2, 3)
    assert int(st_a.stack_owner[0, 2, 3].item()) == 2
    assert int(st_a.cap_height[0, 2, 3].item()) == 1
    assert int(st_a.ring_under_cap[0, 2, 3].item()) == 3
    assert int(st_a.buried_at[0, 2, 2, 3].item()) == 0
    assert int(st_a.buried_rings[0, 2].item()) == 0
    assert st_a.ring_stack[0, 2, 3, :2].tolist() == [3, 2]

    # Case B: P3 captures top P1 ring off multicolor target [3, 2, 1] -> remaining [3, 2] has cap=1
    st_b = BatchGameState.create_batch(1, 8, 3, device=torch.device("cpu"))
    st_b.current_player[0] = 3
    st_b.stack_owner[0, 4, 1] = 3
    st_b.stack_height[0, 4, 1] = 2
    st_b.cap_height[0, 4, 1] = 2
    st_b.ring_stack[0, 4, 1, :2] = 3

    st_b.stack_owner[0, 4, 2] = 1
    st_b.stack_height[0, 4, 2] = 3
    st_b.cap_height[0, 4, 2] = 1
    st_b.ring_under_cap[0, 4, 2] = 2
    st_b.buried_at[0, 2, 4, 2] = 1
    st_b.buried_at[0, 3, 4, 2] = 1
    st_b.buried_rings[0, 2] = 1
    st_b.buried_rings[0, 3] = 1
    st_b.ring_stack[0, 4, 2, 0] = 3
    st_b.ring_stack[0, 4, 2, 1] = 2
    st_b.ring_stack[0, 4, 2, 2] = 1

    apply_single_initial_capture(st_b, 0, 4, 1, 4, 3)
    assert int(st_b.stack_owner[0, 4, 2].item()) == 2
    assert int(st_b.stack_height[0, 4, 2].item()) == 2
    assert int(st_b.cap_height[0, 4, 2].item()) == 1
    assert int(st_b.ring_under_cap[0, 4, 2].item()) == 3
    assert st_b.ring_stack[0, 4, 2, :3].tolist() == [3, 2, 0]


def test_apply_single_captures_populate_ring_stack_at_exact_max_depth() -> None:
    """Captures producing height == MAX_RING_STACK_DEPTH (16) must populate ring_stack."""
    for fn in (apply_single_initial_capture, apply_single_chain_capture):
        state = BatchGameState.create_batch(1, 8, 2, device=torch.device("cpu"))
        state.current_player[0] = 1
        state.stack_owner[0, 2, 1] = 1
        state.stack_height[0, 2, 1] = MAX_RING_STACK_DEPTH - 1
        state.cap_height[0, 2, 1] = MAX_RING_STACK_DEPTH - 1
        state.ring_stack[0, 2, 1, : MAX_RING_STACK_DEPTH - 1] = 1

        state.stack_owner[0, 2, 2] = 2
        state.stack_height[0, 2, 2] = 1
        state.cap_height[0, 2, 2] = 1
        state.ring_stack[0, 2, 2, 0] = 2

        fn(state, 0, 2, 1, 2, 3)

        assert int(state.stack_height[0, 2, 3].item()) == MAX_RING_STACK_DEPTH
        assert int(state.ring_stack[0, 2, 3, 0].item()) == 2
        assert state.ring_stack[0, 2, 3, 1:MAX_RING_STACK_DEPTH].tolist() == [1] * (
            MAX_RING_STACK_DEPTH - 1
        )


# =============================================================================
# gpu_move_application.py regression tests
# =============================================================================


def test_apply_capture_moves_batch_updates_ring_stack_and_survives_subsequent_move() -> None:
    """apply_capture_moves_batch must update ring_stack at origin, target, and landing."""
    device = torch.device("cpu")
    state = BatchGameState.create_batch(1, 8, 2, device=device)
    state.current_player[0] = 1

    # Attacker P1 [1] at (2,1), target P2 [2, 2] at (2,2), landing (2,3)
    state.stack_owner[0, 2, 1] = 1
    state.stack_height[0, 2, 1] = 1
    state.cap_height[0, 2, 1] = 1
    state.ring_stack[0, 2, 1, 0] = 1

    state.stack_owner[0, 2, 2] = 2
    state.stack_height[0, 2, 2] = 2
    state.cap_height[0, 2, 2] = 2
    state.ring_stack[0, 2, 2, 0:2] = 2

    cap_mv = _make_single_move(device, MoveType.CAPTURE, 2, 1, 2, 3)
    apply_capture_moves_batch(state, torch.tensor([0], dtype=torch.int64, device=device), cap_mv)

    assert state.ring_stack[0, 2, 1, :2].tolist() == [0, 0]
    assert state.ring_stack[0, 2, 2, :2].tolist() == [2, 0]
    assert state.ring_stack[0, 2, 3, :2].tolist() == [2, 1]

    # Subsequent movement onto a marker eliminates P1's cap -> P2 must inherit cap_height=1 (not 0!)
    state.marker_owner[0, 2, 5] = 2
    mov_mv = _make_single_move(device, MoveType.MOVEMENT, 2, 3, 2, 5)
    apply_movement_moves_batch(state, torch.tensor([0], dtype=torch.int64, device=device), mov_mv)

    assert int(state.stack_owner[0, 2, 5].item()) == 2
    assert int(state.stack_height[0, 2, 5].item()) == 1
    assert int(state.cap_height[0, 2, 5].item()) == 1
    assert state.ring_stack[0, 2, 5, :2].tolist() == [2, 0]


def test_apply_capture_moves_batch_collapses_own_markers_along_path() -> None:
    """RR-CANON-R102/R092: own markers passed during capture collapse to territory."""
    device = torch.device("cpu")
    state = BatchGameState.create_batch(1, 8, 2, device=device)
    state.current_player[0] = 1

    state.stack_owner[0, 2, 1] = 1
    state.stack_height[0, 2, 1] = 2
    state.cap_height[0, 2, 1] = 2
    state.ring_stack[0, 2, 1, :2] = 1

    state.marker_owner[0, 2, 2] = 1  # Own marker before target
    state.stack_owner[0, 2, 3] = 2
    state.stack_height[0, 2, 3] = 1
    state.cap_height[0, 2, 3] = 1
    state.ring_stack[0, 2, 3, 0] = 2
    state.marker_owner[0, 2, 4] = 1  # Own marker after target

    cap_mv = _make_single_move(device, MoveType.CAPTURE, 2, 1, 2, 5)
    apply_capture_moves_batch(state, torch.tensor([0], dtype=torch.int64, device=device), cap_mv)

    for col in (2, 4):
        assert int(state.marker_owner[0, 2, col].item()) == 0
        assert bool(state.is_collapsed[0, 2, col].item()) is True
        assert int(state.territory_owner[0, 2, col].item()) == 1
    assert int(state.territory_count[0, 1].item()) == 2


def test_apply_capture_moves_batch_3p_ownership_and_self_capture_buried_rings() -> None:
    """Batch capture must preserve 3p ownership transfers and not bury rings on self-capture."""
    device = torch.device("cpu")

    # 1. 3p target transfer: P1 captures P2 over P3 -> target becomes P3 (not P1)
    st1 = BatchGameState.create_batch(1, 8, 3, device=device)
    st1.current_player[0] = 1
    st1.stack_owner[0, 2, 1] = 1
    st1.stack_height[0, 2, 1] = 2
    st1.cap_height[0, 2, 1] = 2
    st1.ring_stack[0, 2, 1, :2] = 1

    st1.stack_owner[0, 2, 2] = 2
    st1.stack_height[0, 2, 2] = 2
    st1.cap_height[0, 2, 2] = 1
    st1.ring_under_cap[0, 2, 2] = 3
    st1.buried_at[0, 3, 2, 2] = 1
    st1.buried_rings[0, 3] = 1
    st1.ring_stack[0, 2, 2, 0] = 3
    st1.ring_stack[0, 2, 2, 1] = 2

    mv1 = _make_single_move(device, MoveType.CAPTURE, 2, 1, 2, 3)
    apply_capture_moves_batch_vectorized(st1, torch.tensor([0], dtype=torch.int64), mv1)
    assert int(st1.stack_owner[0, 2, 2].item()) == 3
    assert int(st1.cap_height[0, 2, 2].item()) == 1
    assert int(st1.buried_at[0, 3, 2, 2].item()) == 0
    assert int(st1.buried_rings[0, 3].item()) == 0

    # 2. 3p attacker cap-elim with buried P2 capturing P3 -> landing owned by P2 (not P3)
    st2 = BatchGameState.create_batch(1, 8, 3, device=device)
    st2.current_player[0] = 1
    st2.stack_owner[0, 2, 1] = 1
    st2.stack_height[0, 2, 1] = 2
    st2.cap_height[0, 2, 1] = 1
    st2.ring_under_cap[0, 2, 1] = 2
    st2.buried_at[0, 2, 2, 1] = 1
    st2.buried_rings[0, 2] = 1
    st2.ring_stack[0, 2, 1, 0] = 2
    st2.ring_stack[0, 2, 1, 1] = 1

    st2.stack_owner[0, 2, 2] = 3
    st2.stack_height[0, 2, 2] = 1
    st2.cap_height[0, 2, 2] = 1
    st2.ring_stack[0, 2, 2, 0] = 3
    st2.marker_owner[0, 2, 3] = 3

    mv2 = _make_single_move(device, MoveType.CAPTURE, 2, 1, 2, 3)
    apply_capture_moves_batch_vectorized(st2, torch.tensor([0], dtype=torch.int64), mv2)
    assert int(st2.stack_owner[0, 2, 3].item()) == 2
    assert int(st2.cap_height[0, 2, 3].item()) == 1
    assert int(st2.buried_at[0, 2, 2, 3].item()) == 0
    assert int(st2.buried_rings[0, 2].item()) == 0

    # 3. Self-capture: P1 captures own P1 stack -> buried_rings[1] stays 0
    st3 = BatchGameState.create_batch(1, 8, 2, device=device)
    st3.current_player[0] = 1
    st3.stack_owner[0, 2, 1] = 1
    st3.stack_height[0, 2, 1] = 2
    st3.cap_height[0, 2, 1] = 2
    st3.ring_stack[0, 2, 1, :2] = 1

    st3.stack_owner[0, 2, 2] = 1
    st3.stack_height[0, 2, 2] = 1
    st3.cap_height[0, 2, 2] = 1
    st3.ring_stack[0, 2, 2, 0] = 1

    mv3 = _make_single_move(device, MoveType.CAPTURE, 2, 1, 2, 3)
    apply_capture_moves_batch_vectorized(st3, torch.tensor([0], dtype=torch.int64), mv3)
    assert int(st3.buried_rings[0, 1].item()) == 0
    assert int(st3.buried_at[0, 1, 2, 3].item()) == 0
    assert int(st3.cap_height[0, 2, 3].item()) == 3


def test_apply_capture_moves_vectorized_3p_cap_elim_buried_and_ring_stack() -> None:
    """apply_capture_moves_vectorized must handle 3p cap-elim, buried_at, and ring_stack."""
    device = torch.device("cpu")
    st_cpu = BatchGameState.create_batch(1, 8, 3, device=device)
    st_cpu.current_player[0] = 1

    st_cpu.stack_owner[0, 2, 1] = 1
    st_cpu.stack_height[0, 2, 1] = 2
    st_cpu.cap_height[0, 2, 1] = 1
    st_cpu.ring_under_cap[0, 2, 1] = 2
    st_cpu.buried_at[0, 2, 2, 1] = 1
    st_cpu.buried_rings[0, 2] = 1
    st_cpu.ring_stack[0, 2, 1, 0] = 2
    st_cpu.ring_stack[0, 2, 1, 1] = 1

    st_cpu.stack_owner[0, 2, 2] = 3
    st_cpu.stack_height[0, 2, 2] = 1
    st_cpu.cap_height[0, 2, 2] = 1
    st_cpu.ring_stack[0, 2, 2, 0] = 3
    st_cpu.marker_owner[0, 2, 3] = 3

    st_mps = _clone_state_to_device(st_cpu, torch.device("mps")) if HAS_MPS else None

    mv_cpu = _make_single_move(device, MoveType.CAPTURE, 2, 1, 2, 3)
    apply_capture_moves_vectorized(st_cpu, torch.tensor([0]), mv_cpu, torch.tensor([True]))

    assert int(st_cpu.stack_owner[0, 2, 3].item()) == 2
    assert int(st_cpu.cap_height[0, 2, 3].item()) == 1
    assert int(st_cpu.ring_under_cap[0, 2, 3].item()) == 3
    assert int(st_cpu.buried_at[0, 2, 2, 3].item()) == 0
    assert int(st_cpu.buried_rings[0, 2].item()) == 0
    assert st_cpu.ring_stack[0, 2, 3, :2].tolist() == [3, 2]
    assert st_cpu.ring_stack[0, 2, 1, :2].tolist() == [0, 0]
    assert st_cpu.ring_stack[0, 2, 2, :2].tolist() == [0, 0]

    if st_mps is not None:
        mv_mps = _make_single_move(torch.device("mps"), MoveType.CAPTURE, 2, 1, 2, 3)
        apply_capture_moves_vectorized(
            st_mps,
            torch.tensor([0], device="mps"),
            mv_mps,
            torch.tensor([True], device="mps"),
        )
        _assert_states_equal(st_cpu, st_mps)


def test_apply_movement_moves_vectorized_transfers_owner_and_ring_stack() -> None:
    """apply_movement_moves_vectorized must transfer ownership on cap-elim and update ring_stack."""
    device = torch.device("cpu")
    state = BatchGameState.create_batch(1, 8, 2, device=device)
    state.current_player[0] = 1

    # P1 stack [2, 1] at (2,1) moves onto marker at (2,3) -> P1 cap eliminated -> P2 owns [2]
    state.stack_owner[0, 2, 1] = 1
    state.stack_height[0, 2, 1] = 2
    state.cap_height[0, 2, 1] = 1
    state.ring_under_cap[0, 2, 1] = 2
    state.buried_at[0, 2, 2, 1] = 1
    state.buried_rings[0, 2] = 1
    state.ring_stack[0, 2, 1, 0] = 2
    state.ring_stack[0, 2, 1, 1] = 1
    state.marker_owner[0, 2, 3] = 2

    mv = _make_single_move(device, MoveType.MOVEMENT, 2, 1, 2, 3)
    apply_movement_moves_vectorized(state, torch.tensor([0]), mv, torch.tensor([True]))

    assert int(state.stack_owner[0, 2, 3].item()) == 2
    assert int(state.stack_height[0, 2, 3].item()) == 1
    assert int(state.cap_height[0, 2, 3].item()) == 1
    assert int(state.ring_under_cap[0, 2, 3].item()) == 0
    assert int(state.buried_at[0, 2, 2, 3].item()) == 0
    assert int(state.buried_rings[0, 2].item()) == 0
    assert state.ring_stack[0, 2, 3, :2].tolist() == [2, 0]
    assert state.ring_stack[0, 2, 1, :2].tolist() == [0, 0]


def test_forced_elimination_transfers_ownership_and_updates_ring_stack() -> None:
    """Forced elimination exposing buried rings must transfer owner, cap, ring_stack, and buried_at."""
    device = torch.device("cpu")
    st_cpu = BatchGameState.create_batch(1, 8, 3, device=device)
    st_cpu.current_player[0] = 1
    st_cpu.turn_had_real_action[0] = False

    # Stack [3, 2, 1] owned by P1 (cap=1, height=3)
    st_cpu.stack_owner[0, 3, 3] = 1
    st_cpu.stack_height[0, 3, 3] = 3
    st_cpu.cap_height[0, 3, 3] = 1
    st_cpu.ring_under_cap[0, 3, 3] = 2
    st_cpu.buried_at[0, 2, 3, 3] = 1
    st_cpu.buried_at[0, 3, 3, 3] = 1
    st_cpu.buried_rings[0, 2] = 1
    st_cpu.buried_rings[0, 3] = 1
    st_cpu.ring_stack[0, 3, 3, 0] = 3
    st_cpu.ring_stack[0, 3, 3, 1] = 2
    st_cpu.ring_stack[0, 3, 3, 2] = 1

    st_mps = _clone_state_to_device(st_cpu, torch.device("mps")) if HAS_MPS else None

    res_cpu = check_and_apply_forced_elimination_batch(st_cpu, torch.tensor([True]))
    assert bool(res_cpu[0].item()) is True
    assert int(st_cpu.stack_owner[0, 3, 3].item()) == 2
    assert int(st_cpu.stack_height[0, 3, 3].item()) == 2
    assert int(st_cpu.cap_height[0, 3, 3].item()) == 1
    assert int(st_cpu.ring_under_cap[0, 3, 3].item()) == 3
    assert int(st_cpu.buried_at[0, 2, 3, 3].item()) == 0
    assert int(st_cpu.buried_rings[0, 2].item()) == 0
    assert st_cpu.ring_stack[0, 3, 3, :3].tolist() == [3, 2, 0]

    if st_mps is not None:
        res_mps = check_and_apply_forced_elimination_batch(
            st_mps, torch.tensor([True], device="mps")
        )
        assert torch.equal(res_cpu, res_mps.cpu())
        _assert_states_equal(st_cpu, st_mps)


def test_recovery_stack_strike_uses_ring_stack_and_ring_under_cap_and_handles_tall_stack() -> None:
    """Stack-strike must expose actual top buried ring (even when buried_at==0 or 3p) and clamp depth."""
    device = torch.device("cpu")

    # Case A: 3p stack [1, 3, 2] (P2 on top, P3 under cap, P1 at bottom)
    st_a = BatchGameState.create_batch(1, 8, 3, device=device)
    st_a.current_player[0] = 1
    st_a.marker_owner[0, 4, 3] = 1
    st_a.stack_owner[0, 4, 4] = 2
    st_a.stack_height[0, 4, 4] = 3
    st_a.cap_height[0, 4, 4] = 1
    st_a.ring_under_cap[0, 4, 4] = 3
    st_a.buried_at[0, 1, 4, 4] = 1
    st_a.buried_at[0, 3, 4, 4] = 1
    st_a.buried_rings[0, 1] = 1
    st_a.buried_rings[0, 3] = 1
    st_a.ring_stack[0, 4, 4, 0] = 1
    st_a.ring_stack[0, 4, 4, 1] = 3
    st_a.ring_stack[0, 4, 4, 2] = 2

    mv_a = _make_single_move(device, MoveType.RECOVERY_SLIDE, 4, 3, 4, 4)
    apply_recovery_moves_vectorized(st_a, torch.tensor([0]), mv_a, torch.tensor([True]))
    # P2 popped -> P3 becomes owner (not P1!). Then P1's buried ring at bottom is extracted for cost -> [3]
    assert int(st_a.stack_owner[0, 4, 4].item()) == 3
    assert int(st_a.cap_height[0, 4, 4].item()) == 1

    # Case B: buried_at == 0 (single ring tracked only in ring_under_cap and ring_stack)
    st_b = BatchGameState.create_batch(1, 8, 2, device=device)
    st_b.current_player[0] = 1
    st_b.marker_owner[0, 4, 3] = 1
    st_b.stack_owner[0, 4, 4] = 2
    st_b.stack_height[0, 4, 4] = 2
    st_b.cap_height[0, 4, 4] = 1
    st_b.ring_under_cap[0, 4, 4] = 1
    st_b.ring_stack[0, 4, 4, 0] = 1
    st_b.ring_stack[0, 4, 4, 1] = 2

    mv_b = _make_single_move(device, MoveType.RECOVERY_SLIDE, 4, 3, 4, 4)
    apply_recovery_moves_vectorized(st_b, torch.tensor([0]), mv_b, torch.tensor([True]))
    # P2 popped -> P1's only ring is on top, and it pays for the recovery (RR-CANON-R112, R113)
    assert int(st_b.stack_owner[0, 4, 4].item()) == 0
    assert int(st_b.stack_height[0, 4, 4].item()) == 0
    assert int(st_b.rings_caused_eliminated[0, 1].item()) == 2

    # Case C: tall stack (height > MAX_RING_STACK_DEPTH) must not crash with IndexError
    st_c = BatchGameState.create_batch(1, 8, 2, device=device)
    st_c.current_player[0] = 1
    st_c.marker_owner[0, 4, 3] = 1
    st_c.stack_owner[0, 4, 4] = 2
    st_c.stack_height[0, 4, 4] = MAX_RING_STACK_DEPTH + 1
    st_c.cap_height[0, 4, 4] = 2
    st_c.ring_stack[0, 4, 4, :] = 2

    mv_c = _make_single_move(device, MoveType.RECOVERY_SLIDE, 4, 3, 4, 4)
    apply_recovery_moves_vectorized(st_c, torch.tensor([0]), mv_c, torch.tensor([True]))
    assert int(st_c.stack_height[0, 4, 4].item()) == MAX_RING_STACK_DEPTH
