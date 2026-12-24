"""CPU-vs-MPS aliasing parity and vectorized move-application regression tests.

Covers 4 live CPU-vs-MPS zero-copy aliasing bugs in `gpu_move_application.py`:
1. `apply_capture_moves_batch_vectorized`: double-decrement of `buried_at` on CPU
   when a target stack's cap is fully captured (`buried_at` becomes -1 and
   `cap_height` becomes 0 on a living stack, diverging from MPS).
2. `apply_recovery_moves_vectorized` (normal recovery): double-decrement of
   `buried_at` on CPU (`buried_at` becomes -1 vs 0 on MPS).
3. `apply_recovery_moves_vectorized` (stack-strike + buried extraction): stale
   pre-stack-strike numpy snapshot on MPS extracts a phantom buried ring from
   the already-exposed stack (`cap_height` 2->0, `ring_stack` cleared,
   `buried_at` -> -1).
4. `apply_capture_moves_vectorized`: stale `buried_at_np` on MPS fails to clear
   newly-added landing buried ring on cap-eliminating capture (`buried_at` 0 vs 1,
   `buried_rings` 1 vs 2).

Also verifies bit-exact CPU-vs-MPS parity for vectorized zero-sync optimizations
in `apply_movement_moves_batch_vectorized`, `apply_capture_moves_batch_vectorized`,
and `check_and_apply_forced_elimination_batch`.
"""

from __future__ import annotations

import pytest
import torch

from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_game_types import MoveType
from app.ai.gpu_move_application import (
    apply_capture_moves_batch_vectorized,
    apply_capture_moves_vectorized,
    apply_movement_moves_batch_vectorized,
    apply_recovery_moves_vectorized,
    check_and_apply_forced_elimination_batch,
)
from app.ai.gpu_move_generation import BatchMoves

HAS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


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


# =============================================================================
# Bug 1: apply_capture_moves_batch_vectorized CPU double-decrement
# =============================================================================


def test_capture_batch_vec_target_cap_transfer_no_cpu_double_decrement() -> None:
    """Capturing a target's cap with buried_at==1 must not double-decrement on CPU."""
    st_cpu = BatchGameState.create_batch(1, 8, 2, device=torch.device("cpu"))
    st_cpu.current_player[0] = 1
    st_cpu.stack_owner[0, 2, 2] = 1
    st_cpu.stack_height[0, 2, 2] = 2
    st_cpu.cap_height[0, 2, 2] = 2
    st_cpu.ring_stack[0, 2, 2, 0:2] = 1

    # Target at (2, 4): P2 cap=1 over two buried P1 rings (height=3)
    st_cpu.stack_owner[0, 2, 4] = 2
    st_cpu.stack_height[0, 2, 4] = 3
    st_cpu.cap_height[0, 2, 4] = 1
    st_cpu.ring_under_cap[0, 2, 4] = 1
    st_cpu.buried_at[0, 1, 2, 4] = 2
    st_cpu.buried_rings[0, 1] = 2
    st_cpu.ring_stack[0, 2, 4, 0] = 1
    st_cpu.ring_stack[0, 2, 4, 1] = 1
    st_cpu.ring_stack[0, 2, 4, 2] = 2

    st_mps = _clone_state_to_device(st_cpu, torch.device("mps")) if HAS_MPS else None

    mv_cpu = _make_single_move(torch.device("cpu"), MoveType.CAPTURE, 2, 2, 2, 5)
    apply_capture_moves_batch_vectorized(st_cpu, torch.tensor([0]), mv_cpu)

    # On CPU before fix: buried_at became -1 and cap_height became 0!
    # Both P1 rings are uncovered, so they form a cap of two (RR-CANON-R022).
    assert int(st_cpu.buried_at[0, 1, 2, 4].item()) == 0
    assert int(st_cpu.buried_rings[0, 1].item()) == 0
    assert int(st_cpu.cap_height[0, 2, 4].item()) == 2
    assert int(st_cpu.stack_owner[0, 2, 4].item()) == 1

    if st_mps is not None:
        mv_mps = _make_single_move(torch.device("mps"), MoveType.CAPTURE, 2, 2, 2, 5)
        apply_capture_moves_batch_vectorized(st_mps, torch.tensor([0], device="mps"), mv_mps)
        _assert_states_equal(st_cpu, st_mps)


# =============================================================================
# Bug 2a: apply_recovery_moves_vectorized CPU double-decrement
# =============================================================================


def test_recovery_vec_normal_extraction_no_cpu_double_decrement() -> None:
    """Normal recovery buried-ring extraction must decrement buried_at by 1 (not 2 on CPU)."""
    st_cpu = BatchGameState.create_batch(1, 8, 2, device=torch.device("cpu"))
    st_cpu.current_player[0] = 1
    st_cpu.marker_owner[0, 1, 1] = 1
    st_cpu.stack_owner[0, 4, 4] = 2
    st_cpu.stack_height[0, 4, 4] = 3
    st_cpu.cap_height[0, 4, 4] = 1
    st_cpu.ring_under_cap[0, 4, 4] = 1
    st_cpu.buried_at[0, 1, 4, 4] = 2
    st_cpu.buried_rings[0, 1] = 2
    st_cpu.ring_stack[0, 4, 4, 0] = 1
    st_cpu.ring_stack[0, 4, 4, 1] = 1
    st_cpu.ring_stack[0, 4, 4, 2] = 2

    st_mps = _clone_state_to_device(st_cpu, torch.device("mps")) if HAS_MPS else None

    mv_cpu = _make_single_move(torch.device("cpu"), MoveType.RECOVERY_SLIDE, 1, 1, 1, 2)
    apply_recovery_moves_vectorized(st_cpu, torch.tensor([0]), mv_cpu, torch.tensor([True]))

    # On CPU before fix the count dropped twice; one of the two rings is still there.
    assert int(st_cpu.buried_at[0, 1, 4, 4].item()) == 1
    assert int(st_cpu.buried_rings[0, 1].item()) == 1
    assert int(st_cpu.stack_height[0, 4, 4].item()) == 2

    if st_mps is not None:
        mv_mps = _make_single_move(torch.device("mps"), MoveType.RECOVERY_SLIDE, 1, 1, 1, 2)
        apply_recovery_moves_vectorized(
            st_mps,
            torch.tensor([0], device="mps"),
            mv_mps,
            torch.tensor([True], device="mps"),
        )
        _assert_states_equal(st_cpu, st_mps)


# =============================================================================
# Bug 2b: apply_recovery_moves_vectorized stack-strike stale MPS snapshot
# =============================================================================


@pytest.mark.skipif(not HAS_MPS, reason="MPS backend not available")
def test_recovery_vec_stack_strike_cpu_vs_mps_parity() -> None:
    """Stack-strike recovery exposing buried rings must match bit-identically on CPU and MPS."""
    st_cpu = BatchGameState.create_batch(1, 8, 2, device=torch.device("cpu"))
    st_cpu.current_player[0] = 1
    st_cpu.marker_owner[0, 4, 3] = 1
    st_cpu.stack_owner[0, 4, 4] = 2
    st_cpu.stack_height[0, 4, 4] = 3
    st_cpu.cap_height[0, 4, 4] = 1
    st_cpu.ring_under_cap[0, 4, 4] = 1
    st_cpu.buried_at[0, 1, 4, 4] = 1
    st_cpu.buried_rings[0, 1] = 2
    st_cpu.ring_stack[0, 4, 4, 0] = 1
    st_cpu.ring_stack[0, 4, 4, 1] = 1
    st_cpu.ring_stack[0, 4, 4, 2] = 2

    st_mps = _clone_state_to_device(st_cpu, torch.device("mps"))

    mv_cpu = _make_single_move(torch.device("cpu"), MoveType.RECOVERY_SLIDE, 4, 3, 4, 4)
    mv_mps = _make_single_move(torch.device("mps"), MoveType.RECOVERY_SLIDE, 4, 3, 4, 4)
    apply_recovery_moves_vectorized(st_cpu, torch.tensor([0]), mv_cpu, torch.tensor([True]))
    apply_recovery_moves_vectorized(
        st_mps,
        torch.tensor([0], device="mps"),
        mv_mps,
        torch.tensor([True], device="mps"),
    )

    _assert_states_equal(st_cpu, st_mps)
    assert int(st_cpu.buried_at[0, 1, 4, 4].item()) == 0
    # The strike uncovers both rings and one of them pays (RR-CANON-R112, R113)
    assert int(st_cpu.cap_height[0, 4, 4].item()) == 1


# =============================================================================
# Bug 3: apply_capture_moves_vectorized CPU-vs-MPS buried_at aliasing
# =============================================================================


@pytest.mark.skipif(not HAS_MPS, reason="MPS backend not available")
def test_capture_vec_cap_elim_buried_at_cpu_vs_mps_parity() -> None:
    """apply_capture_moves_vectorized must match CPU vs MPS when cap elim exposes buried rings."""
    st_cpu = BatchGameState.create_batch(1, 8, 2, device=torch.device("cpu"))
    st_cpu.current_player[0] = 1
    st_cpu.stack_owner[0, 2, 2] = 1
    st_cpu.stack_height[0, 2, 2] = 2
    st_cpu.cap_height[0, 2, 2] = 1
    st_cpu.ring_under_cap[0, 2, 2] = 2
    st_cpu.buried_rings[0, 2] = 1
    st_cpu.ring_stack[0, 2, 2, 0] = 2
    st_cpu.ring_stack[0, 2, 2, 1] = 1

    st_cpu.stack_owner[0, 2, 4] = 2
    st_cpu.stack_height[0, 2, 4] = 1
    st_cpu.cap_height[0, 2, 4] = 1
    st_cpu.ring_stack[0, 2, 4, 0] = 2
    st_cpu.marker_owner[0, 2, 5] = 2

    st_mps = _clone_state_to_device(st_cpu, torch.device("mps"))

    mv_cpu = _make_single_move(torch.device("cpu"), MoveType.CAPTURE, 2, 2, 2, 5)
    mv_mps = _make_single_move(torch.device("mps"), MoveType.CAPTURE, 2, 2, 2, 5)
    apply_capture_moves_vectorized(st_cpu, torch.tensor([0]), mv_cpu, torch.tensor([True]))
    apply_capture_moves_vectorized(
        st_mps,
        torch.tensor([0], device="mps"),
        mv_mps,
        torch.tensor([True], device="mps"),
    )

    _assert_states_equal(st_cpu, st_mps)
    assert int(st_cpu.buried_at[0, 2, 2, 5].item()) == 0


# =============================================================================
# Vectorized Movement / Capture / Forced-Elimination Parity (CPU vs MPS)
# =============================================================================


@pytest.mark.skipif(not HAS_MPS, reason="MPS backend not available")
def test_vectorized_movement_capture_and_forced_elim_cpu_vs_mps_parity() -> None:
    """Bit-exact CPU-vs-MPS parity for vectorized movement, capture, and forced elimination."""
    batch_size = 6
    st_cpu = BatchGameState.create_batch(batch_size, 8, 2, device=torch.device("cpu"))
    st_cpu.current_player[:] = 1
    for g in range(batch_size):
        # Mix of heights 1..3, own/opp path markers, landing markers, buried rings
        h = (g % 3) + 1
        st_cpu.stack_owner[g, 2, 1] = 1
        st_cpu.stack_height[g, 2, 1] = h
        st_cpu.cap_height[g, 2, 1] = 1
        if h > 1:
            st_cpu.ring_under_cap[g, 2, 1] = 2
            st_cpu.buried_rings[g, 2] = h - 1
            for i in range(h - 1):
                st_cpu.ring_stack[g, 2, 1, i] = 2
            st_cpu.ring_stack[g, 2, 1, h - 1] = 1
            if h > 2:
                st_cpu.buried_at[g, 2, 2, 1] = h - 2
        else:
            st_cpu.ring_stack[g, 2, 1, 0] = 1
        st_cpu.marker_owner[g, 2, 2] = 1  # own marker -> collapses to territory
        st_cpu.marker_owner[g, 2, 3] = 2  # opp marker -> flips
        if g % 2 == 0:
            st_cpu.marker_owner[g, 2, 4] = 2  # landing marker -> cap elim / transfer / stack elim

    st_mps = _clone_state_to_device(st_cpu, torch.device("mps"))
    for dev, st in [("cpu", st_cpu), ("mps", st_mps)]:
        mv = BatchMoves(
            game_idx=torch.arange(batch_size, dtype=torch.int32, device=dev),
            move_type=torch.full((batch_size,), MoveType.MOVEMENT, dtype=torch.int8, device=dev),
            from_y=torch.full((batch_size,), 2, dtype=torch.int8, device=dev),
            from_x=torch.full((batch_size,), 1, dtype=torch.int8, device=dev),
            to_y=torch.full((batch_size,), 2, dtype=torch.int8, device=dev),
            to_x=torch.full((batch_size,), 4, dtype=torch.int8, device=dev),
            moves_per_game=torch.ones(batch_size, dtype=torch.int32, device=dev),
            move_offsets=torch.arange(batch_size, dtype=torch.int32, device=dev),
            total_moves=batch_size,
            device=torch.device(dev),
        )
        apply_movement_moves_batch_vectorized(st, torch.zeros(batch_size, dtype=torch.int64, device=dev), mv)

    _assert_states_equal(st_cpu, st_mps)

    # Also test forced elimination on both triggered and non-triggered games
    st_cpu.turn_had_real_action[:] = torch.tensor([True, False, True, False, False, True])
    st_mps.turn_had_real_action[:] = st_cpu.turn_had_real_action.to("mps")
    res_cpu = check_and_apply_forced_elimination_batch(st_cpu, torch.ones(batch_size, dtype=torch.bool))
    res_mps = check_and_apply_forced_elimination_batch(
        st_mps, torch.ones(batch_size, dtype=torch.bool, device="mps")
    )
    assert torch.equal(res_cpu, res_mps.cpu())
    _assert_states_equal(st_cpu, st_mps)
