"""CPU-vs-MPS aliasing, selection wraparound, line-mask, and batch-sync parity tests.

Covers:
1. CPU-vs-MPS zero-copy aliasing divergence in `apply_single_chain_capture`
   and `apply_single_initial_capture` (`buried_at_np` read after tensor mutation).
2. Negative-index wraparound bug in `select_moves_vectorized`,
   `select_moves_heuristic`, and `select_moves_heuristic_with_policy` when
   leading batch games have zero moves (`game_starts[g] == 0`).
3. Truncated `in_line_mask` bug in `detect_lines_vectorized` when
   `board_size < 2 * required_length - 1`.
4. Exact parity for batched CPU-transfer optimizations in `gpu_selection`,
   `gpu_line_detection`, `gpu_batch_state`, and `gpu_parallel_games`.
"""

from __future__ import annotations

import pytest
import torch

from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_game_types import GamePhase, MoveType
from app.ai.gpu_line_detection import (
    apply_line_elimination_batch,
    detect_lines_vectorized,
    detect_lines_with_metadata,
    process_lines_batch,
)
from app.ai.gpu_move_generation import (
    BatchMoves,
    apply_single_chain_capture,
    apply_single_initial_capture,
    generate_placement_moves_batch,
)
from app.ai.gpu_parallel_games import ParallelGameRunner
from app.ai.gpu_selection import (
    select_moves_heuristic,
    select_moves_heuristic_with_policy,
    select_moves_vectorized,
)

HAS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if HAS_MPS:
        devs.append(torch.device("mps"))
    return devs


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


def _make_buried_cap_elim_capture_state(device: torch.device) -> BatchGameState:
    """Create a 2-player capture where attacker's cap is eliminated on a landing marker.

    Attacker (P1) at (2, 2): rings=[2, 1], height=2, cap_height=1, ring_under_cap=2.
    Target   (P2) at (2, 4): rings=[2], height=1, cap_height=1.
    Landing       at (2, 5): marker belonging to P2 (landing_ring_cost=1).
    """
    st = BatchGameState.create_batch(batch_size=1, board_size=8, num_players=2, device=device)
    st.current_player[0] = 1
    st.stack_owner[0, 2, 2] = 1
    st.stack_height[0, 2, 2] = 2
    st.cap_height[0, 2, 2] = 1
    st.ring_under_cap[0, 2, 2] = 2
    st.ring_stack[0, 2, 2, 0] = 2
    st.ring_stack[0, 2, 2, 1] = 1
    st.buried_rings[0, 2] = 1

    st.stack_owner[0, 2, 4] = 2
    st.stack_height[0, 2, 4] = 1
    st.cap_height[0, 2, 4] = 1
    st.ring_stack[0, 2, 4, 0] = 2

    st.marker_owner[0, 2, 5] = 2
    return st


# =============================================================================
# 1. CPU-vs-MPS Aliasing Parity in Single Capture Functions
# =============================================================================


@pytest.mark.skipif(not HAS_MPS, reason="MPS backend not available")
@pytest.mark.parametrize(
    "capture_fn",
    [apply_single_chain_capture, apply_single_initial_capture],
    ids=["chain_capture", "initial_capture"],
)
def test_single_capture_cpu_vs_mps_buried_at_aliasing_parity(capture_fn) -> None:
    """CPU and MPS must produce bit-identical buried_at/buried_rings on cap-elim capture."""
    s_cpu = _make_buried_cap_elim_capture_state(torch.device("cpu"))
    s_mps = _make_buried_cap_elim_capture_state(torch.device("mps"))

    out_cpu = capture_fn(s_cpu, 0, 2, 2, 2, 5)
    out_mps = capture_fn(s_mps, 0, 2, 2, 2, 5)

    assert out_cpu == out_mps == (2, 5)
    _assert_states_equal(s_cpu, s_mps)
    # After P1's cap is eliminated on the landing marker, P2 owns the landing stack
    # [2, 2], so P2 has NO buried ring at (2, 5).
    assert int(s_cpu.buried_at[0, 2, 2, 5].item()) == 0
    assert int(s_mps.buried_at[0, 2, 2, 5].item()) == 0


# =============================================================================
# 2. Selection Negative-Index Wraparound When Leading Games Have 0 Moves
# =============================================================================


@pytest.mark.parametrize("device", _devices(), ids=lambda d: d.type)
def test_select_moves_leading_empty_games_not_dropped(device: torch.device) -> None:
    """Games with valid moves must never return -1 when earlier games have 0 moves."""
    # Batch of 4 games: games 0 and 1 have 0 moves, game 2 has 3 moves, game 3 has 2 moves.
    moves = BatchMoves(
        game_idx=torch.tensor([2, 2, 2, 3, 3], dtype=torch.int32, device=device),
        move_type=torch.tensor([0, 0, 0, 0, 0], dtype=torch.int8, device=device),
        from_y=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int8, device=device),
        from_x=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int8, device=device),
        to_y=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int8, device=device),
        to_x=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int8, device=device),
        moves_per_game=torch.tensor([0, 0, 3, 2], dtype=torch.int32, device=device),
        move_offsets=torch.tensor([0, 0, 0, 3], dtype=torch.int32, device=device),
        total_moves=5,
        device=device,
    )
    active = torch.tensor([True, True, True, True], dtype=torch.bool, device=device)
    state = BatchGameState.create_batch(batch_size=4, board_size=8, num_players=2, device=device)
    state.current_player[:] = 1

    sel_vec = select_moves_vectorized(moves, active, board_size=8, temperature=1.0)
    sel_heur = select_moves_heuristic(moves, state, active, weights_list=None, temperature=1.0)
    sel_pol, pol_data = select_moves_heuristic_with_policy(
        moves, state, active, weights_list=None, temperature=1.0
    )

    for name, sel in [("vectorized", sel_vec), ("heuristic", sel_heur), ("heuristic_with_policy", sel_pol)]:
        vals = sel.cpu().tolist()
        assert vals[0] == -1, f"{name}: game 0 has 0 moves, got {vals}"
        assert vals[1] == -1, f"{name}: game 1 has 0 moves, got {vals}"
        assert 0 <= vals[2] < 3, f"{name}: game 2 has 3 moves, got {vals}"
        assert 0 <= vals[3] < 2, f"{name}: game 3 has 2 moves, got {vals}"

    # Verify PolicyData.extract_for_game matches for both empty and populated games
    assert pol_data.extract_for_game(0) == {"candidates": [], "selected_idx": -1}
    g2_pol = pol_data.extract_for_game(2)
    assert len(g2_pol["candidates"]) == 3
    assert 0 <= g2_pol["selected_idx"] < 3
    assert abs(sum(c["probability"] for c in g2_pol["candidates"]) - 1.0) < 1e-5

    # Verify PolicyData.extract_batch matches extract_for_game across active/inactive/empty games
    partial_active = torch.tensor([True, False, True, True], dtype=torch.bool, device=device)
    batch_pol = pol_data.extract_batch(partial_active)
    assert batch_pol[0] == pol_data.extract_for_game(0)
    assert batch_pol[1] is None
    assert batch_pol[2] == pol_data.extract_for_game(2)
    assert batch_pol[3] == pol_data.extract_for_game(3)


@pytest.mark.parametrize("device", _devices(), ids=lambda d: d.type)
def test_select_moves_single_nonzero_game_at_end_of_batch(device: torch.device) -> None:
    """A single active game at the end of a batch (all prior games empty) selects validly."""
    moves = BatchMoves(
        game_idx=torch.tensor([3, 3], dtype=torch.int32, device=device),
        move_type=torch.tensor([0, 0], dtype=torch.int8, device=device),
        from_y=torch.tensor([2, 3], dtype=torch.int8, device=device),
        from_x=torch.tensor([2, 3], dtype=torch.int8, device=device),
        to_y=torch.tensor([2, 3], dtype=torch.int8, device=device),
        to_x=torch.tensor([2, 3], dtype=torch.int8, device=device),
        moves_per_game=torch.tensor([0, 0, 0, 2], dtype=torch.int32, device=device),
        move_offsets=torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=device),
        total_moves=2,
        device=device,
    )
    active = torch.tensor([False, False, False, True], dtype=torch.bool, device=device)
    state = BatchGameState.create_batch(batch_size=4, board_size=8, num_players=2, device=device)
    state.current_player[:] = 1

    for sel in [
        select_moves_vectorized(moves, active, board_size=8, temperature=1.0),
        select_moves_heuristic(moves, state, active, temperature=1.0),
        select_moves_heuristic_with_policy(moves, state, active, temperature=1.0)[0],
    ]:
        vals = sel.cpu().tolist()
        assert vals[:3] == [-1, -1, -1]
        assert vals[3] in (0, 1)


# =============================================================================
# 3. Line Detection Mask Completeness on Narrow Boards
# =============================================================================


@pytest.mark.parametrize("device", _devices(), ids=lambda d: d.type)
def test_detect_lines_vectorized_marks_full_line_when_board_narrow(device: torch.device) -> None:
    """Horizontal and vertical lines of length 4 on a 5x5 board must mark all 4 cells."""
    # board_size=5, num_players=2 -> required_length=4, complete_windows.shape[2] == 2 < 4.
    state = BatchGameState.create_batch(batch_size=2, board_size=5, num_players=2, device=device)
    # Game 0: horizontal 4-in-a-row at row 1, cols 0..3
    state.marker_owner[0, 1, 0:4] = 1
    # Game 1: vertical 4-in-a-row at col 2, rows 0..3
    state.marker_owner[1, 0:4, 2] = 1

    mask, counts = detect_lines_vectorized(state, player=1)
    assert int(counts[0].item()) == 4
    assert bool(mask[0, 1, 0:4].all().item())
    assert int(counts[1].item()) == 4
    assert bool(mask[1, 0:4, 2].all().item())


# =============================================================================
# 4. Parity Tests for Batched Transfer & Feature Optimizations
# =============================================================================


@pytest.mark.parametrize("device", _devices(), ids=lambda d: d.type)
def test_select_moves_heuristic_feature_scores_exact(device: torch.device) -> None:
    """select_moves_heuristic_with_policy scores match reference formula (incl. zero noise)."""
    state = BatchGameState.create_batch(batch_size=4, board_size=8, num_players=2, device=device)
    state.current_player[:] = torch.tensor([1, 2, 1, 0], dtype=torch.int8, device=device)
    state.rings_in_hand[:, 1] = 10
    state.rings_in_hand[:, 2] = 10
    state.stack_owner[0, 3, 3] = 1
    state.stack_height[0, 3, 3] = 2
    state.stack_owner[1, 4, 4] = 2
    state.stack_height[1, 4, 4] = 1
    state.stack_owner[2, 0, 1] = 1
    state.stack_height[2, 0, 1] = 1

    moves = generate_placement_moves_batch(state)
    active = torch.tensor([True, True, True, True], dtype=torch.bool, device=device)
    weights = [
        {"center": 3.0, "capture_value": 5.0, "adjacency": 2.0, "line_potential": 1.5, "noise": 0.0}
        for _ in range(4)
    ]

    sel, pol = select_moves_heuristic_with_policy(
        moves, state, active, weights_list=weights, temperature=1.0
    )

    # Compare against reference formula on CPU
    st_cpu = _clone_state_to_device(state, torch.device("cpu"))
    game_idx = moves.game_idx.cpu().long()
    to_y = moves.to_y.cpu().long()
    to_x = moves.to_x.cpu().long()
    cur_p = st_cpu.current_player[game_idx]
    center = 4
    center_score = (8.0 - ((to_y.float() - center).abs() + (to_x.float() - center).abs())) * 3.0
    so_pad = torch.nn.functional.pad(st_cpu.stack_owner.float(), (1, 1, 1, 1), value=0)
    adj = (
        (so_pad[game_idx, to_y, to_x + 1] == cur_p.float()).float()
        + (so_pad[game_idx, to_y + 2, to_x + 1] == cur_p.float()).float()
        + (so_pad[game_idx, to_y + 1, to_x] == cur_p.float()).float()
        + (so_pad[game_idx, to_y + 1, to_x + 2] == cur_p.float()).float()
    )
    own = st_cpu.stack_owner[game_idx] == cur_p.view(-1, 1, 1)
    own_pad = torch.nn.functional.pad(own.float(), (1, 1, 1, 1), value=0)
    m_idx = torch.arange(moves.total_moves)
    line = (
        own_pad[m_idx, to_y + 1, to_x]
        + own_pad[m_idx, to_y + 1, to_x + 2]
        + own_pad[m_idx, to_y, to_x + 1]
        + own_pad[m_idx, to_y + 2, to_x + 1]
    )
    expected_scores = center_score + adj * 2.0 + line * 1.5
    assert torch.allclose(pol.scores.cpu(), expected_scores, atol=1e-6)
    assert all(int(sel[g].item()) >= 0 for g in range(3))


@pytest.mark.parametrize("device", _devices(), ids=lambda d: d.type)
def test_extract_move_history_and_to_game_state_parity(device: torch.device) -> None:
    """Optimized extract_move_history and to_game_state match CPU/batch reference exactly."""
    state_cpu = BatchGameState.create_batch(batch_size=2, board_size=9, num_players=2, device=torch.device("cpu"))
    state_cpu.current_player[0] = 2
    state_cpu.current_phase[0] = GamePhase.MOVEMENT
    state_cpu.rings_in_hand[0, 1] = 14
    state_cpu.rings_in_hand[0, 2] = 15
    state_cpu.eliminated_rings[0, 1] = 2
    state_cpu.rings_caused_eliminated[0, 1] = 1
    state_cpu.rings_caused_eliminated[0, 2] = 1
    state_cpu.stack_owner[0, 4, 4] = 1
    state_cpu.stack_height[0, 4, 4] = 2
    state_cpu.cap_height[0, 4, 4] = 1
    state_cpu.ring_stack[0, 4, 4, 0] = 2
    state_cpu.ring_stack[0, 4, 4, 1] = 1
    state_cpu.marker_owner[0, 4, 5] = 2
    state_cpu.is_collapsed[0, 3, 4] = True
    state_cpu.territory_owner[0, 3, 4] = 1

    # Populate 5 moves in history
    for i in range(5):
        state_cpu.move_history[0, i, 0] = MoveType.PLACEMENT if i % 2 == 0 else MoveType.MOVEMENT
        state_cpu.move_history[0, i, 1] = (i % 2) + 1
        state_cpu.move_history[0, i, 2] = i
        state_cpu.move_history[0, i, 3] = i + 1
        state_cpu.move_history[0, i, 4] = i + 1
        state_cpu.move_history[0, i, 5] = i + 2
        state_cpu.move_history[0, i, 6] = GamePhase.RING_PLACEMENT if i % 2 == 0 else GamePhase.MOVEMENT

    state_dev = _clone_state_to_device(state_cpu, device)

    hist_single = state_dev.extract_move_history(0)
    hist_batch = state_cpu.extract_move_history_batch_dicts()[0]
    assert len(hist_single) == 5
    for m_s, m_b in zip(hist_single, hist_batch, strict=True):
        for key in ("move_type", "player", "from_pos", "to_pos", "phase"):
            assert m_s[key] == m_b[key]

    gs_cpu = state_cpu.to_game_state(0).model_dump(exclude={"created_at", "last_move_at"})
    gs_dev = state_dev.to_game_state(0).model_dump(exclude={"created_at", "last_move_at"})
    assert gs_dev == gs_cpu


@pytest.mark.skipif(not HAS_MPS, reason="MPS backend not available")
def test_line_processing_and_runner_single_helpers_cpu_vs_mps_parity() -> None:
    """Line detection/processing and runner single-move helpers match CPU vs MPS exactly."""
    st_cpu = BatchGameState.create_batch(batch_size=4, board_size=8, num_players=2, device=torch.device("cpu"))
    st_cpu.current_player[:] = 1
    # Games 0 and 2 have lines; games 1 and 3 do not
    st_cpu.marker_owner[0, 2, 1:5] = 1
    st_cpu.marker_owner[2, 1:6, 3] = 1  # Overlength line (len=5)
    st_cpu.stack_owner[0, 5, 5] = 1
    st_cpu.stack_height[0, 5, 5] = 2
    st_cpu.cap_height[0, 5, 5] = 1
    st_cpu.ring_under_cap[0, 5, 5] = 2
    st_cpu.ring_stack[0, 5, 5, 0] = 2
    st_cpu.ring_stack[0, 5, 5, 1] = 1
    st_cpu.stack_owner[2, 6, 6] = 1
    st_cpu.stack_height[2, 6, 6] = 1
    st_cpu.cap_height[2, 6, 6] = 1
    st_cpu.ring_stack[2, 6, 6, 0] = 1

    st_mps = _clone_state_to_device(st_cpu, torch.device("mps"))

    meta_cpu = detect_lines_with_metadata(st_cpu, 1)
    meta_mps = detect_lines_with_metadata(st_mps, 1)
    assert meta_cpu == meta_mps

    lp_cpu = process_lines_batch(st_cpu, option2_probability=0.0)
    lp_mps = process_lines_batch(st_mps, option2_probability=0.0)
    assert lp_cpu == lp_mps
    _assert_states_equal(st_cpu, st_mps)

    el_cpu = apply_line_elimination_batch(st_cpu)
    el_mps = apply_line_elimination_batch(st_mps)
    assert el_cpu == el_mps
    _assert_states_equal(st_cpu, st_mps)

    # Also test ParallelGameRunner._apply_single_movement / _apply_single_capture / _apply_single_recovery
    r_cpu = ParallelGameRunner(batch_size=2, board_size=8, num_players=2, device=torch.device("cpu"))
    r_mps = ParallelGameRunner(batch_size=2, board_size=8, num_players=2, device=torch.device("mps"))
    r_cpu.state.current_player[:] = 1
    r_cpu.state.stack_owner[0, 1, 1] = 1
    r_cpu.state.stack_height[0, 1, 1] = 2
    r_cpu.state.marker_owner[0, 1, 2] = 2
    r_cpu.state.marker_owner[0, 1, 3] = 2
    r_cpu.state.stack_owner[1, 3, 3] = 1
    r_cpu.state.stack_height[1, 3, 3] = 2
    r_cpu.state.stack_owner[1, 3, 5] = 2
    r_cpu.state.stack_height[1, 3, 5] = 1
    r_cpu.state.marker_owner[1, 3, 4] = 2
    r_mps.state = _clone_state_to_device(r_cpu.state, torch.device("mps"))

    mv_cpu = BatchMoves(
        game_idx=torch.tensor([0, 1], dtype=torch.int32),
        move_type=torch.tensor([MoveType.MOVEMENT, MoveType.CAPTURE], dtype=torch.int8),
        from_y=torch.tensor([1, 3], dtype=torch.int8),
        from_x=torch.tensor([1, 3], dtype=torch.int8),
        to_y=torch.tensor([1, 3], dtype=torch.int8),
        to_x=torch.tensor([3, 5], dtype=torch.int8),
        moves_per_game=torch.tensor([1, 1], dtype=torch.int32),
        move_offsets=torch.tensor([0, 1], dtype=torch.int32),
        total_moves=2,
        device=torch.device("cpu"),
    )
    mv_mps = BatchMoves(
        game_idx=mv_cpu.game_idx.to("mps"),
        move_type=mv_cpu.move_type.to("mps"),
        from_y=mv_cpu.from_y.to("mps"),
        from_x=mv_cpu.from_x.to("mps"),
        to_y=mv_cpu.to_y.to("mps"),
        to_x=mv_cpu.to_x.to("mps"),
        moves_per_game=mv_cpu.moves_per_game.to("mps"),
        move_offsets=mv_cpu.move_offsets.to("mps"),
        total_moves=2,
        device=torch.device("mps"),
    )
    r_cpu._apply_single_movement(0, 0, mv_cpu)
    r_mps._apply_single_movement(0, 0, mv_mps)
    r_cpu._apply_single_capture(1, 1, mv_cpu)
    r_mps._apply_single_capture(1, 1, mv_mps)
    _assert_states_equal(r_cpu.state, r_mps.state)
