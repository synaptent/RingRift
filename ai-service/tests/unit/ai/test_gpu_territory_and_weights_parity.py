"""Regression tests for gpu_territory and heuristic_weights parity bugs.

Covers 10 live correctness, GPU-vs-CPU parity, and global-state safety bugs across:
- ``app/ai/gpu_territory.py``
- ``app/ai/heuristic_weights.py``
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from app.ai import heuristic_weights as hw
from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_game_types import MAX_RING_STACK_DEPTH
from app.ai.gpu_territory import (
    _is_color_disconnected,
    compute_territory_batch,
)
from app.models import BoardType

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


# =============================================================================
# gpu_territory.py regression tests
# =============================================================================


def test_interior_stack_collapse_clears_cap_ring_stack_buried_and_credits_per_ring_owner() -> None:
    """Collapsing an interior mixed stack must clear all stack metadata and credit each ring owner."""
    state = BatchGameState.create_batch(1, 8, 3, device=torch.device("cpu"))
    state.current_player[0] = 1

    # Enclose corner (0,0) with P2 markers at (0,1) and (1,0)
    state.marker_owner[0, 0, 1] = 2
    state.marker_owner[0, 1, 0] = 2

    # Mixed stack inside region at (0,0): bottom P3, top P2 -> [3, 2]
    state.stack_owner[0, 0, 0] = 2
    state.stack_height[0, 0, 0] = 2
    state.cap_height[0, 0, 0] = 1
    state.ring_under_cap[0, 0, 0] = 3
    state.buried_at[0, 3, 0, 0] = 1
    state.buried_rings[0, 3] = 1
    state.ring_stack[0, 0, 0, 0] = 3
    state.ring_stack[0, 0, 0, 1] = 2

    # Active stacks outside region: P1 (eligible cap) + P3
    state.stack_owner[0, 6, 6] = 1
    state.stack_height[0, 6, 6] = 2
    state.cap_height[0, 6, 6] = 2
    state.ring_stack[0, 6, 6, :2] = 1

    state.stack_owner[0, 5, 5] = 3
    state.stack_height[0, 5, 5] = 1
    state.cap_height[0, 5, 5] = 1
    state.ring_stack[0, 5, 5, 0] = 3

    compute_territory_batch(state, current_player_only=True)

    assert bool(state.is_collapsed[0, 0, 0].item()) is True
    assert int(state.cap_height[0, 0, 0].item()) == 0
    assert int(state.ring_under_cap[0, 0, 0].item()) == 0
    assert state.ring_stack[0, 0, 0, :2].tolist() == [0, 0]
    assert int(state.buried_at[0, 3, 0, 0].item()) == 0
    assert int(state.buried_rings[0, 3].item()) == 0
    # Per-ring owner attribution: P2 lost 1 ring, P3 lost 1 ring (NOT P2 losing 2!)
    assert int(state.eliminated_rings[0, 2].item()) == 1
    assert int(state.eliminated_rings[0, 3].item()) == 1


def test_territory_self_elimination_clears_new_owner_buried_and_handles_3p_order() -> None:
    """Self-elim exposing buried rings must clear new_owner's buried_at (not player's) and respect 3p order."""
    st_cpu = BatchGameState.create_batch(2, 8, 3, device=torch.device("cpu"))
    for g in range(2):
        st_cpu.current_player[g] = 1
        # Corner region (0,0) enclosed by P2 markers
        st_cpu.marker_owner[g, 0, 1] = 2
        st_cpu.marker_owner[g, 1, 0] = 2

        # P1's eligible outside stack at (6,6): bottom-to-top [1, 3, 2, 1]
        # P1 has cap=1 on top, P2 directly under cap, P3 below P2, P1 buried at bottom!
        st_cpu.stack_owner[g, 6, 6] = 1
        st_cpu.stack_height[g, 6, 6] = 4
        st_cpu.cap_height[g, 6, 6] = 1
        st_cpu.ring_under_cap[g, 6, 6] = 2
        st_cpu.buried_at[g, 1, 6, 6] = 1
        st_cpu.buried_at[g, 2, 6, 6] = 1
        st_cpu.buried_at[g, 3, 6, 6] = 1
        st_cpu.buried_rings[g, 1] = 1
        st_cpu.buried_rings[g, 2] = 1
        st_cpu.buried_rings[g, 3] = 1
        st_cpu.ring_stack[g, 6, 6, 0] = 1
        st_cpu.ring_stack[g, 6, 6, 1] = 3
        st_cpu.ring_stack[g, 6, 6, 2] = 2
        st_cpu.ring_stack[g, 6, 6, 3] = 1

    st_mps = _clone_state_to_device(st_cpu, torch.device("mps")) if HAS_MPS else None

    compute_territory_batch(st_cpu, current_player_only=True)

    # Top P1 eliminated -> remaining [1, 3, 2]: owner=2, cap=1, ring_under_cap=3
    assert int(st_cpu.stack_owner[0, 6, 6].item()) == 2
    assert int(st_cpu.stack_height[0, 6, 6].item()) == 3
    assert int(st_cpu.cap_height[0, 6, 6].item()) == 1
    assert int(st_cpu.ring_under_cap[0, 6, 6].item()) == 3
    # P2's buried ring was exposed -> buried_at[2] and buried_rings[2] cleared!
    assert int(st_cpu.buried_at[0, 2, 6, 6].item()) == 0
    assert int(st_cpu.buried_rings[0, 2].item()) == 0
    # P1's bottom ring is STILL buried -> buried_at[1] and buried_rings[1] remain 1!
    assert int(st_cpu.buried_at[0, 1, 6, 6].item()) == 1
    assert int(st_cpu.buried_rings[0, 1].item()) == 1

    if st_mps is not None:
        compute_territory_batch(st_mps, current_player_only=True)
        _assert_states_equal(st_cpu, st_mps)


def test_territory_victory_on_hex8_skips_self_elimination_at_canonical_31_threshold() -> None:
    """On hex8 (board_size=9, 61 valid cells), 2p territory victory triggers at 31 (not 41)."""
    state = BatchGameState.create_batch(1, 9, 2, device=torch.device("cpu"), board_type="hex8")
    state.current_player[0] = 1
    # P1 already has 28 territory spaces; collapsing a 3-cell corner+border reaches 31 == canonical min!
    state.territory_count[0, 1] = 28
    state.territory_count[0, 2] = 0

    # Find an isolated valid hex cell at (0, 4) surrounded by collapsed cells except neighbors (0,5) and (1,4)
    # Collapse entire board except (4,4), (4,5), (4,6) and a disconnected cell (2,4) bounded by P2 markers
    state.is_collapsed[0, :, :] = True
    state.is_collapsed[0, 2, 4] = False  # Disconnected interior cell
    # Hex even-row neighbors of (2,4): (1,4), (3,4), (2,3), (2,5), (1,5), (3,5)
    # Put P2 markers on two neighbors and leave remaining neighbors collapsed
    state.is_collapsed[0, 2, 5] = False
    state.marker_owner[0, 2, 5] = 2
    state.is_collapsed[0, 3, 4] = False
    state.marker_owner[0, 3, 4] = 2

    # Outside stacks for P1 and P2 so region (2,4) is color-disconnected & P1 has eligible cap
    state.is_collapsed[0, 6, 4] = False
    state.stack_owner[0, 6, 4] = 1
    state.stack_height[0, 6, 4] = 2
    state.cap_height[0, 6, 4] = 2
    state.ring_stack[0, 6, 4, :2] = 1

    state.is_collapsed[0, 6, 5] = False
    state.stack_owner[0, 6, 5] = 2
    state.stack_height[0, 6, 5] = 1
    state.cap_height[0, 6, 5] = 1
    state.ring_stack[0, 6, 5, 0] = 2

    compute_territory_batch(state, current_player_only=True)

    # 28 + 3 = 31 >= 31 -> territory victory achieved, so P1's stack at (6,4) MUST NOT be eliminated!
    assert int(state.territory_count[0, 1].item()) == 31
    assert int(state.stack_height[0, 6, 4].item()) == 2
    assert int(state.eliminated_rings[0, 1].item()) == 0


def test_is_color_disconnected_handles_tall_stack_above_max_depth() -> None:
    """_is_color_disconnected must not raise IndexError when stack_height > MAX_RING_STACK_DEPTH."""
    state = BatchGameState.create_batch(1, 8, 2, device=torch.device("cpu"))
    state.stack_owner[0, 6, 6] = 1
    state.stack_height[0, 6, 6] = MAX_RING_STACK_DEPTH + 2
    state.cap_height[0, 6, 6] = MAX_RING_STACK_DEPTH + 2
    state.ring_stack[0, 6, 6, :] = 1

    assert _is_color_disconnected(state, 0, {(0, 0)}) is True


# =============================================================================
# heuristic_weights.py regression tests
# =============================================================================


def test_get_weights_for_board_and_profile_key_handle_case_aliases_and_enum() -> None:
    """Board lookups must normalize case, short aliases ('sq19', 'hex'), and BoardType enums."""
    expected_sq19 = hw.HEURISTIC_V1_SQUARE19_2P

    assert hw.get_weights_for_board("SQUARE19", 2) == expected_sq19
    assert hw.get_weights_for_board("sq19", 2) == expected_sq19
    assert hw.get_weights_for_board(BoardType.SQUARE19, 2) == expected_sq19
    assert hw.get_profile_key("SQUARE19", 2) == "heuristic_v1_sq19_2p"
    assert hw.get_profile_key(BoardType.HEXAGONAL, 3) == "heuristic_v1_hex_3p"


def test_weight_getters_return_defensive_copies_preventing_global_mutation() -> None:
    """Mutating dicts returned by getters must NOT corrupt global HEURISTIC_WEIGHT_PROFILES."""
    orig_val = hw.HEURISTIC_WEIGHT_PROFILES["heuristic_v1_sq19_2p"]["WEIGHT_STACK_CONTROL"]

    w1 = hw.get_weights("heuristic_v1_sq19_2p")
    w1["WEIGHT_STACK_CONTROL"] = -9999.0
    assert hw.HEURISTIC_WEIGHT_PROFILES["heuristic_v1_sq19_2p"]["WEIGHT_STACK_CONTROL"] == orig_val

    w2 = hw.get_weights_for_board("square19", 2)
    w2["WEIGHT_STACK_CONTROL"] = -8888.0
    assert hw.HEURISTIC_WEIGHT_PROFILES["heuristic_v1_sq19_2p"]["WEIGHT_STACK_CONTROL"] == orig_val

    w3 = hw.get_weights_for_player_count(3)
    orig_3p = hw.HEURISTIC_WEIGHT_PROFILES["heuristic_v1_3p"]["WEIGHT_STACK_CONTROL"]
    w3["WEIGHT_STACK_CONTROL"] = -7777.0
    assert hw.HEURISTIC_WEIGHT_PROFILES["heuristic_v1_3p"]["WEIGHT_STACK_CONTROL"] == orig_3p

    w4 = hw.get_pure_heuristic_weights(4)
    orig_strong = hw.HEURISTIC_WEIGHT_PROFILES["heuristic_v1_strong"]["WEIGHT_STACK_CONTROL"]
    w4["WEIGHT_STACK_CONTROL"] = -6666.0
    assert hw.HEURISTIC_WEIGHT_PROFILES["heuristic_v1_strong"]["WEIGHT_STACK_CONTROL"] == orig_strong


def test_load_trained_profiles_handles_malformed_json_and_rejects_nan_inf_weights(
    tmp_path: Path,
) -> None:
    """load_trained_profiles_if_available must survive bad JSON and reject NaN/Inf/non-numeric weights."""
    original = dict(hw.HEURISTIC_WEIGHT_PROFILES)
    try:
        # 1. Malformed JSON returns {} cleanly without crashing
        bad_json = tmp_path / "broken.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        assert hw.load_trained_profiles_if_available(str(bad_json)) == {}

        # 2. Non-dict top-level payload returns {} cleanly
        list_json = tmp_path / "list.json"
        list_json.write_text("[1, 2, 3]", encoding="utf-8")
        assert hw.load_trained_profiles_if_available(str(list_json)) == {}

        # 3. Profile containing NaN / Inf / bool / string must be rejected, valid profile loaded
        mixed_json = tmp_path / "mixed.json"
        mixed_json.write_text(
            json.dumps(
                {
                    "profiles": {
                        "corrupt_nan": {"WEIGHT_STACK_CONTROL": float("nan")},
                        "corrupt_inf": {"WEIGHT_STACK_CONTROL": float("inf")},
                        "corrupt_str": {"WEIGHT_STACK_CONTROL": "ten"},
                        "corrupt_bool": {"WEIGHT_STACK_CONTROL": True},
                        "valid_custom": {"WEIGHT_STACK_CONTROL": 11},
                    }
                },
                allow_nan=True,
            ),
            encoding="utf-8",
        )
        loaded = hw.load_trained_profiles_if_available(str(mixed_json), mode="override")
        assert "corrupt_nan" not in loaded
        assert "corrupt_inf" not in loaded
        assert "corrupt_str" not in loaded
        assert "corrupt_bool" not in loaded
        assert "corrupt_nan" not in hw.HEURISTIC_WEIGHT_PROFILES
        assert loaded["valid_custom"]["WEIGHT_STACK_CONTROL"] == 11.0
        assert isinstance(loaded["valid_custom"]["WEIGHT_STACK_CONTROL"], float)
    finally:
        hw.HEURISTIC_WEIGHT_PROFILES.clear()
        hw.HEURISTIC_WEIGHT_PROFILES.update(original)
