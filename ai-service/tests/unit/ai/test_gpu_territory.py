"""Tests for GPU territory processing module.

Tests the territory detection and processing functions.
"""

import pytest
import torch

from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_territory import (
    _find_all_regions,
    _find_eligible_territory_cap,
    _is_color_disconnected,
    _is_physically_disconnected,
    compute_territory_batch,
)

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def device():
    """Get test device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@pytest.fixture
def board_size():
    return 8


@pytest.fixture
def num_players():
    return 2


# =============================================================================
# Helper Functions
# =============================================================================


def create_test_state(batch_size: int, board_size: int, num_players: int, device: torch.device):
    """Create a test BatchGameState."""
    return BatchGameState.create_batch(
        batch_size=batch_size,
        board_size=board_size,
        num_players=num_players,
        device=device,
    )


def collapse_region(state, game_idx: int, positions: list, owner: int = 0):
    """Collapse a region of cells."""
    for y, x in positions:
        state.is_collapsed[game_idx, y, x] = True
        if owner > 0:
            state.territory_owner[game_idx, y, x] = owner


def place_stack(state, game_idx: int, y: int, x: int, owner: int, height: int):
    """Place a stack at a position."""
    state.stack_owner[game_idx, y, x] = owner
    state.stack_height[game_idx, y, x] = height
    state.cap_height[game_idx, y, x] = height
    # Also set ring_stack for active colors detection
    for depth in range(height):
        state.ring_stack[game_idx, y, x, depth] = owner


def place_marker(state, game_idx: int, y: int, x: int, owner: int):
    """Place a marker at a position."""
    state.marker_owner[game_idx, y, x] = owner


# =============================================================================
# Tests for _find_eligible_territory_cap
# =============================================================================


class TestFindEligibleTerritoryCap:
    """Tests for finding eligible stacks for territory elimination."""

    def test_finds_owned_stack(self, device, board_size, num_players):
        """Should find a stack owned by the player."""
        state = create_test_state(2, board_size, num_players, device)

        # Place a stack for player 1
        place_stack(state, 0, 3, 3, owner=1, height=2)

        result = _find_eligible_territory_cap(state, 0, player=1)

        assert result is not None
        y, x, height = result
        assert y == 3
        assert x == 3
        assert height == 2

    def test_returns_none_when_no_stacks(self, device, board_size, num_players):
        """Should return None when player has no stacks."""
        state = create_test_state(2, board_size, num_players, device)

        result = _find_eligible_territory_cap(state, 0, player=1)

        assert result is None

    def test_excludes_specified_positions(self, device, board_size, num_players):
        """Should exclude positions from excluded_positions set."""
        state = create_test_state(2, board_size, num_players, device)

        # Place two stacks for player 1
        place_stack(state, 0, 3, 3, owner=1, height=2)
        place_stack(state, 0, 5, 5, owner=1, height=3)

        # Exclude (3, 3)
        result = _find_eligible_territory_cap(state, 0, player=1,
                                               excluded_positions={(3, 3)})

        assert result is not None
        y, x, _height = result
        assert (y, x) != (3, 3)

    def test_ignores_other_players_stacks(self, device, board_size, num_players):
        """Should not find stacks owned by other players."""
        state = create_test_state(2, board_size, num_players, device)

        # Place a stack for player 2
        place_stack(state, 0, 3, 3, owner=2, height=2)

        result = _find_eligible_territory_cap(state, 0, player=1)

        assert result is None

    def test_finds_height_1_stacks(self, device, board_size, num_players):
        """Should find stacks with height 1 (per RR-CANON-R145)."""
        state = create_test_state(2, board_size, num_players, device)

        # Place a height-1 stack
        place_stack(state, 0, 3, 3, owner=1, height=1)

        result = _find_eligible_territory_cap(state, 0, player=1)

        assert result is not None
        _, _, height = result
        assert height == 1


# =============================================================================
# Tests for _find_all_regions
# =============================================================================


class TestFindAllRegions:
    """Tests for region detection."""

    def test_entire_board_is_one_region(self, device, board_size, num_players):
        """Non-collapsed board should be one region."""
        state = create_test_state(2, board_size, num_players, device)

        regions = _find_all_regions(state, 0)

        assert len(regions) == 1
        assert len(regions[0]) == board_size * board_size

    def test_collapsed_cells_separate_regions(self, device, board_size, num_players):
        """Collapsed cells should separate regions."""
        state = create_test_state(2, board_size, num_players, device)

        # Collapse a vertical line to split board
        for y in range(board_size):
            collapse_region(state, 0, [(y, 4)])

        regions = _find_all_regions(state, 0)

        # Should have at least 2 regions (left and right of the line)
        assert len(regions) >= 2

    def test_empty_collapsed_board(self, device, board_size, num_players):
        """Fully collapsed board should have no regions."""
        state = create_test_state(2, board_size, num_players, device)

        # Collapse entire board
        for y in range(board_size):
            for x in range(board_size):
                collapse_region(state, 0, [(y, x)])

        regions = _find_all_regions(state, 0)

        assert len(regions) == 0

    def test_isolated_cell(self, device, board_size, num_players):
        """Single isolated cell should be its own region."""
        state = create_test_state(2, board_size, num_players, device)

        # Collapse everything except (3, 3)
        for y in range(board_size):
            for x in range(board_size):
                if (y, x) != (3, 3):
                    collapse_region(state, 0, [(y, x)])

        regions = _find_all_regions(state, 0)

        assert len(regions) == 1
        assert len(regions[0]) == 1
        assert (3, 3) in regions[0]

    def test_multiple_isolated_regions(self, device, board_size, num_players):
        """Multiple isolated cells should be separate regions."""
        state = create_test_state(2, board_size, num_players, device)

        # Collapse everything except a few scattered cells
        for y in range(board_size):
            for x in range(board_size):
                collapse_region(state, 0, [(y, x)])

        # Uncollapse a few isolated cells
        state.is_collapsed[0, 0, 0] = False
        state.is_collapsed[0, 7, 7] = False

        regions = _find_all_regions(state, 0)

        assert len(regions) == 2


# =============================================================================
# Tests for _is_physically_disconnected
# =============================================================================


class TestIsPhysicallyDisconnected:
    """Tests for physical disconnection detection."""

    def test_not_disconnected_when_connected_to_outside(self, device, board_size, num_players):
        """Region connected to outside should not be disconnected."""
        state = create_test_state(2, board_size, num_players, device)

        # Use a small region in the corner
        region = {(0, 0), (0, 1), (1, 0)}

        is_disconnected, _border_player = _is_physically_disconnected(state, 0, region)

        # Corner region is connected to rest of board
        assert not is_disconnected

    def test_disconnected_by_single_color_markers(self, device, board_size, num_players):
        """Region surrounded by single-color markers should be disconnected."""
        state = create_test_state(2, board_size, num_players, device)

        # Create a small isolated region in the center
        region = {(3, 3), (3, 4), (4, 3), (4, 4)}

        # Surround with player 1's markers
        for y in range(2, 6):
            for x in range(2, 6):
                if (y, x) not in region and (y == 2 or y == 5 or x == 2 or x == 5):
                    place_marker(state, 0, y, x, owner=1)

        # Collapse everything outside the marker ring
        for y in range(board_size):
            for x in range(board_size):
                if y < 2 or y > 5 or x < 2 or x > 5:
                    collapse_region(state, 0, [(y, x)])

        is_disconnected, border_player = _is_physically_disconnected(state, 0, region)

        # Region should be disconnected by player 1's markers
        assert is_disconnected
        assert border_player == 1

    def test_not_disconnected_by_multiple_colors(self, device, board_size, num_players):
        """Region surrounded by multiple players' markers should not be disconnected."""
        state = create_test_state(2, board_size, num_players, device)

        # Create a small region
        region = {(3, 3), (3, 4), (4, 3), (4, 4)}

        # Surround with markers from both players
        place_marker(state, 0, 2, 3, owner=1)
        place_marker(state, 0, 2, 4, owner=2)
        place_marker(state, 0, 3, 2, owner=1)
        place_marker(state, 0, 4, 2, owner=2)

        is_disconnected, _border_player = _is_physically_disconnected(state, 0, region)

        # Multiple colors means not physically disconnected
        assert not is_disconnected


# =============================================================================
# Tests for _is_color_disconnected
# =============================================================================


class TestIsColorDisconnected:
    """Tests for color disconnection detection."""

    def test_empty_region_is_color_disconnected(self, device, board_size, num_players):
        """Empty region should be color-disconnected (empty set < active colors)."""
        state = create_test_state(2, board_size, num_players, device)

        # Place stacks outside the region
        place_stack(state, 0, 7, 7, owner=1, height=2)
        place_stack(state, 0, 7, 6, owner=2, height=2)

        # Region with no stacks
        region = {(0, 0), (0, 1), (1, 0), (1, 1)}

        is_disconnected = _is_color_disconnected(state, 0, region)

        assert is_disconnected

    def test_region_with_all_colors_not_disconnected(self, device, board_size, num_players):
        """Region with all active colors should not be color-disconnected."""
        state = create_test_state(2, board_size, num_players, device)

        # Place stacks for both players in region
        region = {(0, 0), (0, 1), (1, 0), (1, 1)}
        place_stack(state, 0, 0, 0, owner=1, height=2)
        place_stack(state, 0, 0, 1, owner=2, height=2)

        is_disconnected = _is_color_disconnected(state, 0, region)

        assert not is_disconnected

    def test_region_with_subset_colors_is_disconnected(self, device, board_size, num_players):
        """Region with only some colors should be color-disconnected."""
        state = create_test_state(2, board_size, num_players, device)

        # Place stacks outside region for both players
        place_stack(state, 0, 7, 7, owner=1, height=2)
        place_stack(state, 0, 7, 6, owner=2, height=2)

        # Region has only player 1's stack
        region = {(0, 0), (0, 1), (1, 0), (1, 1)}
        place_stack(state, 0, 0, 0, owner=1, height=2)

        is_disconnected = _is_color_disconnected(state, 0, region)

        # Region has {1}, active colors are {1, 2}, so it's a strict subset
        assert is_disconnected

    def test_no_active_colors_not_disconnected(self, device, board_size, num_players):
        """Empty board (no active colors) should not be color-disconnected."""
        state = create_test_state(2, board_size, num_players, device)

        region = {(0, 0), (0, 1), (1, 0), (1, 1)}

        is_disconnected = _is_color_disconnected(state, 0, region)

        # No active colors, so no territory processing possible
        assert not is_disconnected


# =============================================================================
# Tests for compute_territory_batch
# =============================================================================


class TestComputeTerritoryBatch:
    """Tests for the main territory processing function."""

    def test_no_processing_on_single_region(self, device, board_size, num_players):
        """Single region (entire board) should not trigger territory processing."""
        state = create_test_state(2, board_size, num_players, device)

        # Place some stacks
        place_stack(state, 0, 3, 3, owner=1, height=2)
        place_stack(state, 0, 5, 5, owner=2, height=2)

        initial_territory = state.territory_count[0, 1].item()

        compute_territory_batch(state)

        # No territory should be claimed (board is one connected region)
        assert state.territory_count[0, 1].item() == initial_territory

    def test_respects_game_mask(self, device, board_size, num_players):
        """Should only process games in the mask."""
        state = create_test_state(4, board_size, num_players, device)

        for g in range(4):
            for y in range(board_size):
                collapse_region(state, g, [(y, 4)])
            place_stack(state, g, 3, 3, owner=1, height=2)
            place_stack(state, g, 3, 6, owner=2, height=2)

        game_mask = torch.tensor([True, False, True, False], dtype=torch.bool, device=device)
        moves, regions = compute_territory_batch(state, game_mask=game_mask)

        assert set(moves) == {0, 2}
        assert set(regions) == {0, 2}
        for g in (0, 2):
            assert moves[g] == [(2, 0, 0, 3, 6, 0)]
            assert int(state.territory_count[g, 2]) == 32
            assert int(state.eliminated_rings[g, 1]) == 2
            assert int(state.eliminated_rings[g, 2]) == 2
        for g in (1, 3):
            assert int(state.territory_count[g, 1]) == 0
            assert int(state.territory_count[g, 2]) == 0
            assert int(state.stack_height[g, 3, 3]) == 2
            assert int(state.stack_height[g, 3, 6]) == 2

    def test_collapses_disconnected_region(self, device, board_size, num_players):
        """Should collapse disconnected regions and update territory count."""
        state = create_test_state(2, board_size, num_players, device)

        for y in range(board_size):
            for x in range(board_size):
                if not ((y <= 1 and x <= 1) or (y >= 6 and x >= 6)):
                    collapse_region(state, 0, [(y, x)])

        place_stack(state, 0, 6, 6, owner=1, height=3)
        place_stack(state, 0, 7, 7, owner=1, height=2)

        moves, regions = compute_territory_batch(state)

        assert moves == {0: [(1, 0, 0, 6, 6, 0)]}
        assert regions == {0: (0, 0, 0)}
        assert bool(state.is_collapsed[0, :2, :2].all())
        assert bool((state.territory_owner[0, :2, :2] == 1).all())
        assert int(state.territory_count[0, 1]) == 4
        assert int(state.stack_height[0, 6, 6]) == 0
        assert int(state.stack_height[0, 7, 7]) == 2
        assert int(state.eliminated_rings[0, 1]) == 3
        assert int(state.territory_count[1, 1]) == 0

    def test_eliminates_cap_on_territory_processing(self, device, board_size, num_players):
        """Territory processing should eliminate a cap (RR-CANON-R145)."""
        state = create_test_state(2, board_size, num_players, device)

        for y in range(board_size):
            collapse_region(state, 0, [(y, 4)])

        place_stack(state, 0, 3, 2, owner=1, height=3)
        place_stack(state, 0, 3, 6, owner=1, height=2)
        place_stack(state, 0, 5, 2, owner=2, height=2)

        moves, regions = compute_territory_batch(state)

        assert moves == {0: [(1, 0, 5, 3, 2, 0)]}
        assert regions == {0: (0, 5, 0)}
        assert bool(state.is_collapsed[0, :, 5:].all())
        assert int(state.territory_count[0, 1]) == 24
        assert int(state.stack_height[0, 3, 2]) == 0
        assert int(state.stack_height[0, 3, 6]) == 0
        assert int(state.stack_height[0, 5, 2]) == 2
        assert int(state.eliminated_rings[0, 1]) == 5


# =============================================================================
# Edge Cases
# =============================================================================


class TestTerritoryEdgeCases:
    """Edge cases for territory processing."""

    def test_empty_board_no_crash(self, device, board_size, num_players):
        """Empty board should not claim territory or collapse cells."""
        state = create_test_state(2, board_size, num_players, device)

        moves, regions = compute_territory_batch(state)

        assert moves == {}
        assert regions == {}
        assert not bool(state.is_collapsed.any())
        assert int(state.territory_count.sum()) == 0

    def test_fully_collapsed_board_no_crash(self, device, board_size, num_players):
        """Fully collapsed board should leave territory counts unchanged."""
        state = create_test_state(2, board_size, num_players, device)

        for y in range(board_size):
            for x in range(board_size):
                collapse_region(state, 0, [(y, x)])

        moves, regions = compute_territory_batch(state)

        assert moves == {}
        assert regions == {}
        assert bool(state.is_collapsed[0].all())
        assert int(state.territory_count.sum()) == 0

    def test_large_batch(self, device, board_size, num_players):
        """Should handle large batches without spurious claims."""
        batch_size = 100
        state = create_test_state(batch_size, board_size, num_players, device)

        for g in range(batch_size):
            place_stack(state, g, 3, 3, owner=1, height=2)

        moves, regions = compute_territory_batch(state)

        assert moves == {}
        assert regions == {}
        assert bool((state.stack_height[:, 3, 3] == 2).all())
        assert int(state.territory_count.sum()) == 0

    def test_four_player_game(self, device, board_size):
        """Should work with 4 players without spurious territory claims."""
        state = create_test_state(2, board_size, num_players=4, device=device)

        place_stack(state, 0, 0, 0, owner=1, height=2)
        place_stack(state, 0, 7, 7, owner=2, height=2)
        place_stack(state, 0, 0, 7, owner=3, height=2)
        place_stack(state, 0, 7, 0, owner=4, height=2)

        moves, regions = compute_territory_batch(state)

        assert moves == {}
        assert regions == {}
        for y, x in ((0, 0), (7, 7), (0, 7), (7, 0)):
            assert int(state.stack_height[0, y, x]) == 2
        assert int(state.territory_count.sum()) == 0


# =============================================================================
# RR-CANON-R145 step 2: border-only marker collapse
# =============================================================================


class TestBorderOnlyMarkerCollapse:
    """Only territory-adjacent border markers collapse (mirrors CPU/TS)."""

    def test_corner_region_collapses_only_its_two_border_markers(self, device):
        state = create_test_state(1, 8, 3, device)
        # P2 markers enclose (0,0); a P2 chain runs along row 0; a P3 marker
        # touches the chain diagonally. (y, x) indexing.
        place_marker(state, 0, 0, 1, owner=2)
        place_marker(state, 0, 1, 0, owner=2)
        for x in range(2, 8):
            place_marker(state, 0, 0, x, owner=2)
        place_marker(state, 0, 1, 2, owner=3)
        place_stack(state, 0, 6, 6, owner=1, height=2)
        place_stack(state, 0, 3, 6, owner=2, height=1)
        place_stack(state, 0, 6, 3, owner=3, height=1)

        compute_territory_batch(state, current_player_only=True)

        assert bool(state.is_collapsed[0, 0, 0])
        assert bool(state.is_collapsed[0, 0, 1])
        assert bool(state.is_collapsed[0, 1, 0])
        assert int(state.territory_count[0, 1]) == 3
        for x in range(2, 8):
            assert int(state.marker_owner[0, 0, x]) == 2
            assert not bool(state.is_collapsed[0, 0, x])
        assert int(state.marker_owner[0, 1, 2]) == 3


class TestInitialTerritoryViewMPSBatching:
    """Verify _initial_territory_view snapshots MPS batches once without touching CPU path."""

    def test_cpu_and_single_game_return_state_directly(self):
        from app.ai.gpu_territory import _initial_territory_view

        cpu_state = create_test_state(2, 8, 2, torch.device("cpu"))
        assert _initial_territory_view(cpu_state) is cpu_state

    def test_cpu_compute_territory_batch_does_not_double_count_territory(self):
        """Regression: CPU numpy view of state.territory_count must not double-increment."""
        cpu = torch.device("cpu")
        state = create_test_state(1, 8, 2, cpu)
        place_marker(state, 0, 0, 1, owner=2)
        place_marker(state, 0, 1, 0, owner=2)
        place_stack(state, 0, 6, 6, owner=1, height=2)
        place_stack(state, 0, 4, 4, owner=2, height=1)

        compute_territory_batch(state, current_player_only=True)
        # Corner cell (0,0) + 2 border markers (0,1) & (1,0) = 3, never 6.
        assert int(state.territory_count[0, 1]) == 3

    def test_mps_multi_game_view_and_parity_with_cpu(self):
        if not torch.backends.mps.is_available():
            pytest.skip("MPS not available")
        from app.ai.gpu_territory import _initial_territory_view

        mps = torch.device("mps")
        cpu = torch.device("cpu")

        single = create_test_state(1, 8, 2, mps)
        assert _initial_territory_view(single) is single

        mps_state = create_test_state(2, 8, 2, mps)
        cpu_state = create_test_state(2, 8, 2, cpu)
        for st in (mps_state, cpu_state):
            for g in range(2):
                place_marker(st, g, 0, 1, owner=2)
                place_marker(st, g, 1, 0, owner=2)
                place_stack(st, g, 6, 6, owner=1, height=2)
                place_stack(st, g, 4, 4, owner=2, height=1)

        view = _initial_territory_view(mps_state)
        assert view is not mps_state
        assert view.stack_height.device.type == "cpu"

        mps_moves, mps_pos = compute_territory_batch(mps_state, current_player_only=True)
        cpu_moves, cpu_pos = compute_territory_batch(cpu_state, current_player_only=True)
        assert mps_moves == cpu_moves
        assert mps_pos == cpu_pos
        assert torch.equal(mps_state.is_collapsed.cpu(), cpu_state.is_collapsed)
        assert torch.equal(mps_state.territory_count.cpu(), cpu_state.territory_count)

