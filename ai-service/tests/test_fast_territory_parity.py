"""
Test parity between fast territory detection and original implementation.

This test ensures that the optimized NumPy-based territory detection
produces identical results to the original Python implementation.
"""


import pytest

from app.board_manager import BoardManager
from app.models import BoardState, BoardType, MarkerInfo, Position, RingStack, Territory


def territories_equivalent(t1: list[Territory], t2: list[Territory]) -> bool:
    """Check if two lists of territories are equivalent (order-independent)."""
    if len(t1) != len(t2):
        return False

    # Convert to sets of frozen position sets for comparison
    def territory_to_positions(t: Territory) -> frozenset:
        return frozenset((p.x, p.y, p.z) for p in t.spaces)

    set1 = {territory_to_positions(t) for t in t1}
    set2 = {territory_to_positions(t) for t in t2}

    return set1 == set2


def create_board(
    board_type: BoardType,
    size: int,
    stacks: dict,
    markers: dict,
    collapsed: dict | None = None,
) -> BoardState:
    """Helper to create a BoardState."""
    return BoardState(
        type=board_type,
        size=size,
        stacks=stacks,
        markers=markers,
        collapsedSpaces=collapsed or {},
        eliminatedRings={},
        formedLines=[],
        territories={},
    )


def create_stack(x: int, y: int, player: int, height: int = 1) -> RingStack:
    """Helper to create a RingStack."""
    return RingStack(
        position=Position(x=x, y=y),
        rings=[player for _ in range(height)],  # List of player numbers
        controllingPlayer=player,
        stackHeight=height,
        capHeight=1,
    )


def create_marker(x: int, y: int, player: int) -> MarkerInfo:
    """Helper to create a MarkerInfo."""
    return MarkerInfo(
        position=Position(x=x, y=y),
        player=player,
        type='regular',
    )


class TestFastTerritoryParity:
    """Test cases for fast territory detection parity."""

    def run_parity_test(self, board: BoardState, player: int = 1) -> None:
        """Run both implementations and compare results."""
        # Avoid reloading the module and invalidating references used by
        # other engine tests. Call the fast path directly so it cannot fall back.
        from app.ai.territory_cache import find_disconnected_regions_fast

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("app.board_manager.USE_FAST_TERRITORY", False)
            original_result = BoardManager.find_disconnected_regions(board, player)
        fast_result = find_disconnected_regions_fast(board, player)

        # Compare results
        assert territories_equivalent(original_result, fast_result), (
            f"Territory mismatch!\n"
            f"Original: {len(original_result)} territories\n"
            f"Fast: {len(fast_result)} territories\n"
            f"Original positions: {[[(p.x, p.y) for p in t.spaces] for t in original_result]}\n"
            f"Fast positions: {[[(p.x, p.y) for p in t.spaces] for t in fast_result]}"
        )

    def test_empty_board_square8(self):
        """Empty board should have no disconnected regions."""
        board = create_board(BoardType.SQUARE8, 8, {}, {})
        self.run_parity_test(board)

    def test_single_player_square8(self):
        """Single player on board should have no disconnected regions."""
        stacks = {
            "3,3": create_stack(3, 3, 1),
            "4,4": create_stack(4, 4, 1),
        }
        board = create_board(BoardType.SQUARE8, 8, stacks, {})
        self.run_parity_test(board)

    def test_two_players_no_markers_square8(self):
        """Two players without markers - no disconnected regions."""
        stacks = {
            "2,2": create_stack(2, 2, 1),
            "5,5": create_stack(5, 5, 2),
        }
        board = create_board(BoardType.SQUARE8, 8, stacks, {})
        self.run_parity_test(board)

    def test_marker_border_creates_region_square8(self):
        """Markers forming a border should create disconnected region."""
        stacks = {
            "1,1": create_stack(1, 1, 1),
            "6,6": create_stack(6, 6, 2),
        }
        # Create a line of markers that could form a border
        markers = {
            "3,0": create_marker(3, 0, 1),
            "3,1": create_marker(3, 1, 1),
            "3,2": create_marker(3, 2, 1),
            "3,3": create_marker(3, 3, 1),
            "3,4": create_marker(3, 4, 1),
            "3,5": create_marker(3, 5, 1),
            "3,6": create_marker(3, 6, 1),
            "3,7": create_marker(3, 7, 1),
        }
        board = create_board(BoardType.SQUARE8, 8, stacks, markers)
        self.run_parity_test(board)

    def test_collapsed_spaces_square8(self):
        """Collapsed spaces should act as borders."""
        stacks = {
            "1,1": create_stack(1, 1, 1),
            "6,6": create_stack(6, 6, 2),
        }
        collapsed = {
            "3,0": True,
            "3,1": True,
            "3,2": True,
            "3,3": True,
            "3,4": True,
            "3,5": True,
            "3,6": True,
            "3,7": True,
        }
        board = create_board(BoardType.SQUARE8, 8, stacks, {}, collapsed)
        self.run_parity_test(board)

    def test_complex_scenario_square8(self):
        """Complex scenario with multiple stacks, markers, and collapsed."""
        stacks = {
            "1,1": create_stack(1, 1, 1),
            "2,2": create_stack(2, 2, 1),
            "5,5": create_stack(5, 5, 2),
            "6,6": create_stack(6, 6, 2),
        }
        markers = {
            "3,3": create_marker(3, 3, 1),
            "3,4": create_marker(3, 4, 1),
            "4,3": create_marker(4, 3, 2),
            "4,4": create_marker(4, 4, 2),
        }
        collapsed = {
            "0,0": True,
            "7,7": True,
        }
        board = create_board(BoardType.SQUARE8, 8, stacks, markers, collapsed)
        self.run_parity_test(board)

    def test_empty_board_hex(self):
        """Empty hex board should have no disconnected regions."""
        board = create_board(BoardType.HEXAGONAL, 7, {}, {})
        self.run_parity_test(board)

    def test_two_players_hex(self):
        """Two players on hex board."""
        stacks = {
            "0,0": create_stack(0, 0, 1),
            "3,0": create_stack(3, 0, 2),
        }
        board = create_board(BoardType.HEXAGONAL, 7, stacks, {})
        self.run_parity_test(board)

    def test_marker_border_hex(self):
        """Markers on hex board."""
        stacks = {
            "-2,0": create_stack(-2, 0, 1),
            "2,0": create_stack(2, 0, 2),
        }
        markers = {
            "0,-1": create_marker(0, -1, 1),
            "0,0": create_marker(0, 0, 1),
            "0,1": create_marker(0, 1, 1),
        }
        board = create_board(BoardType.HEXAGONAL, 7, stacks, markers)
        self.run_parity_test(board)

    def test_square19_basic(self):
        """Basic test on 19x19 board."""
        stacks = {
            "5,5": create_stack(5, 5, 1),
            "15,15": create_stack(15, 15, 2),
        }
        board = create_board(BoardType.SQUARE19, 19, stacks, {})
        self.run_parity_test(board)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _island_board() -> BoardState:
    return create_board(
        BoardType.SQUARE8, 8,
        {"0,0": create_stack(0, 0, 1), "5,5": create_stack(5, 5, 2)},
        {"6,5": create_marker(6, 5, 1), "5,6": create_marker(5, 6, 2)},
        {"1,0": 1, "0,1": 2},
    )


@pytest.mark.parametrize("fast", [False, True])
def test_identical_island_is_a_single_choice(monkeypatch, fast):
    import app.board_manager as bm

    monkeypatch.setattr(bm, "USE_FAST_TERRITORY", fast)
    regions = bm.BoardManager.find_disconnected_regions(_island_board(), 1)
    assert sum([p.to_key() for p in region.spaces] == ["0,0"] for region in regions) == 1


def test_cached_island_survives_repeated_lookup_and_invalidates_on_stack_change():
    from app.ai.territory_cache import RegionCache, find_disconnected_regions_fast

    board = _island_board()
    board.stacks["4,4"] = create_stack(4, 4, 1)
    cache = RegionCache()
    expected = find_disconnected_regions_fast(board, 1)
    assert expected
    first = find_disconnected_regions_fast(board, 1, cache)
    first[0].spaces.clear()
    assert find_disconnected_regions_fast(board, 1, cache) == expected
    # Change control with the same set of occupied cells and active colors.
    board.stacks["5,5"] = create_stack(5, 5, 1)
    board.stacks["0,0"] = create_stack(0, 0, 2)
    fresh = find_disconnected_regions_fast(board, 1)
    assert fresh != expected
    assert find_disconnected_regions_fast(board, 1, cache) == fresh


def test_cached_regions_preserve_border_color_and_unbordered_controller(monkeypatch):
    """A claim by P1 may rely on P2's border. Only the payer changes."""
    import app.board_manager as bm
    from app.ai.territory_cache import RegionCache, find_disconnected_regions_fast

    board = create_board(
        BoardType.SQUARE8, 8,
        {"0,0": create_stack(0, 0, 1), "7,7": create_stack(7, 7, 1), "4,4": create_stack(4, 4, 2)},
        {"0,1": create_marker(0, 1, 2), "1,0": create_marker(1, 0, 2)},
        {"6,7": 1, "7,6": 1},
    )

    def owners(regions):
        return {tuple(sorted(p.to_key() for p in r.spaces)): r.controlling_player for r in regions}

    monkeypatch.setattr(bm, "USE_FAST_TERRITORY", False)
    slow = owners(bm.BoardManager.find_disconnected_regions(board, 1))
    assert slow[("0,0",)] == 2
    assert slow[("7,7",)] == 1
    cache = RegionCache()
    for player in [1, 2]:
        assert owners(find_disconnected_regions_fast(board, player, cache)) == slow


@pytest.mark.parametrize(("board_type", "size"), [(BoardType.HEX8, 9), (BoardType.HEXAGONAL, 25)])
@pytest.mark.parametrize("short", ["stacks", "markers", "collapsed_spaces", "all"])
def test_mixed_axial_and_cube_keys_keep_regions_and_control(monkeypatch, board_type, size, short):
    """Every hex cell map accepts axial keys, including on the smaller board."""
    import app.board_manager as bm
    from app.ai.territory_cache import RegionCache, find_disconnected_regions_fast

    board = BoardState(type=board_type, size=size)
    origin = Position(x=0, y=0, z=0)
    marker = Position(x=-1, y=0, z=1)
    board.stacks[origin.to_key()] = RingStack(
        position=origin, rings=[2, 1], stackHeight=2, capHeight=1, controllingPlayer=1
    )
    board.markers[marker.to_key()] = MarkerInfo(position=marker, player=2, type="regular")
    board.collapsed_spaces["0,1,-1"] = 1

    def owners(regions):
        return {frozenset(p.to_key() for p in region.spaces): region.controlling_player for region in regions}

    monkeypatch.setattr(bm, "USE_FAST_TERRITORY", False)
    expected = owners(BoardManager.find_disconnected_regions(board, 1))
    assert len(expected) == 2 and set(expected.values()) == {1, 2}
    cache = RegionCache()
    assert owners(find_disconnected_regions_fast(board, 1, cache)) == expected
    for attr in ("stacks", "markers", "collapsed_spaces"):
        if short in (attr, "all"):
            cells = getattr(board, attr)
            key = next(iter(cells))
            cells[key.rsplit(",", 1)[0]] = cells.pop(key)

    assert owners(BoardManager.find_disconnected_regions(board, 1)) == expected
    for player in (1, 2):
        assert owners(find_disconnected_regions_fast(board, player, cache)) == expected
