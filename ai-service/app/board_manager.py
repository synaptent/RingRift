"""Board-level helpers for the RingRift AI service.

**SSoT (Single Source of Truth) Policy:**

The canonical rules defined in ``RULES_CANONICAL_SPEC.md`` are the ultimate
authority for RingRift game semantics. The TS shared engine
(``src/shared/engine/**``) is the primary executable derivation. This Python
module is a *host adapter* that must mirror the canonical rules. If this code
disagrees with the canonical rules or the validated TS engine behaviour, this
code must be updated—never the other way around.
"""
from __future__ import annotations

import os
from functools import lru_cache
from itertools import count as count_from

from .models import (
    BoardState,
    BoardType,
    GameState,
    LineInfo,
    MarkerInfo,
    Position,
    ProgressSnapshot,
    RingStack,
    Territory,
)

__all__ = ["BoardManager"]

# Environment flag to use fast territory detection.
#
# Fast territory detection (app.ai.territory_cache.find_disconnected_regions_fast)
# is an optimisation layer over the canonical BoardManager implementation. It
# must exactly match the shared TS engine's territoryDetection helpers; any
# deviation is a *bug in the fast path*, not in the rules spec.
#
# The fast path has been validated for parity across all board types
# (square8, hex8, square19, hexagonal) including marker border detection on
# hexagonal boards. It's now enabled by default for performance gains.
#
# To disable and use the slow path:
#   export RINGRIFT_USE_FAST_TERRITORY=false
USE_FAST_TERRITORY = os.getenv('RINGRIFT_USE_FAST_TERRITORY', 'true').lower() == 'true'


def _get_position_keys_for_lookup(position: Position, board_type: BoardType) -> list[str]:
    """
    Get position keys to try when looking up stacks/markers.

    For hexagonal boards, data may be stored with either "x,y" or "x,y,z" keys.
    This helper returns both formats to ensure lookups succeed regardless of
    how the data was stored.

    Args:
        position: The position to look up
        board_type: The board type (affects key format for hex boards)

    Returns:
        List of keys to try, in order of preference
    """
    primary_key = position.to_key()
    keys = [primary_key]

    # For hex boards, also try the abbreviated "x,y" format if the primary
    # key includes z. Data may be stored in either format.
    if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
        parts = primary_key.split(",")
        if len(parts) == 3:
            # Primary is "x,y,z", also try "x,y"
            short_key = f"{parts[0]},{parts[1]}"
            keys.append(short_key)
        elif len(parts) == 2 and position.z is None:
            # Primary is "x,y" without z, also compute and try "x,y,z"
            z = -position.x - position.y
            full_key = f"{position.x},{position.y},{z}"
            keys.append(full_key)

    return keys


@lru_cache(maxsize=1024)
def _movement_rays(
    board_type: BoardType, size: int, origin: Position
) -> tuple[tuple[tuple[Position, str, str | None], ...], ...]:
    """In-bounds cells in generator order. Only immutable geometry is cached."""
    rays = []
    for direction in BoardManager._get_all_directions(board_type):
        ray = []
        for distance in count_from(1):
            pos = BoardManager._add_direction(origin, direction, distance)
            if not BoardManager.is_valid_position(pos, board_type, size):
                break
            keys = _get_position_keys_for_lookup(pos, board_type)
            ray.append((pos, keys[0], keys[1] if len(keys) > 1 else None))
        rays.append(tuple(ray))
    return tuple(rays)


class BoardManager:
    """Helper for board‑level operations in the AI service.

    **SSoT Policy:** This is a *host adapter*, NOT a rules SSoT. The canonical
    rules in ``RULES_CANONICAL_SPEC.md`` are the ultimate authority. If this
    code disagrees with the canonical rules or the validated TS engine
    behaviour, THIS CODE IS WRONG and must be fixed to match.

    This class mirrors the behaviour of the TypeScript ``BoardManager``
    used by the shared engine and backend host, providing:

    - stack/marker/collapsed‑space queries,
    - board hashing for trace/parity tooling, and
    - line/territory discovery helpers used by the Python rules engine.

    It is intentionally side‑effect‑free; callers pass in ``BoardState``
    instances and receive derived views or new value objects.
    """

    @staticmethod
    def get_stack(
        position: Position, board: BoardState
    ) -> RingStack | None:
        """Return the stack at ``position`` or ``None`` if empty."""
        # Try multiple key formats for hex boards (data may use "x,y" or "x,y,z")
        for pos_key in _get_position_keys_for_lookup(position, board.type):
            stack = board.stacks.get(pos_key)
            if stack is not None:
                return stack
        return None

    @staticmethod
    def get_stack_key(position: Position, board: BoardState) -> str:
        """Return the key ``position``'s stack is stored under (see get_stack)."""
        keys = _get_position_keys_for_lookup(position, board.type)
        return next((key for key in keys if key in board.stacks), keys[0])

    @staticmethod
    def get_marker_key(position: Position, board: BoardState) -> str:
        """Return the stored key for marker mutation and incremental hashing."""
        primary = position.to_key()
        if primary in board.markers or board.type not in (BoardType.HEX8, BoardType.HEXAGONAL):
            return primary
        for alternate in _get_position_keys_for_lookup(position, board.type)[1:]:
            if alternate in board.markers:
                return alternate
        return primary

    @staticmethod
    def matches_position_key(position: Position, key: str, board_type: BoardType) -> bool:
        """A saved origin may be axial even though the action must be a cube."""
        if position.to_key() == key:
            return True
        if position.z is not None and position.z != -position.x - position.y:
            return False
        return key in _get_position_keys_for_lookup(position, board_type)

    @staticmethod
    def move_origin(position: Position, board_type: BoardType) -> Position:
        """Emit legal cube coordinates from a saved axial origin during enumeration."""
        if position.z is None and board_type in (BoardType.HEX8, BoardType.HEXAGONAL):
            return Position(x=position.x, y=position.y, z=-position.x - position.y)
        return position

    @staticmethod
    def is_valid_position(
        position: Position, board_type: BoardType, size: int
    ) -> bool:
        """Return True if ``position`` is on the board for ``board_type``.

        Note: Hex boards have two conventions for ``size``:
          - Convention A: size = radius + 1 (e.g., size=13 for radius=12)
          - Convention B: size = 2*radius + 1 (e.g., size=25 for radius=12)

        This function detects which convention is used based on size value
        and computes radius accordingly for backwards compatibility.
        """
        if board_type == BoardType.SQUARE8:
            return 0 <= position.x < 8 and 0 <= position.y < 8
        elif board_type == BoardType.SQUARE10:
            return 0 <= position.x < 10 and 0 <= position.y < 10
        elif board_type == BoardType.SQUARE19:
            return 0 <= position.x < 19 and 0 <= position.y < 19
        elif board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
            # Compute z from x,y if not provided (hex constraint: x + y + z = 0)
            z = position.z if position.z is not None else -position.x - position.y

            # Hex size is now standardized as bounding box = 2*radius + 1
            # (HEXAGONAL: size=25 -> radius=12, HEX8: size=9 -> radius=4)
            radius = (size - 1) // 2

            return (abs(position.x) <= radius and
                    abs(position.y) <= radius and
                    abs(z) <= radius and
                    position.x + position.y + z == 0)
        return False

    @staticmethod
    def is_collapsed_space(position: Position, board: BoardState) -> bool:
        # Try multiple key formats for hex boards
        return any(pos_key in board.collapsed_spaces for pos_key in _get_position_keys_for_lookup(position, board.type))

    @staticmethod
    def get_marker(position: Position, board: BoardState) -> MarkerInfo | None:
        """Return the marker at ``position`` or ``None`` if no marker."""
        # Try multiple key formats for hex boards (data may use "x,y" or "x,y,z")
        for pos_key in _get_position_keys_for_lookup(position, board.type):
            marker = board.markers.get(pos_key)
            if marker is not None:
                return marker
        return None

    @staticmethod
    def get_player_stacks(
        board: BoardState, player_number: int
    ) -> list[RingStack]:
        return [
            stack for stack in board.stacks.values()
            if stack.controlling_player == player_number
        ]

    @staticmethod
    def hash_game_state(state: GameState) -> str:
        """
        Canonical hash of a GameState used by tests and diagnostic tooling to
        detect state changes and compare backend/sandbox traces.
        Matches TypeScript implementation in src/shared/engine/core.ts

        Delegates to app.rules.core.hash_game_state for consistent cross-engine
        parity with the TypeScript fingerprintGameState function.
        """
        from app.rules.core import hash_game_state as core_hash_game_state

        return core_hash_game_state(state)

    @staticmethod
    def find_all_lines(board: BoardState, num_players: int = 3) -> list[LineInfo]:
        """
        Find all marker lines on the board.

        Line length thresholds per RR-CANON-R120:
        - square8 2-player: 4
        - square8 3-4 player: 3
        - square10 / square19 / hexagonal: 4 (all player counts)

        Mirrors src/shared/engine/lineDetection.findAllLines and the server
        BoardManager.findAllLines implementation:
        - Lines are formed by MARKERS, not stacks.
        - Collapsed spaces and stacks act as hard blockers.
        - Uses canonical line directions per board type to avoid duplicates.
        """
        from app.rules.core import get_effective_line_length

        lines: list[LineInfo] = []
        processed_keys = set()

        # Determine line length based on board type AND player count.
        # Canonical rules (RR-CANON-R120) use player-count-aware thresholds.
        min_length = get_effective_line_length(board.type, num_players)

        directions = BoardManager._get_line_directions(board.type)

        # Iterate through all markers
        for _pos_key, marker in board.markers.items():
            start_pos = marker.position
            player = marker.player

            # Treat stacks and collapsed spaces as hard blockers that fully
            # remove this cell from line consideration.
            if BoardManager.is_collapsed_space(start_pos, board):
                continue
            if BoardManager.get_stack(start_pos, board):
                continue

            for direction in directions:
                current_line_positions = BoardManager._find_line_in_direction(
                    start_pos,
                    direction,
                    player,
                    board,
                )

                if len(current_line_positions) < min_length:
                    continue

                line_key = "|".join(
                    sorted(pos.to_key() for pos in current_line_positions),
                )
                if line_key in processed_keys:
                    continue

                processed_keys.add(line_key)
                lines.append(
                    LineInfo(
                        positions=current_line_positions,
                        player=player,
                        length=len(current_line_positions),
                        direction=Position(
                            x=direction[0],
                            y=direction[1],
                            z=direction[2],
                        ),
                    )
                )

        return lines

    @staticmethod
    def find_disconnected_regions(
        board: BoardState, player_number: int
    ) -> list[Territory]:
        """
        Python analogue of the TS BoardManager.findDisconnectedRegions.

        A region is considered disconnected when:

        1. Physical disconnection:
           It is separated from the rest of the board by a border composed of
           collapsed spaces, board edges, or markers belonging to a *single*
           border color (or no markers at all, in which case only collapsed
           spaces and edges form the border).

        2. Representation:
           The set of players with stacks inside the region is a proper subset
           of the active players on the board (at least one active player is
           not represented inside the region).

        Eligibility is independent of the marker color. The move generator
        attributes unclaimed regions to the moving player before recording.
        """
        # Use fast path with pre-computed geometry when enabled
        if USE_FAST_TERRITORY:
            try:
                from .ai.territory_cache import find_disconnected_regions_fast, thread_region_cache
                # One turn asks for the same board's regions several times
                # (move list, validation, phase change). The key is exact.
                return find_disconnected_regions_fast(board, player_number, thread_region_cache())
            except ImportError:
                pass  # Fall back to original implementation

        regions: list[Territory] = []

        # RR-PARITY-FIX-2026-01-13: Identify active players (those with ANY ring on board).
        # Previously only counted controlling_player (top ring), but TS counts ALL ring
        # owners in each stack. This caused territory disconnection divergence in 4p games
        # where buried rings change the active player set.
        # Mirrors TS territoryDetection.ts:48-58.
        active_players = set()
        for stack in board.stacks.values():
            # Add ALL ring owners in the stack, not just controlling player
            for ring_owner in stack.rings:
                active_players.add(ring_owner)

        # RR-PARITY-FIX-2026-01-13: Exit only when NO active players.
        # TS allows single-player disconnection (RegionColors = {} is a strict subset
        # of any non-empty ActiveColors). Mirrors TS territoryDetection.ts:62-65.
        if len(active_players) == 0:
            return []

        # Collect all marker colours present on the board
        marker_colors = set()
        for marker in board.markers.values():
            marker_colors.add(marker.player)

        # Regions where markers of a specific colour act as borders
        for border_color in marker_colors:
            regions.extend(
                BoardManager._find_regions_with_border_color(
                    board,
                    border_color,
                    active_players,
                )
            )

        # Regions surrounded only by collapsed spaces and edges (no marker
        # borders).
        regions.extend(
            BoardManager._find_regions_without_marker_border(
                board,
                active_players,
            )
        )

        # RR-CANON-R144: an island behind collapsed cells can be found
        # for several unrelated marker colors. Offer the same cells once.
        if len(regions) < 2:
            return regions
        distinct: dict[frozenset[str], Territory] = {}
        for region in regions:
            key = frozenset(p.to_key() for p in region.spaces)
            # Keep the first enumeration order, with collapsed-only
            # attribution taking precedence over unrelated markers.
            if key in distinct:
                distinct[key].controlling_player = region.controlling_player
            else:
                distinct[key] = region
        return list(distinct.values())

    @staticmethod
    def _generate_all_positions_for_board(board: BoardState) -> list[Position]:
        """Generate all valid positions for the given board."""
        positions: list[Position] = []
        if board.type == BoardType.SQUARE8:
            for x in range(8):
                for y in range(8):
                    positions.append(Position(x=x, y=y))
        elif board.type == BoardType.SQUARE10:
            positions = [Position(x=x, y=y) for x in range(10) for y in range(10)]
        elif board.type == BoardType.SQUARE19:
            for x in range(19):
                for y in range(19):
                    positions.append(Position(x=x, y=y))
        elif board.type in (BoardType.HEXAGONAL, BoardType.HEX8):
            # Hex boards: size = bounding box (2*radius + 1). Radius = (size - 1) // 2.
            radius = (board.size - 1) // 2
            for x in range(-radius, radius + 1):
                for y in range(-radius, radius + 1):
                    z = -x - y
                    if (
                        abs(x) <= radius
                        and abs(y) <= radius
                        and abs(z) <= radius
                    ):
                        # Include z for hexagonal boards - stacks/markers use "x,y,z" keys
                        positions.append(Position(x=x, y=y, z=z))
        return positions

    @staticmethod
    def _find_regions_with_border_color(
        board: BoardState,
        border_color: int,
        active_players: set,
    ) -> list[Territory]:
        """
        Find regions where markers of `border_color` act as borders.

        This mirrors the TS BoardManager.findRegionsWithBorderColor:

        - flood-fills regions while treating collapsed spaces and markers of
          `border_color` as boundaries;
        - then filters out regions that contain stacks for all active players.
        """
        disconnected_regions: list[Territory] = []
        visited: set = set()

        all_positions = BoardManager._generate_all_positions_for_board(board)

        for pos in all_positions:
            pos_key = pos.to_key()
            if pos_key in visited:
                continue

            # Skip borders: collapsed spaces or markers of border_color.
            if BoardManager.is_collapsed_space(pos, board):
                visited.add(pos_key)
                continue

            marker = BoardManager.get_marker(pos, board)
            if marker is not None and marker.player == border_color:
                visited.add(pos_key)
                continue

            region = BoardManager._explore_region_with_border_color(
                pos,
                board,
                border_color,
                visited,
            )
            if not region:
                continue

            represented_players = BoardManager._get_represented_players(
                region,
                board,
            )

            # Region must lack at least one active player's stacks.
            if len(represented_players) < len(active_players):
                disconnected_regions.append(
                    Territory(
                        **{
                            "spaces": region,
                            # Attribute control to the border color to avoid neutral regions.
                            "controllingPlayer": border_color,
                            "isDisconnected": True,
                        }
                    )
                )

        return disconnected_regions

    @staticmethod
    def _find_regions_without_marker_border(
        board: BoardState,
        active_players: set,
    ) -> list[Territory]:
        """
        Find regions surrounded only by collapsed spaces and edges (no marker
        borders).

        Mirrors the TS BoardManager.findRegionsWithoutMarkerBorder helper.
        """
        disconnected_regions: list[Territory] = []
        visited: set = set()

        all_positions = BoardManager._generate_all_positions_for_board(board)

        for pos in all_positions:
            pos_key = pos.to_key()
            if pos_key in visited:
                continue

            # Skip collapsed spaces outright.
            if BoardManager.is_collapsed_space(pos, board):
                visited.add(pos_key)
                continue

            region = BoardManager._explore_region_without_marker_border(
                pos,
                board,
                visited,
            )
            if not region:
                continue

            # Ensure region border is composed only of collapsed spaces and
            # edges (no markers).
            if not BoardManager._is_region_bordered_by_collapsed_only(
                region,
                board,
            ):
                continue

            represented_players = BoardManager._get_represented_players(
                region,
                board,
            )

            # R142 includes empty islands and any proper subset of active
            # colors. The move generator supplies the actor for unowned cells.
            if represented_players < active_players:
                disconnected_regions.append(
                    Territory(
                        spaces=region,
                        controllingPlayer=(
                            next(iter(represented_players)) if len(represented_players) == 1 else 0
                        ),
                        isDisconnected=True,
                    )
                )

        return disconnected_regions

    @staticmethod
    def _explore_region_with_border_color(
        start: Position,
        board: BoardState,
        border_color: int,
        visited: set,
    ) -> list[Position]:
        """
        Flood-fill to find a region where markers of `border_color` act as
        borders.

        Collapsed spaces and markers of `border_color` are treated as borders;
        all other spaces (empty, stacks, other-colour markers) are part of the
        region.
        """
        region: list[Position] = []
        queue: list[Position] = [start]
        local_visited: set = set()

        while queue:
            current = queue.pop(0)
            current_key = current.to_key()
            if current_key in local_visited:
                continue
            local_visited.add(current_key)
            visited.add(current_key)

            # Borders: collapsed spaces or markers of border_color.
            if BoardManager.is_collapsed_space(current, board):
                continue

            marker = BoardManager.get_marker(current, board)
            if marker is not None and marker.player == border_color:
                continue

            # This space is part of the region.
            region.append(current)

            # Explore neighbors using territory adjacency (Von Neumann on
            # square boards, hex adjacency on hex boards).
            neighbors = BoardManager._get_territory_neighbors(
                current,
                board.type,
            )
            for neighbor in neighbors:
                if not BoardManager.is_valid_position(
                    neighbor,
                    board.type,
                    board.size,
                ):
                    continue
                n_key = neighbor.to_key()
                if n_key not in local_visited:
                    queue.append(neighbor)

        return region

    @staticmethod
    def _explore_region_without_marker_border(
        start: Position,
        board: BoardState,
        visited: set,
    ) -> list[Position]:
        """
        Flood-fill to find a region where only collapsed spaces and edges act
        as borders (markers do not terminate the fill).

        This mirrors TS BoardManager.exploreRegionWithoutMarkerBorder.
        """
        region: list[Position] = []
        queue: list[Position] = [start]
        local_visited: set = set()

        while queue:
            current = queue.pop(0)
            current_key = current.to_key()
            if current_key in local_visited:
                continue
            local_visited.add(current_key)
            visited.add(current_key)

            # Borders are only collapsed spaces; they are not part of the
            # region.
            if BoardManager.is_collapsed_space(current, board):
                continue

            region.append(current)

            neighbors = BoardManager._get_territory_neighbors(
                current,
                board.type,
            )
            for neighbor in neighbors:
                if not BoardManager.is_valid_position(
                    neighbor,
                    board.type,
                    board.size,
                ):
                    continue
                n_key = neighbor.to_key()
                if n_key not in local_visited:
                    queue.append(neighbor)

        return region

    @staticmethod
    def _is_region_bordered_by_collapsed_only(
        region_spaces: list[Position],
        board: BoardState,
    ) -> bool:
        """
        Check that a region is bordered only by collapsed spaces and edges,
        with no markers or open/stacked spaces on its perimeter.

        Mirrors TS BoardManager.isRegionBorderedByCollapsedOnly.
        """
        region_keys = {p.to_key() for p in region_spaces}

        for space in region_spaces:
            neighbors = BoardManager._get_territory_neighbors(
                space,
                board.type,
            )
            for neighbor in neighbors:
                n_key = neighbor.to_key()

                # Neighbor inside region is fine.
                if n_key in region_keys:
                    continue

                # Board edge is an acceptable border.
                if not BoardManager.is_valid_position(
                    neighbor,
                    board.type,
                    board.size,
                ):
                    continue

                # Collapsed space is an acceptable border.
                if BoardManager.is_collapsed_space(neighbor, board):
                    continue

                # If neighbor has a marker, region is NOT bordered by
                # collapsed-only.
                if BoardManager.get_marker(neighbor, board) is not None:
                    return False

                # Empty or stacked neighbor on the perimeter invalidates
                # collapsed-only status.
                return False

        return True

    @staticmethod
    def _get_represented_players(
        region_spaces: list[Position],
        board: BoardState,
    ) -> set:
        """Get all players represented in a region by their ring stacks."""
        represented = set()
        for space in region_spaces:
            stack = BoardManager.get_stack(space, board)
            if stack:
                represented.add(stack.controlling_player)
        return represented

    @staticmethod
    def get_border_marker_positions(
        spaces: list[Position],
        board: BoardState,
    ) -> list[Position]:
        """
        Get the border markers that collapse when a disconnected region is
        processed (RR-CANON-R145 step 2).

        Mirrors TS ``getBorderMarkerPositionsForRegion`` in
        src/shared/engine/territoryBorders.ts: only markers adjacent to the
        region under the board's territory adjacency (Von Neumann on square
        boards, hex adjacency on hex8 and hexagonal). Regions are maximal
        components of cells that are neither collapsed nor border-colour (B)
        markers, so every such marker is a B marker on the region's border.
        Markers that only touch the border diagonally, markers further along
        a chain, and markers of other colours are not collapsed.

        (Before Dec 2026 this flood-filled from these seeds across every
        Moore-adjacent marker of any colour on square and hex8 boards.)
        """
        region_keys = {p.to_key() for p in spaces}

        border_markers: dict[str, Position] = {}
        for space in spaces:
            neighbors = BoardManager._get_territory_neighbors(
                space,
                board.type,
            )
            for neighbor in neighbors:
                n_key = neighbor.to_key()
                if n_key in region_keys or n_key in border_markers:
                    continue
                if BoardManager.get_marker(neighbor, board) is not None:
                    border_markers[n_key] = neighbor

        return list(border_markers.values())

    @staticmethod
    def _get_territory_neighbors(
        pos: Position, board_type: BoardType
    ) -> list[Position]:
        if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
            # Dec 28, 2025: Fixed hex directions to match TypeScript.
            # Old directions caused 98% ANM parity failures (HEX-PARITY-02).
            # These are the correct cube coordinate directions (x+y+z=0):
            #   East:      (+1,  0, -1)
            #   Southeast: (+1, -1,  0)
            #   Southwest: ( 0, -1, +1)
            #   West:      (-1,  0, +1)
            #   Northwest: (-1, +1,  0)
            #   Northeast: ( 0, +1, -1)
            directions = [
                (1, 0, -1),   # East
                (1, -1, 0),   # Southeast
                (0, -1, 1),   # Southwest
                (-1, 0, 1),   # West
                (-1, 1, 0),   # Northwest
                (0, 1, -1),   # Northeast
            ]
            return [
                Position(
                    x=pos.x + dx,
                    y=pos.y + dy,
                    z=(pos.z + dz) if pos.z is not None else None
                )
                for dx, dy, dz in directions
            ]
        else:
            # Von Neumann (4-direction)
            return [
                Position(x=pos.x+1, y=pos.y),
                Position(x=pos.x-1, y=pos.y),
                Position(x=pos.x, y=pos.y+1),
                Position(x=pos.x, y=pos.y-1)
            ]

    @staticmethod
    def _get_line_directions(
        board_type: BoardType,
    ) -> list[tuple[int, int, int | None]]:
        """
        Canonical line directions for line detection.

        Mirrors src/shared/engine/lineDetection.getLineDirections and the
        server BoardManager.getLineDirections helpers:
        - Square boards: E, SE, S, NE
        - Hex boards: three axial directions (E, NE, NW in cube coords)
        """
        if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
            return [
                (1, 0, -1),   # East
                (1, -1, 0),   # Northeast
                (0, -1, 1),   # Northwest
            ]
        else:
            return [
                (1, 0, None),   # East
                (1, 1, None),   # Southeast
                (0, 1, None),   # South
                (1, -1, None),  # Northeast
            ]

    @staticmethod
    def _find_line_in_direction(
        start: Position,
        direction: tuple[int, int, int | None],
        player: int,
        board: BoardState,
    ) -> list[Position]:
        """
        Find consecutive markers in a given direction for a player.

        Mirrors shared lineDetection.findLineInDirection semantics:
        - Lines are formed by MARKERS, not stacks.
        - Collapsed spaces and stacks break lines.
        - Expands in both forward and backward directions.
        """
        line: list[Position] = [start]

        # Forward
        current = start
        while True:
            next_pos = BoardManager._add_direction(current, direction, 1)
            if not BoardManager.is_valid_position(next_pos, board.type, board.size):
                break
            if BoardManager.is_collapsed_space(next_pos, board):
                break
            if BoardManager.get_stack(next_pos, board):
                break

            marker = BoardManager.get_marker(next_pos, board)
            if marker is None or marker.player != player:
                break

            line.append(next_pos)
            current = next_pos

        # Backward
        current = start
        while True:
            prev_pos = BoardManager._add_direction(current, direction, -1)
            if not BoardManager.is_valid_position(prev_pos, board.type, board.size):
                break
            if BoardManager.is_collapsed_space(prev_pos, board):
                break
            if BoardManager.get_stack(prev_pos, board):
                break

            marker = BoardManager.get_marker(prev_pos, board)
            if marker is None or marker.player != player:
                break

            line.insert(0, prev_pos)
            current = prev_pos

        return line

    @staticmethod
    def _get_all_directions(
        board_type: BoardType
    ) -> list[tuple[int, int, int | None]]:
        if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
            return [
                (1, 0, -1), (0, 1, -1), (-1, 1, 0),
                (-1, 0, 1), (0, -1, 1), (1, -1, 0)
            ]
        else:
            # Moore neighborhood for square boards
            dirs = []
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    dirs.append((dx, dy, None))
            return dirs

    @staticmethod
    def _add_direction(
        pos: Position,
        direction: tuple[int, int, int | None],
        scale: int = 1
    ) -> Position:
        return Position(
            x=pos.x + direction[0] * scale,
            y=pos.y + direction[1] * scale,
            z=(pos.z + direction[2] * scale) if (
                pos.z is not None and direction[2] is not None
            ) else None
        )

    @staticmethod
    def set_collapsed_space(
        position: Position, player_number: int, board: BoardState
    ) -> None:
        pos_key = position.to_key()
        board.collapsed_spaces[pos_key] = player_number
        # Remove any marker at this position (try multiple key formats for hex)
        for key in _get_position_keys_for_lookup(position, board.type):
            if key in board.markers:
                del board.markers[key]
                break

    @staticmethod
    def remove_stack(position: Position, board: BoardState) -> None:
        # Try multiple key formats for hex boards
        for pos_key in _get_position_keys_for_lookup(position, board.type):
            if pos_key in board.stacks:
                del board.stacks[pos_key]
                break

    @staticmethod
    def set_stack(position: Position, stack: RingStack, board: BoardState) -> None:
        pos_key = position.to_key()
        board.stacks[pos_key] = stack

    @staticmethod
    def compute_progress_snapshot(game_state: GameState) -> ProgressSnapshot:
        """
        Compute the canonical S-invariant snapshot for a given GameState.
        S = M + C + E
        """
        markers = len(game_state.board.markers)
        collapsed = len(game_state.board.collapsed_spaces)

        # Calculate total eliminated rings
        eliminated_from_board = sum(game_state.board.eliminated_rings.values())
        eliminated = max(
            game_state.total_rings_eliminated, eliminated_from_board
        )

        S = markers + collapsed + eliminated

        return ProgressSnapshot(
            markers=markers,
            collapsed=collapsed,
            eliminated=eliminated,
            S=S
        )
