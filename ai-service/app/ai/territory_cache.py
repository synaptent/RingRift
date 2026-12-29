"""
Optimized territory detection with caching and pre-computed lookups.

This module provides faster region detection by:
1. Pre-computing neighbor relationships once per board type
2. Using numpy arrays for efficient set operations
3. Caching region computations with invalidation tracking
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..models import Position, Territory

if TYPE_CHECKING:
    from ..models import BoardState


class BoardGeometryCache:
    """
    Pre-computed geometry data for fast neighbor lookups.

    Created once per board type, reused across all operations.
    """
    _instances: dict[str, BoardGeometryCache] = {}

    def __init__(self, board_type: str, size: int):
        self.board_type = board_type
        self.size = size

        # Build position mappings
        self.position_to_idx: dict[str, int] = {}
        self.idx_to_position: list[str] = []
        self.positions: tuple[Position, ...] = ()
        self.num_positions = 0

        # Neighbor arrays (idx -> list of neighbor indices, -1 = invalid)
        self.neighbors: np.ndarray = None
        self.num_neighbors: np.ndarray = None  # Number of valid neighbors per position
        # Native Python tuples of valid neighbor indices (avoids NumPy scalar
        # boxing and -1 sentinel checks inside Python BFS inner loops).
        self.adjacency: tuple[tuple[int, ...], ...] = ()

        self._build_geometry()

    @classmethod
    def get(cls, board_type: str, size: int) -> BoardGeometryCache:
        """Get or create cached geometry for board type."""
        key = f"{board_type}_{size}"
        if key not in cls._instances:
            cls._instances[key] = cls(board_type, size)
        return cls._instances[key]

    def _build_geometry(self):
        """Build position mappings and neighbor arrays."""
        positions = []

        if self.board_type in ("hexagonal", "hex8"):
            # Hex size is bounding box = 2*radius + 1
            # HEX8: size=9 -> radius=4, HEXAGONAL: size=25 -> radius=12
            radius = (self.size - 1) // 2
            for x in range(-radius, radius + 1):
                for y in range(-radius, radius + 1):
                    z = -x - y
                    if abs(x) <= radius and abs(y) <= radius and abs(z) <= radius:
                        # Use "x,y,z" format to match how board.stacks/markers store hex positions
                        positions.append(f"{x},{y},{z}")
        else:
            # Square board
            board_size = {"square8": 8, "square10": 10}.get(self.board_type, 19)
            for y in range(board_size):
                for x in range(board_size):
                    positions.append(f"{x},{y}")

        self.idx_to_position = positions
        self.position_to_idx = {pos: idx for idx, pos in enumerate(positions)}
        self.num_positions = len(positions)

        # Build neighbor arrays for territory adjacency.
        # Canonical rules (and TS BOARD_CONFIGS) use:
        # - hexagonal/hex8: 6-direction hex adjacency in cube coords (x,y,z)
        # - square8/square10/square19: von Neumann (4-direction) adjacency
        if self.board_type in ("hexagonal", "hex8"):
            # 6 hex directions in cube coordinates, mirroring TS getNeighbors
            directions_3d = [
                (1, 0, -1),
                (1, -1, 0),
                (0, -1, 1),
                (-1, 0, 1),
                (-1, 1, 0),
                (0, 1, -1),
            ]
            max_neighbors = 6
        else:
            # 4-direction von Neumann adjacency for square boards
            directions_3d = [
                (-1, 0, None),
                (1, 0, None),
                (0, -1, None),
                (0, 1, None),
            ]
            max_neighbors = 4

        self.neighbors = np.full((self.num_positions, max_neighbors), -1, dtype=np.int32)
        self.num_neighbors = np.zeros(self.num_positions, dtype=np.int8)
        parsed_positions: list[Position] = []
        adjacency_rows: list[tuple[int, ...]] = []

        for pos_key, idx in self.position_to_idx.items():
            parts = pos_key.split(",")
            x, y = int(parts[0]), int(parts[1])
            has_z = len(parts) > 2
            z = int(parts[2]) if has_z else 0
            parsed_positions.append(Position(x=x, y=y, z=z if has_z else None))

            neighbor_count = 0
            valid_neighbors: list[int] = []
            for dx, dy, dz in directions_3d:
                nx = x + dx
                ny = y + dy
                # For square boards dz is None and we emit "x,y"; for hex we
                # emit full "x,y,z" to match the keys above.
                if dz is None:
                    neighbor_key = f"{nx},{ny}"
                else:
                    nz = z + dz
                    neighbor_key = f"{nx},{ny},{nz}"

                neighbor_idx = self.position_to_idx.get(neighbor_key)
                if neighbor_idx is not None:
                    self.neighbors[idx, neighbor_count] = neighbor_idx
                    valid_neighbors.append(neighbor_idx)
                    neighbor_count += 1

            self.num_neighbors[idx] = neighbor_count
            adjacency_rows.append(tuple(valid_neighbors))

        self.positions = tuple(parsed_positions)
        self.adjacency = tuple(adjacency_rows)


@dataclass
class RegionCache:
    """
    Cached territory region data with invalidation tracking.
    """
    # Keep immutable cell indices. The actor may change the returned Territory.
    key: tuple | None = None
    regions: tuple[tuple[frozenset[int], int], ...] = ()


_THREAD_CACHE = threading.local()


def thread_region_cache() -> RegionCache:
    """The calling thread's RegionCache (its two fields are not written atomically)."""
    cache = getattr(_THREAD_CACHE, "regions", None)
    if cache is None:
        cache = _THREAD_CACHE.regions = RegionCache()
    return cache


def _normalize_key_for_hex(key: str, board_type: str) -> str:
    """
    Normalize a position key to match geometry cache format.

    For hexagonal boards, board.markers/stacks may use "x,y" keys (when Position.z is None)
    but the geometry cache uses "x,y,z" keys. This function converts "x,y" -> "x,y,z"
    where z = -x - y for cube coordinates.
    """
    if board_type not in ("hexagonal", "hex8"):
        return key

    parts = key.split(",")
    if len(parts) == 2:
        # Convert "x,y" to "x,y,z" for hex boards
        x, y = int(parts[0]), int(parts[1])
        z = -x - y
        return f"{x},{y},{z}"
    return key


def find_disconnected_regions_fast(
    board: BoardState,
    player_number: int,
    cache: RegionCache | None = None,
) -> list[Territory]:
    """
    Fast territory region detection using pre-computed geometry.

    Args:
        board: Current board state
        player_number: Player requesting (for API compatibility)
        cache: Optional cache for repeated calls

    Returns:
        List of disconnected Territory objects
    """

    # Get geometry cache
    board_type_str = board.type.value if hasattr(board.type, 'value') else str(board.type)
    geo = BoardGeometryCache.get(board_type_str, board.size)

    # FIXED per RR-CANON-R142: ActiveColors includes ALL rings on board, not just controlling players
    # A player has rings on board if they control stacks OR have buried rings in stacks
    active_colors = set()
    for stack in board.stacks.values():
        # Add all players who have ANY ring in this stack (controlling or buried)
        for ring_owner in stack.rings:
            active_colors.add(ring_owner)

    # If no rings on board at all, no territory processing possible
    if not active_colors:
        return []

    # Note: We do NOT early-exit if len(active_colors) <= 1
    # Even with 1 player's rings on board, empty disconnected regions CAN be processed
    # because RegionColors = {} is always a strict subset of non-empty ActiveColors.

    if cache is not None:
        # Only the top ring of each stack affects RegionColors. All owners
        # (including buried rings) affect ActiveColors. Never key by cells alone.
        cache_key = (
            board_type_str, board.size, frozenset(active_colors),
            frozenset((k, m.player) for k, m in board.markers.items()),
            frozenset(board.collapsed_spaces),
            frozenset((k, s.controlling_player) for k, s in board.stacks.items()),
        )
        if cache_key == cache.key:
            return [_create_territory(geo, cells, owner) for cells, owner in cache.regions]

    # Distinct sets of cells, preserving first discovery order (R144).
    regions: dict[frozenset[int], int] = {}

    num_positions = geo.num_positions
    pos_to_idx = geo.position_to_idx
    adjacency = geo.adjacency
    is_hex = board_type_str in ("hexagonal", "hex8")

    # Map active player colors to bitmasks for O(1) subset checks inside BFS.
    players_ordered = list(active_colors)
    color_bits = {player: 1 << bit for bit, player in enumerate(players_ordered)}
    active_mask = (1 << len(players_ordered)) - 1

    # Group markers by player color while resolving cell indices once.
    markers_by_color: dict[int, list[int]] = {}
    for key, marker in board.markers.items():
        norm_key = _normalize_key_for_hex(key, board_type_str) if is_hex else key
        idx = pos_to_idx.get(norm_key)
        color = marker.player
        bucket = markers_by_color.get(color)
        if bucket is None:
            bucket = []
            markers_by_color[color] = bucket
        if idx is not None:
            bucket.append(idx)

    # Pre-mark collapsed cells in a reusable bytearray template (fast C memcpy per pass).
    base_visited = bytearray(num_positions)
    for key in board.collapsed_spaces:
        norm_key = _normalize_key_for_hex(key, board_type_str) if is_hex else key
        idx = pos_to_idx.get(norm_key)
        if idx is not None:
            base_visited[idx] = 1

    # Store stack controlling-player bitmask per cell (0 if empty).
    stack_bits = [0] * num_positions
    for key, stack in board.stacks.items():
        norm_key = _normalize_key_for_hex(key, board_type_str) if is_hex else key
        idx = pos_to_idx.get(norm_key)
        if idx is not None:
            stack_bits[idx] = color_bits.get(stack.controlling_player, 0)

    # Find regions for each border color in deterministic ascending player order.
    for border_color in sorted(markers_by_color):
        border_indices = markers_by_color[border_color]
        visited = bytearray(base_visited)
        for b_idx in border_indices:
            visited[b_idx] = 1

        for start_idx in range(num_positions):
            if visited[start_idx]:
                continue
            visited[start_idx] = 1
            queue = [start_idx]
            region: list[int] = []
            represented = 0
            while queue:
                cell = queue.pop()
                region.append(cell)
                sb = stack_bits[cell]
                if sb:
                    represented |= sb
                for neighbor_idx in adjacency[cell]:
                    if not visited[neighbor_idx]:
                        visited[neighbor_idx] = 1
                        queue.append(neighbor_idx)

            if represented != active_mask:
                regions[frozenset(region)] = border_color

    # Find regions without marker borders (flood stops only at collapsed spaces/edges).
    visited = bytearray(base_visited)
    for start_idx in range(num_positions):
        if visited[start_idx]:
            continue
        visited[start_idx] = 1
        queue = [start_idx]
        region = []
        represented = 0
        while queue:
            cell = queue.pop()
            region.append(cell)
            sb = stack_bits[cell]
            if sb:
                represented |= sb
            for neighbor_idx in adjacency[cell]:
                if not visited[neighbor_idx]:
                    visited[neighbor_idx] = 1
                    queue.append(neighbor_idx)

        if represented != active_mask:
            # Sole represented controller owns collapsed-only region; 0 if empty or multicolor.
            if represented and not (represented & (represented - 1)):
                owner = players_ordered[represented.bit_length() - 1]
            else:
                owner = 0
            regions[frozenset(region)] = owner

    if cache is not None:
        cache.regions = tuple(regions.items())
        cache.key = cache_key
    return [_create_territory(geo, cells, owner) for cells, owner in regions.items()]


def _find_regions_with_border_color_fast(
    geo: BoardGeometryCache,
    marker_at: dict[int, int],  # idx -> player
    collapsed: set[int],
    stack_at: dict[int, int],  # idx -> controlling player
    border_color: int,
    active_players: set[int],
) -> list[set[int]]:
    """Find regions where markers of border_color act as borders."""
    regions: list[set[int]] = []
    num_positions = geo.num_positions
    adjacency = geo.adjacency
    visited = bytearray(num_positions)

    for idx in collapsed:
        visited[idx] = 1
    for idx, color in marker_at.items():
        if color == border_color:
            visited[idx] = 1

    for start_idx in range(num_positions):
        if visited[start_idx]:
            continue
        visited[start_idx] = 1
        queue = [start_idx]
        region: set[int] = set()
        players_in_region: set[int] = set()
        while queue:
            cell = queue.pop()
            region.add(cell)
            owner = stack_at.get(cell)
            if owner is not None:
                players_in_region.add(owner)
            for neighbor_idx in adjacency[cell]:
                if not visited[neighbor_idx]:
                    visited[neighbor_idx] = 1
                    queue.append(neighbor_idx)

        if players_in_region < active_players:
            regions.append(region)

    return regions


def _find_regions_without_marker_border_fast(
    geo: BoardGeometryCache,
    marker_at: dict[int, int],
    collapsed: set[int],
    stack_at: dict[int, int],
    active_players: set[int],
) -> list[set[int]]:
    """Find regions bounded only by collapsed spaces and edges."""
    regions: list[set[int]] = []
    num_positions = geo.num_positions
    adjacency = geo.adjacency
    visited = bytearray(num_positions)
    for idx in collapsed:
        visited[idx] = 1

    for start_idx in range(num_positions):
        if visited[start_idx]:
            continue
        visited[start_idx] = 1
        queue = [start_idx]
        region: set[int] = set()
        players_in_region: set[int] = set()
        while queue:
            cell = queue.pop()
            region.add(cell)
            owner = stack_at.get(cell)
            if owner is not None:
                players_in_region.add(owner)
            for neighbor_idx in adjacency[cell]:
                if not visited[neighbor_idx]:
                    visited[neighbor_idx] = 1
                    queue.append(neighbor_idx)

        if players_in_region < active_players:
            regions.append(region)

    return regions


def _create_territory(
    geo: BoardGeometryCache,
    region_indices: frozenset[int],
    owner: int,
) -> Territory:
    """Create a Territory object from region indices using cached frozen Positions."""
    positions = geo.positions
    return Territory(
        spaces=[positions[idx] for idx in region_indices],
        controllingPlayer=owner,  # Generator supplies the actor for unowned regions.
        isDisconnected=True,
    )
