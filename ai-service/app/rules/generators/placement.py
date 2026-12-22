"""Legal placements under RR-CANON-R081 and RR-CANON-R082."""

from __future__ import annotations

from functools import lru_cache

from app.board_manager import BoardManager, _get_position_keys_for_lookup
from app.models import BoardType, GameState, Move, Position
from app.rules.interfaces import Generator

_GAME_ENGINE = None


@lru_cache(maxsize=2048)
def _short_paths_square(
    board_type: BoardType, size: int, ox: int, oy: int
) -> tuple[tuple[str, ...], ...]:
    """Immutable geometry for the first three steps on square boards (plain keys)."""
    origin = Position(x=ox, y=oy)
    rays: list[tuple[str, ...]] = []
    for direction in BoardManager._get_all_directions(board_type):
        ray: list[str] = []
        for distance in range(1, 4):
            cell = BoardManager._add_direction(origin, direction, distance)
            if not BoardManager.is_valid_position(cell, board_type, size):
                break
            ray.append(f"{cell.x},{cell.y}")
        if ray:
            rays.append(tuple(ray))
    return tuple(rays)


@lru_cache(maxsize=2048)
def _short_paths_hex(
    board_type: BoardType, size: int, ox: int, oy: int, oz: int
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Immutable geometry for the first three steps on hex boards ((key3d, key2d))."""
    origin = Position(x=ox, y=oy, z=oz)
    rays: list[tuple[tuple[str, str], ...]] = []
    for direction in BoardManager._get_all_directions(board_type):
        ray: list[tuple[str, str]] = []
        for distance in range(1, 4):
            cell = BoardManager._add_direction(origin, direction, distance)
            if not BoardManager.is_valid_position(cell, board_type, size):
                break
            cz = cell.z if cell.z is not None else -cell.x - cell.y
            ray.append((f"{cell.x},{cell.y},{cz}", f"{cell.x},{cell.y}"))
        if ray:
            rays.append(tuple(ray))
    return tuple(rays)


@lru_cache(maxsize=1024)
def _short_paths(board_type: BoardType, size: int, origin: Position) -> tuple:
    """Immutable geometry for the first three steps from a placement cell."""
    rays = []
    for direction in BoardManager._get_all_directions(board_type):
        ray = []
        for distance in range(1, 4):
            cell = BoardManager._add_direction(origin, direction, distance)
            if not BoardManager.is_valid_position(cell, board_type, size):
                break
            # The board adapter also recognizes the x,y spelling on hex.
            ray.append(tuple(_get_position_keys_for_lookup(cell, board_type)))
        if ray:
            rays.append(tuple(ray))
    return tuple(rays)


def short_landing_height(board_type: BoardType, size: int, origin: Position, blocked: set[str]) -> int:
    """Prove a legal ordinary landing for each height up to the result.

    R090 permits a move exactly as far as the new stack is tall. Markers
    are traversable, stacks and collapsed cells are not. A failed proof
    must still try captures and taller stacks through the full generator.
    """
    best = 0
    if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
        oz = origin.z if origin.z is not None else -origin.x - origin.y
        for ray in _short_paths_hex(board_type, size, origin.x, origin.y, oz):
            if len(ray) <= best:
                continue
            for distance, (k3d, k2d) in enumerate(ray, 1):
                if k3d in blocked or k2d in blocked:
                    break
                if distance == 3:
                    return 3
                if distance > best:
                    best = distance
        return best

    for ray in _short_paths_square(board_type, size, origin.x, origin.y):
        if len(ray) <= best:
            continue
        for distance, key in enumerate(ray, 1):
            if key in blocked:
                break
            if distance == 3:
                return 3
            if distance > best:
                best = distance
    return best


class PlacementGenerator(Generator):
    """Use the same board geometry, supply and movement checks as live play."""

    def generate(
        self,
        state: GameState,
        player: int,
        *,
        limit: int | None = None,
    ) -> list[Move]:
        """Generate all legal placement moves for the player.

        Args:
            state: Current game state
            player: Player number to generate moves for
            limit: If provided, return at most this many moves

        Returns:
            List of legal Move objects for placements
        """
        # Lazy cached import avoids a cycle while eliminating per-call import overhead.
        global _GAME_ENGINE
        if _GAME_ENGINE is None:
            from app.game_engine import GameEngine
            _GAME_ENGINE = GameEngine

        return _GAME_ENGINE._get_ring_placement_moves(state, player, limit=limit)

    def has_any_placement(self, state: GameState, player: int) -> bool:
        """Check if player has any legal placement.

        Optimized early-return check.
        """
        return len(self.generate(state, player, limit=1)) > 0
