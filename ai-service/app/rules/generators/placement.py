"""Legal placements under RR-CANON-R081 and RR-CANON-R082."""

from __future__ import annotations

from functools import lru_cache

from app.board_manager import BoardManager, _get_position_keys_for_lookup
from app.models import BoardType, GameState, Move, Position
from app.rules.interfaces import Generator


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
    for ray in _short_paths(board_type, size, origin):
        if len(ray) <= best:
            continue
        for distance, keys in enumerate(ray, 1):
            if not blocked.isdisjoint(keys):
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
        # Lazy import avoids a cycle while the engine registers generators.
        from app.game_engine import GameEngine

        return GameEngine._get_ring_placement_moves(state, player, limit=limit)

    def has_any_placement(self, state: GameState, player: int) -> bool:
        """Check if player has any legal placement.

        Optimized early-return check.
        """
        return len(self.generate(state, player, limit=1)) > 0
