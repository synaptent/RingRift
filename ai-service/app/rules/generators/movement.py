"""Movement move generator.

This module implements non-capture movement enumeration, extracted from
GameEngine._get_movement_moves to establish SSoT.

Canonical Spec References:
- RR-CANON-R076: Interactive decision moves only
- RR-CANON-R085: Stack movement rules
- RR-CANON-R091/R092: Marker landing rules

Architecture Note (2025-12):
    This generator uses BoardManager for direction and position validation,
    mirroring TS MovementAggregate.enumerateMovementMoves. It enumerates
    MOVE_STACK moves for non-capture movements.
"""

from __future__ import annotations

from functools import lru_cache

from app.board_manager import BoardManager
from app.models import BoardType, GameState, Move, MoveType, Position
from app.rules.interfaces import Generator

_DEFAULT_GET_ALL_DIRECTIONS = BoardManager._get_all_directions
_DEFAULT_ADD_DIRECTION = BoardManager._add_direction
_DEFAULT_IS_VALID_POSITION = BoardManager.is_valid_position
_DEFAULT_IS_COLLAPSED_SPACE = BoardManager.is_collapsed_space


@lru_cache(maxsize=2048)
def _movement_rays_square(
    board_type: BoardType,
    size: int,
    fx: int,
    fy: int,
) -> tuple[tuple[tuple[str, Position], ...], ...]:
    """Precomputed in-bounds movement rays for square boards: (key, Position)."""
    origin = Position(x=fx, y=fy)
    rays: list[tuple[tuple[str, Position], ...]] = []
    for direction in _DEFAULT_GET_ALL_DIRECTIONS(board_type):
        ray: list[tuple[str, Position]] = []
        dist = 1
        while True:
            cell = _DEFAULT_ADD_DIRECTION(origin, direction, dist)
            if not _DEFAULT_IS_VALID_POSITION(cell, board_type, size):
                break
            ray.append((f"{cell.x},{cell.y}", cell))
            dist += 1
        if ray:
            rays.append(tuple(ray))
    return tuple(rays)


@lru_cache(maxsize=2048)
def _movement_rays_hex(
    board_type: BoardType,
    size: int,
    fx: int,
    fy: int,
    fz: int,
) -> tuple[tuple[tuple[str, str, Position], ...], ...]:
    """Precomputed in-bounds movement rays for hex boards: (key3d, key2d, Position)."""
    origin = Position(x=fx, y=fy, z=fz)
    rays: list[tuple[tuple[str, str, Position], ...]] = []
    for direction in _DEFAULT_GET_ALL_DIRECTIONS(board_type):
        ray: list[tuple[str, str, Position]] = []
        dist = 1
        while True:
            cell = _DEFAULT_ADD_DIRECTION(origin, direction, dist)
            if not _DEFAULT_IS_VALID_POSITION(cell, board_type, size):
                break
            cz = cell.z if cell.z is not None else -cell.x - cell.y
            ray.append((f"{cell.x},{cell.y},{cz}", f"{cell.x},{cell.y}", cell))
            dist += 1
        if ray:
            rays.append(tuple(ray))
    return tuple(rays)


class MovementGenerator(Generator):
    """Generator for non-capture movement moves.

    Enumerates legal MOVE_STACK moves for a player (non-capture movements).

    Per RR-CANON-R085: Stacks move in straight lines, minimum distance
    equals stack height. Cannot land on other stacks (that's capture).
    Can land on markers (own or opponent - marker removed, ring eliminated).
    """

    def _can_use_fast_rays(self) -> bool:
        """True when BoardManager hooks and _is_path_clear are unpatched."""
        return (
            BoardManager._get_all_directions is _DEFAULT_GET_ALL_DIRECTIONS
            and BoardManager._add_direction is _DEFAULT_ADD_DIRECTION
            and BoardManager.is_valid_position is _DEFAULT_IS_VALID_POSITION
            and BoardManager.is_collapsed_space is _DEFAULT_IS_COLLAPSED_SPACE
            and type(self)._is_path_clear is _ORIG_IS_PATH_CLEAR
            and "_is_path_clear" not in self.__dict__
        )

    def generate(
        self,
        state: GameState,
        player: int,
        *,
        limit: int | None = None,
        ignore_must_move_key: bool = False,
    ) -> list[Move]:
        """Generate all legal movement moves for the player.

        Args:
            state: Current game state
            player: Player number to generate moves for
            limit: If provided, return at most this many moves (early-return)
            ignore_must_move_key: If True, ignore must_move_from_stack_key
                constraint (used for FE eligibility checks)

        Returns:
            List of legal Move objects for movements
        """
        moves: list[Move] = []
        board = state.board
        stacks = board.stacks
        if not stacks:
            return moves

        # Per-turn must-move constraint: when a ring has been placed this
        # turn, only the updated stack may move or capture.
        must_move_key = None if ignore_must_move_key else state.must_move_from_stack_key
        move_number = len(state.move_history) + 1
        timestamp = state.last_move_at

        # Select candidate stacks (O(1) direct lookup when must_move_key matches dict key)
        if must_move_key is not None:
            direct = stacks.get(must_move_key)
            if direct is not None:
                if direct.controlling_player != player:
                    return moves
                candidate_stacks = (direct,)
            else:
                candidate_stacks = tuple(
                    s
                    for s in stacks.values()
                    if s.controlling_player == player and s.position.to_key() == must_move_key
                )
                if not candidate_stacks:
                    return moves
        else:
            candidate_stacks = None

        if self._can_use_fast_rays():
            board_type = board.type
            board_size = board.size
            collapsed = board.collapsed_spaces
            stacks_get = stacks.get
            move_cls = Move
            move_type = MoveType.MOVE_STACK
            is_hex = board_type in (BoardType.HEXAGONAL, BoardType.HEX8)
            iter_stacks = candidate_stacks if candidate_stacks is not None else stacks.values()

            if is_hex:
                for stack in iter_stacks:
                    if stack.controlling_player != player:
                        continue
                    from_pos = stack.position
                    min_distance = stack.stack_height if stack.stack_height > 1 else 1
                    fz = from_pos.z if from_pos.z is not None else -from_pos.x - from_pos.y
                    for ray in _movement_rays_hex(
                        board_type, board_size, from_pos.x, from_pos.y, fz
                    ):
                        if len(ray) < min_distance:
                            continue
                        for dist, (k3d, k2d, to_pos) in enumerate(ray, 1):
                            if k3d in collapsed or k2d in collapsed:
                                break
                            dest_stack = stacks_get(k3d)
                            if dest_stack is None:
                                dest_stack = stacks_get(k2d)
                            if dest_stack is not None and dest_stack.stack_height > 0:
                                break
                            if dist >= min_distance:
                                moves.append(
                                    move_cls(
                                        id="simulated",
                                        type=move_type,
                                        player=player,
                                        from_pos=from_pos,
                                        to=to_pos,
                                        timestamp=timestamp,
                                        thinkTime=0,
                                        moveNumber=move_number,
                                    )
                                )
                                if limit is not None and len(moves) >= limit:
                                    return moves
            else:
                for stack in iter_stacks:
                    if stack.controlling_player != player:
                        continue
                    from_pos = stack.position
                    min_distance = stack.stack_height if stack.stack_height > 1 else 1
                    for ray in _movement_rays_square(
                        board_type, board_size, from_pos.x, from_pos.y
                    ):
                        if len(ray) < min_distance:
                            continue
                        for dist, (to_key, to_pos) in enumerate(ray, 1):
                            if to_key in collapsed:
                                break
                            dest_stack = stacks_get(to_key)
                            if dest_stack is not None and dest_stack.stack_height > 0:
                                break
                            if dist >= min_distance:
                                moves.append(
                                    move_cls(
                                        id="simulated",
                                        type=move_type,
                                        player=player,
                                        from_pos=from_pos,
                                        to=to_pos,
                                        timestamp=timestamp,
                                        thinkTime=0,
                                        moveNumber=move_number,
                                    )
                                )
                                if limit is not None and len(moves) >= limit:
                                    return moves
            return moves

        # Fallback path when BoardManager hooks or _is_path_clear are patched/overridden
        directions = BoardManager._get_all_directions(board.type)
        iter_stacks = candidate_stacks if candidate_stacks is not None else stacks.values()

        for stack in iter_stacks:
            if stack.controlling_player != player:
                continue

            from_pos = stack.position
            min_distance = max(1, stack.stack_height)

            for direction in directions:
                distance = min_distance
                while True:
                    to_pos = BoardManager._add_direction(from_pos, direction, distance)

                    if not BoardManager.is_valid_position(to_pos, board.type, board.size):
                        break
                    if BoardManager.is_collapsed_space(to_pos, board):
                        break
                    if not self._is_path_clear(board, from_pos, to_pos):
                        break

                    to_key = to_pos.to_key()
                    dest_stack = stacks.get(to_key)

                    if dest_stack is None or dest_stack.stack_height == 0:
                        moves.append(
                            Move(
                                id="simulated",
                                type=MoveType.MOVE_STACK,
                                player=player,
                                from_pos=from_pos,
                                to=to_pos,
                                timestamp=timestamp,
                                thinkTime=0,
                                moveNumber=move_number,
                            )
                        )
                        if limit is not None and len(moves) >= limit:
                            return moves
                    else:
                        break

                    distance += 1

        return moves

    def _is_path_clear(self, board, from_pos, to_pos) -> bool:
        """Check if path between positions is clear of blocking obstacles.

        Returns True if no stacks or collapsed spaces block the path.
        The destination cell itself is not considered blocking.
        Supports both 2D square and 3D cube hex coordinates.
        """
        dx = to_pos.x - from_pos.x
        dy = to_pos.y - from_pos.y
        is_hex = (
            board.type in (BoardType.HEXAGONAL, BoardType.HEX8)
            or (from_pos.z is not None and to_pos.z is not None)
        )

        if is_hex:
            fz = from_pos.z if from_pos.z is not None else -from_pos.x - from_pos.y
            tz = to_pos.z if to_pos.z is not None else -to_pos.x - to_pos.y
            dz = tz - fz
            steps = max(abs(dx), abs(dy), abs(dz))
            if steps <= 1:
                return True
            step_x = dx // steps
            step_y = dy // steps
            step_z = dz // steps
            collapsed = board.collapsed_spaces
            stacks = board.stacks
            for i in range(1, steps):
                cx = from_pos.x + step_x * i
                cy = from_pos.y + step_y * i
                cz = fz + step_z * i
                k3d = f"{cx},{cy},{cz}"
                k2d = f"{cx},{cy}"
                if k3d in collapsed or k2d in collapsed:
                    return False
                stack = stacks.get(k3d) or stacks.get(k2d)
                if stack and stack.stack_height > 0:
                    return False
            return True

        steps = max(abs(dx), abs(dy))
        if steps <= 1:
            return True  # Adjacent cells, no path to check

        step_x = dx // steps if steps > 0 else 0
        step_y = dy // steps if steps > 0 else 0
        collapsed = board.collapsed_spaces
        stacks = board.stacks

        for i in range(1, steps):
            check_key = f"{from_pos.x + step_x * i},{from_pos.y + step_y * i}"
            if check_key in collapsed:
                return False
            stack = stacks.get(check_key)
            if stack and stack.stack_height > 0:
                return False

        return True

    def has_any_movement(self, state: GameState, player: int) -> bool:
        """Check if player has any legal movement move.

        Optimized early-return check.
        """
        return len(self.generate(state, player, limit=1)) > 0


_ORIG_IS_PATH_CLEAR = MovementGenerator._is_path_clear
