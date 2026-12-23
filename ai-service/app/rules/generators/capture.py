"""Capture move generator.

This module implements capture move enumeration, extracted from
GameEngine._get_capture_moves to establish SSoT.

Canonical Spec References:
- RR-CANON-R076: Interactive decision moves only
- RR-CANON-R095: Overtaking capture initiation
- RR-CANON-R096: Chain capture continuation

Architecture Note (2025-12):
    This generator wraps rules.capture_chain.enumerate_capture_moves_py,
    which mirrors TS CaptureAggregate.enumerateCaptureMoves. It handles
    both initial captures (from any controlled stack) and chain capture
    continuations (from the chain's current position).
"""

from __future__ import annotations

from app.models import BoardType, GameState, Move
from app.rules.capture_chain import enumerate_capture_moves_py
from app.rules.interfaces import Generator

_DEFAULT_ENUMERATE_CAPTURES = enumerate_capture_moves_py


class CaptureGenerator(Generator):
    """Generator for capture moves.

    Enumerates legal overtaking capture moves for a player.

    Per RR-CANON-R076, this returns only interactive decision moves:
    - OVERTAKING_CAPTURE moves for initial captures from any controlled stack
    - CONTINUE_CAPTURE_SEGMENT moves during chain capture phase

    During CHAIN_CAPTURE phase (chain_capture_state set), enumerate only
    from the chain's current position. During MOVEMENT phase, enumerate
    from ALL controlled stacks.
    """

    def generate(
        self,
        state: GameState,
        player: int,
        *,
        limit: int | None = None,
    ) -> list[Move]:
        """Generate all legal capture moves for the player.

        Args:
            state: Current game state
            player: Player number to generate moves for
            limit: If provided, return at most this many moves (early-return optimization)

        Returns:
            List of legal Move objects for captures
        """
        move_number = len(state.move_history) + 1

        if state.chain_capture_state:
            # Chain capture in progress - enumerate only from the chain position
            moves = self._enumerate_chain_continuations(state, player, move_number)
            if limit is not None and len(moves) > limit:
                return moves[:limit]
            return moves
        return self._enumerate_initial_captures(state, player, move_number, limit)

    def _enumerate_chain_continuations(
        self,
        state: GameState,
        player: int,
        move_number: int,
    ) -> list[Move]:
        """Enumerate chain capture continuation moves.

        Per RR-CANON-R096: During chain capture, only the attacker at the
        chain's current position may continue capturing. visited_positions
        tracks "from" positions (where attacker jumped FROM), not landing
        positions - enabling "bouncing" patterns.
        """
        attacker_pos = state.chain_capture_state.current_position
        return enumerate_capture_moves_py(
            state,
            player,
            attacker_pos,
            move_number=move_number,
            kind="continuation",
        )

    def _enumerate_initial_captures(
        self,
        state: GameState,
        player: int,
        move_number: int,
        limit: int | None,
    ) -> list[Move]:
        """Enumerate initial capture moves from all controlled stacks.

        Per RR-CANON-R095: During movement phase, captures may initiate
        from any stack controlled by the player. When must_move_from_stack_key
        is set (after place_ring), only captures from that stack are valid.
        """
        moves: list[Move] = []
        board = state.board
        stacks = board.stacks
        if not stacks:
            return moves

        must_move_key = state.must_move_from_stack_key
        use_fast_prefilter = enumerate_capture_moves_py is _DEFAULT_ENUMERATE_CAPTURES

        # Capturing requires at least two stacks (attacker + distinct target)
        if use_fast_prefilter and len(stacks) < 2:
            return moves

        # O(1) direct lookup when must_move_key matches dict key
        if must_move_key is not None:
            direct = stacks.get(must_move_key)
            if direct is not None:
                if direct.controlling_player != player or direct.stack_height <= 0:
                    return moves
                candidate_stacks = (direct,)
            else:
                candidate_stacks = tuple(
                    s
                    for s in stacks.values()
                    if s.controlling_player == player
                    and s.stack_height > 0
                    and s.position.to_key() == must_move_key
                )
                if not candidate_stacks:
                    return moves
        else:
            candidate_stacks = None

        if use_fast_prefilter:
            is_hex = board.type in (BoardType.HEXAGONAL, BoardType.HEX8)
            iter_stacks = candidate_stacks if candidate_stacks is not None else stacks.values()

            if is_hex:
                all_targets_3d = [
                    (
                        s.position.x,
                        s.position.y,
                        s.position.z if s.position.z is not None else -s.position.x - s.position.y,
                        s.cap_height,
                    )
                    for s in stacks.values()
                    if s.stack_height > 0
                ]
                if len(all_targets_3d) < 2:
                    return moves
                for stack in iter_stacks:
                    if stack.controlling_player != player or stack.stack_height <= 0:
                        continue
                    pos = stack.position
                    fx = pos.x
                    fy = pos.y
                    fz = pos.z if pos.z is not None else -fx - fy
                    my_cap = stack.cap_height
                    # Sound collinearity + cap-height pre-filter (RR-CANON-R101)
                    has_candidate = False
                    for tx, ty, tz, tcap in all_targets_3d:
                        if tcap > my_cap:
                            continue
                        dx = tx - fx
                        dy = ty - fy
                        dz = tz - fz
                        if (dx == 0 or dy == 0 or dz == 0) and (dx != 0 or dy != 0 or dz != 0):
                            has_candidate = True
                            break
                    if not has_candidate:
                        continue
                    stack_captures = enumerate_capture_moves_py(
                        state,
                        player,
                        pos,
                        move_number=move_number,
                        kind="initial",
                    )
                    if stack_captures:
                        moves.extend(stack_captures)
                        if limit is not None and len(moves) >= limit:
                            return moves[:limit]
            else:
                all_targets_2d = [
                    (s.position.x, s.position.y, s.cap_height)
                    for s in stacks.values()
                    if s.stack_height > 0
                ]
                if len(all_targets_2d) < 2:
                    return moves
                for stack in iter_stacks:
                    if stack.controlling_player != player or stack.stack_height <= 0:
                        continue
                    pos = stack.position
                    fx = pos.x
                    fy = pos.y
                    my_cap = stack.cap_height
                    # Sound collinearity + cap-height pre-filter (RR-CANON-R101)
                    has_candidate = False
                    for tx, ty, tcap in all_targets_2d:
                        if tcap > my_cap:
                            continue
                        dx = tx - fx
                        dy = ty - fy
                        if (dx != 0 or dy != 0) and (
                            dx == 0 or dy == 0 or dx == dy or dx == -dy
                        ):
                            has_candidate = True
                            break
                    if not has_candidate:
                        continue
                    stack_captures = enumerate_capture_moves_py(
                        state,
                        player,
                        pos,
                        move_number=move_number,
                        kind="initial",
                    )
                    if stack_captures:
                        moves.extend(stack_captures)
                        if limit is not None and len(moves) >= limit:
                            return moves[:limit]
            if limit is not None and len(moves) > limit:
                return moves[:limit]
            return moves

        # Fallback path when enumerate_capture_moves_py is monkeypatched
        iter_stacks = candidate_stacks if candidate_stacks is not None else stacks.values()
        for stack in iter_stacks:
            if stack.controlling_player != player or stack.stack_height <= 0:
                continue
            stack_captures = enumerate_capture_moves_py(
                state,
                player,
                stack.position,
                move_number=move_number,
                kind="initial",
            )
            moves.extend(stack_captures)
            if limit is not None and len(moves) >= limit:
                return moves[:limit]

        if limit is not None and len(moves) > limit:
            return moves[:limit]
        return moves

    def has_any_capture(self, state: GameState, player: int) -> bool:
        """Check if player has any legal capture move.

        Optimized early-return check - returns True immediately upon
        finding the first valid capture.
        """
        return len(self.generate(state, player, limit=1)) > 0
