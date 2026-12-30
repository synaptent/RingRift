"""Territory processing mutator - applies territory claim and elimination moves.

This module implements territory processing logic, extracted from the legacy
GameEngine to enable GameEngine deprecation (Phase 3i consolidation).

Canonical Spec References:
- RR-CANON-R145: Territory self-elimination prerequisite
- RR-CANON-R100: Forced elimination when no moves
- RR-CANON-R113/R114: Recovery buried ring extraction

Architecture Note (2025-12):
    This mutator is now SELF-CONTAINED and does not delegate to GameEngine.
    It mirrors the TS TerritoryAggregate and territoryProcessing semantics.
"""

from app.board_manager import BoardManager
from app.core.zobrist import ZobristHash
from app.models import GameState, Move, MoveType
from app.rules import stack_payments
from app.rules.elimination import EliminationContext, is_stack_eligible_for_elimination
from app.rules.interfaces import Mutator
from app.rules.multiplier_scoring import has_several_owners, keeps_stack, one_owner_claims
from app.rules.turn_history import did_current_turn_include_recovery_slide

_ZOBRIST = ZobristHash()


class TerritoryMutator(Mutator):
    """Mutator for territory processing and elimination moves.

    Handles:
    - CHOOSE_TERRITORY_OPTION: Player choice on disconnected region
    - TERRITORY_CLAIM: Legacy territory claim move
    - SKIP_TERRITORY_PROCESSING / NO_TERRITORY_ACTION: Explicit no-op bookkeeping moves
    - ELIMINATE_RINGS_FROM_STACK: Ring elimination (line/territory/forced/recovery)
    - FORCED_ELIMINATION: Legacy alias for elimination
    """

    def apply(self, state: GameState, move: Move) -> None:
        """Apply territory or elimination moves.

        This mirrors TS territoryProcessing + TerritoryAggregate semantics:
        - Territory claim: collapse disconnected region + border markers
        - Skip / no-action: explicit no-op transition bookkeeping
        - Elimination: remove rings based on context (line/territory/forced/recovery)
        """
        if move.type in (
            MoveType.SKIP_TERRITORY_PROCESSING,
            MoveType.NO_TERRITORY_ACTION,
        ):
            state.last_move_at = move.timestamp
            return
        if move.type in (
            MoveType.ELIMINATE_RINGS_FROM_STACK,
            MoveType.FORCED_ELIMINATION,
        ):
            self._apply_forced_elimination(state, move)
        else:
            self._apply_territory_claim(state, move)

        state.last_move_at = move.timestamp

    def _apply_territory_claim(self, state: GameState, move: Move) -> None:
        """Apply territory claim move (TS-orchestrator-aligned).

        1) Identify the disconnected region associated with this move
        2) Verify region can be processed (self-elimination prerequisite)
        3) Eliminate all rings inside the region
        4) Collapse all spaces in region + border markers
        5) Update territory_spaces
        """
        board = state.board
        player = move.player

        # 1. Identify target region, preferring explicit decision geometry
        target_region = None
        move_key = move.to.to_key()

        # 1a. Prefer explicit disconnectedRegions geometry carried on the Move
        explicit_regions = list(getattr(move, "disconnected_regions", None) or [])
        if explicit_regions:
            for region in explicit_regions:
                if any(space.to_key() == move_key for space in region.spaces):
                    target_region = region
                    break
            if target_region is None:
                # Fall back to first region if no space matched
                target_region = explicit_regions[0]
        else:
            # 1b. Fallback: rediscover regions from the board state
            regions = BoardManager.find_disconnected_regions(board, player)
            for region in regions:
                if region.spaces and region.spaces[0].to_key() == move_key:
                    target_region = region
                    break

        if not target_region:
            raise ValueError(
                f"Cannot apply territory claim - no matching disconnected region "
                f"found for move at {move_key} by player {player}"
            )

        # 2. Check self-elimination prerequisite (RR-CANON-R145/R114)
        if not self._can_process_region(state, target_region, player):
            # TS treats non-processable regions as no-op
            return

        # 3. Gather border markers for territory elimination
        border_markers = BoardManager.get_border_marker_positions(
            target_region.spaces,
            board,
        )

        # 4. Eliminate all rings within the region
        zobrist = _ZOBRIST
        for pos in target_region.spaces:
            while True:
                stack = BoardManager.get_stack(pos, board)
                if not stack or stack.stack_height == 0:
                    break
                self._eliminate_top_ring_at(state, pos, credited_player=player)

        # 5 & 6. Collapse all spaces in region + border markers to moving player's colour
        # Guard against already-collapsed cells so Zobrist XOR and territory_spaces
        # never double-count or self-cancel.
        spaces_gained = 0
        for pos in (*target_region.spaces, *border_markers):
            key = pos.to_key()
            was_collapsed = key in board.collapsed_spaces
            marker = board.markers.get(key)
            if marker and state.zobrist_hash is not None:
                state.zobrist_hash ^= zobrist.get_marker_hash(key, marker.player)
            BoardManager.set_collapsed_space(pos, player, board)
            if not was_collapsed:
                spaces_gained += 1
                if state.zobrist_hash is not None:
                    state.zobrist_hash ^= zobrist.get_collapsed_hash(key)

        # 7. Update territory_spaces for the moving player
        if spaces_gained > 0:
            for ps in state.players:
                if ps.player_number == player:
                    ps.territory_spaces += spaces_gained
                    break

    def _apply_forced_elimination(self, state: GameState, move: Move) -> None:
        stack_payments.apply_stack_payment(state, move)
        if move.elimination_context == "line":
            state.pending_line_reward_elimination = False

    def _can_process_region(
        self,
        state: GameState,
        region,
        player_number: int,
    ) -> bool:
        """Self-elimination prerequisite for territory processing.

        Mirrors TS canProcessTerritoryRegion:
        - Normal context (RR-CANON-R145): Player must have eligible cap target outside region
        - Recovery context (RR-CANON-R114): Player must have eligible buried ring target
        """
        board = state.board
        region_keys = {p.to_key() for p in region.spaces}
        if one_owner_claims(state) and has_several_owners(board, region_keys):
            return False

        if self._did_turn_include_recovery_slide(state, player_number):
            # RR-CANON-R114: Recovery context - check for buried ring targets
            for stack in board.stacks.values():
                if stack.position.to_key() in region_keys:
                    continue
                eligibility = is_stack_eligible_for_elimination(
                    rings=stack.rings,
                    controlling_player=stack.controlling_player,
                    context=EliminationContext.RECOVERY,
                    player=player_number,
                )
                if eligibility.eligible:
                    return True
            return False

        # Normal territory context - check for controlled stacks outside region
        player_stacks = BoardManager.get_player_stacks(board, player_number)
        stacks_outside = [
            stack
            for stack in player_stacks
            if stack.position.to_key() not in region_keys
        ]

        needed = 2 if keeps_stack(state) else 1
        if len(stacks_outside) < needed:
            return False

        # RR-CANON-R145: Any controlled stack (including height-1) is eligible
        for stack in stacks_outside:
            eligibility = is_stack_eligible_for_elimination(
                rings=stack.rings,
                controlling_player=stack.controlling_player,
                context=EliminationContext.TERRITORY,
                player=player_number,
            )
            needed -= eligibility.eligible
            if needed == 0:
                return True

        return False

    def _did_turn_include_recovery_slide(
        self,
        state: GameState,
        player_number: int,
    ) -> bool:
        """Check if current turn includes a RECOVERY_SLIDE move.

        Used to determine whether territory processing should use
        recovery self-elimination context (RR-CANON-R114).
        """
        return did_current_turn_include_recovery_slide(state, player_number)

    _eliminate_top_ring_at = staticmethod(stack_payments.eliminate_top_ring_at)
    _extract_buried_ring_at = staticmethod(stack_payments.extract_buried_ring_at)
