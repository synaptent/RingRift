"""Territory processing move generator.

This module implements territory processing move enumeration, extracted from
GameEngine._get_territory_processing_moves to establish SSoT.

Canonical Spec References:
- RR-CANON-R076: Interactive decision moves only
- RR-CANON-R114: Recovery context territory self-elimination
- RR-CANON-R143: Self-elimination prerequisite (any player can process any region)
- RR-CANON-R145: Normal territory self-elimination

Architecture Note (2025-12):
    This generator uses BoardManager.find_disconnected_regions (SSoT) for
    territory detection and creates Move objects for:
    - CHOOSE_TERRITORY_OPTION: Decision to process a specific region
    - SKIP_TERRITORY_PROCESSING: Voluntary skip when regions exist
    - ELIMINATE_RINGS_FROM_STACK: Follow-up elimination after region processing
"""

from __future__ import annotations  # Enable Python 3.10+ type hints on 3.9

from app.board_manager import BoardManager
from app.models import GameState, Move, MoveType, Position, Territory
from app.rules.elimination import EliminationContext, get_rings_to_eliminate, is_stack_eligible_for_elimination
from app.rules.interfaces import Generator
from app.rules.multiplier_scoring import has_stacks_of_several_players, keeps_stack, one_players_stacks
from app.rules.turn_history import did_current_turn_include_recovery_slide

_DEFAULT_FIND_DISCONNECTED_REGIONS = BoardManager.find_disconnected_regions


class TerritoryGenerator(Generator):
    """Generator for territory processing moves.

    Enumerates canonical territory-processing **decision** moves.

    Mirrors TS getValidTerritoryProcessingDecisionMoves and
    getValidEliminationDecisionMoves while obeying R076:

    - When a territory region was just processed this turn, emit the
      mandatory ELIMINATE_RINGS_FROM_STACK follow-up moves first
    - When eligible regions exist, emit CHOOSE_TERRITORY_OPTION moves
    - Include SKIP_TERRITORY_PROCESSING when regions are available
    - Return empty list when no eligible regions (requires NO_TERRITORY_ACTION)
    """

    def generate(self, state: GameState, player: int) -> list[Move]:
        """Generate all legal territory processing moves for the player.

        Args:
            state: Current game state
            player: Player number to generate moves for

        Returns:
            List of legal Move objects for territory processing
        """
        # Check if we need to enumerate elimination moves first
        elimination_moves = self._check_pending_elimination(state, player)
        if elimination_moves is not None:
            return elimination_moves

        return self._enumerate_territory_decisions(state, player)

    def _check_pending_elimination(
        self,
        state: GameState,
        player: int,
    ) -> list[Move] | None:
        """Check if mandatory elimination is pending after region processing.

        Returns:
            List of elimination moves if pending, None otherwise
        """
        last_move = state.move_history[-1] if state.move_history else None
        if last_move is None:
            return None

        if last_move.player != player:
            return None

        if last_move.type not in (
            MoveType.CHOOSE_TERRITORY_OPTION,
            MoveType.PROCESS_TERRITORY_REGION,  # legacy alias
        ):
            return None

        # Check that the move contains region data - matches TS behavior which
        # returns null from getPendingTerritorySelfEliminationRegion when empty
        processed_regions = getattr(last_move, "disconnected_regions", None) or ()
        if not processed_regions:
            return None

        # Elimination is pending after a territory region was processed
        move_number = len(state.move_history) + 1
        elimination_context = (
            "recovery"
            if self._did_current_turn_include_recovery_slide(state, player)
            else "territory"
        )

        # Get processed region keys to exclude from elimination targets
        processed_region_keys = {p.to_key() for p in processed_regions[0].spaces}

        board = state.board
        elimination_moves: list[Move] = []

        for pos_key, stack in board.stacks.items():
            if stack.stack_height <= 0:
                continue
            if pos_key in processed_region_keys or stack.position.to_key() in processed_region_keys:
                continue

            if elimination_context == "recovery":
                # RR-CANON-R114: recovery-context territory self-elimination
                # is a buried-ring extraction. Stack need not be controlled.
                if stack.stack_height <= 1:
                    continue
                if player not in (stack.rings[:-1] or []):
                    continue
            else:
                # RR-CANON-R145: normal territory self-elimination requires
                # a controlled stack outside the region.
                if stack.controlling_player != player:
                    continue

            elimination_moves.append(
                Move(
                    id=f"eliminate-rings-from-stack-{move_number}-{pos_key}",
                    type=MoveType.ELIMINATE_RINGS_FROM_STACK,
                    player=player,
                    to=stack.position,
                    elimination_context=elimination_context,
                    eliminated_rings=({
                        "player": player,
                        "count": get_rings_to_eliminate(stack.rings, EliminationContext(elimination_context)),
                    },),
                    timestamp=state.last_move_at,
                    thinkTime=0,
                    moveNumber=move_number,
                )
            )

        return elimination_moves

    def _enumerate_territory_decisions(
        self,
        state: GameState,
        player: int,
    ) -> list[Move]:
        """Enumerate territory decision moves (CHOOSE_TERRITORY_OPTION, SKIP).

        Per RR-CANON-R143: Any player can process ANY disconnected region
        as long as they satisfy the self-elimination prerequisite.
        """
        board = state.board
        did_recovery = self._did_current_turn_include_recovery_slide(state, player)

        # Sound fast pre-filters when BoardManager.find_disconnected_regions is unpatched:
        # 1. A connected board cannot have any disconnected region with <2 border cells.
        # 2. Without an eligible self-elimination stack anywhere on the board, no region
        #    can satisfy RR-CANON-R143/R114.
        if BoardManager.find_disconnected_regions is _DEFAULT_FIND_DISCONNECTED_REGIONS:
            if len(board.collapsed_spaces) + len(board.markers) < 2:
                return []
            if not board.stacks:
                return []
            if did_recovery:
                if not any(
                    s.stack_height > 1 and player in s.rings[:-1]
                    for s in board.stacks.values()
                ):
                    return []
            elif not any(
                s.controlling_player == player and s.stack_height > 0
                for s in board.stacks.values()
            ):
                return []

        regions = BoardManager.find_disconnected_regions(board, player)
        if not regions:
            return []

        # Empty physically isolated regions satisfy R142. Require the
        # outside payment under R143 even if there are no markers left.
        player_stacks = None if did_recovery else BoardManager.get_player_stacks(board, player)
        eligible_regions = [
            region
            for region in regions
            if self._can_process_region(
                state,
                region,
                player,
                did_recovery=did_recovery,
                player_stacks=player_stacks,
            )
        ]

        moves: list[Move] = []

        if eligible_regions:
            move_number = len(state.move_history) + 1

            for idx, region in enumerate(eligible_regions):
                rep = region.spaces[0]
                # Canonical guard: controlling_player should not be 0
                controlling_player = (
                    region.controlling_player
                    if region.controlling_player != 0
                    else player
                )

                safe_region = Territory(
                    spaces=region.spaces,
                    controlling_player=controlling_player,
                    is_disconnected=region.is_disconnected,
                )
                moves.append(
                    Move(
                        id=f"choose-territory-option-{idx}-{rep.to_key()}",
                        type=MoveType.CHOOSE_TERRITORY_OPTION,
                        player=player,
                        to=rep,
                        disconnected_regions=(safe_region,),
                        timestamp=state.last_move_at,
                        thinkTime=0,
                        moveNumber=move_number,
                    )
                )

            # RR-CANON-R075: Allow voluntary skip when regions exist
            moves.append(
                Move(
                    id=f"skip-territory-processing-{move_number}",
                    type=MoveType.SKIP_TERRITORY_PROCESSING,
                    player=player,
                    to=Position(x=0, y=0),
                    timestamp=state.last_move_at,
                    thinkTime=0,
                    moveNumber=move_number,
                )
            )

        # Empty list when no eligible regions
        return moves

    def _can_process_region(
        self,
        state: GameState,
        region: Territory,
        player: int,
        *,
        did_recovery: bool | None = None,
        player_stacks: list | None = None,
    ) -> bool:
        """Check self-elimination prerequisite for territory processing.

        Mirrors TS canProcessTerritoryRegion:
        - Normal context (RR-CANON-R145): Need eligible cap target outside region
        - Recovery context (RR-CANON-R114): Need buried-ring extraction target
        """
        board = state.board
        region_keys = {p.to_key() for p in region.spaces}

        if one_players_stacks(state) and has_stacks_of_several_players(board.stacks, region_keys):
            return False

        if did_recovery is None:
            did_recovery = self._did_current_turn_include_recovery_slide(state, player)

        if did_recovery:
            # Recovery context: look for buried rings outside region
            for stack in board.stacks.values():
                if stack.position.to_key() in region_keys:
                    continue
                eligibility = is_stack_eligible_for_elimination(
                    rings=stack.rings,
                    controlling_player=stack.controlling_player,
                    context=EliminationContext.RECOVERY,
                    player=player,
                )
                if eligibility.eligible:
                    return True
            return False

        # Normal context: look for controlled stacks outside region
        if player_stacks is None:
            player_stacks = BoardManager.get_player_stacks(board, player)

        needed = 2 if keeps_stack(state) else 1
        for stack in player_stacks:
            if stack.position.to_key() in region_keys:
                continue
            eligibility = is_stack_eligible_for_elimination(
                rings=stack.rings,
                controlling_player=stack.controlling_player,
                context=EliminationContext.TERRITORY,
                player=player,
            )
            needed -= eligibility.eligible
            if needed == 0:
                return True

        return False

    def _did_current_turn_include_recovery_slide(
        self,
        state: GameState,
        player: int,
    ) -> bool:
        """Check if current turn includes a RECOVERY_SLIDE move.

        Used to determine whether territory processing should use the
        recovery self-elimination context (RR-CANON-R114).
        """
        return did_current_turn_include_recovery_slide(state, player)
