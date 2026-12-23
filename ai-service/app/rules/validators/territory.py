"""Territory validator for validating territory processing moves.

This module provides the TerritoryValidator class which validates territory-related
moves during the TERRITORY_PROCESSING phase, including region selection, ring
elimination, and territory claims.
"""

from app.board_manager import BoardManager
from app.models import GamePhase, GameState, Move, MoveType, Territory
from app.rules.generators.territory import TerritoryGenerator
from app.rules.interfaces import Validator


def _legacy_island_label(state: GameState, candidate: Territory, label: int) -> bool:
    """Match only a label the older TS border-colour flood fill could emit."""
    board = state.board
    return (
        "turnProtocol" not in (state.rules_options or {})
        and label > 0
        and any(p.player_number == label for p in state.players)
        and any(m.player == label for m in board.markers.values())
        and all(
            marker is None or marker.player != label
            for marker in (BoardManager.get_marker(p, board) for p in candidate.spaces)
        )
        and BoardManager._is_region_bordered_by_collapsed_only(list(candidate.spaces), board)
    )


class TerritoryValidator(Validator):
    """Validator for territory processing moves.

    Validates PROCESS_TERRITORY_REGION, ELIMINATE_RINGS_FROM_STACK,
    TERRITORY_CLAIM, and CHOOSE_TERRITORY_OPTION moves during the
    territory processing phase.
    """

    def validate(self, state: GameState, move: Move) -> bool:
        # 1. Phase Check
        if state.current_phase != GamePhase.TERRITORY_PROCESSING:
            return False

        # 2. Turn Check
        if move.player != state.current_player:
            return False

        # The cached-territory API predates canonical region decisions.
        if move.type == MoveType.PROCESS_TERRITORY_REGION:
            return any(
                t.controlling_player == move.player and t.is_disconnected
                for t in state.board.territories.values()
            )
        if move.type == MoveType.TERRITORY_CLAIM:
            return True

        # R075, R143–145. Validate the submitted decision against fresh
        # options before using any supplied cells or payment metadata.
        # Match TerritoryGenerator._check_pending_elimination: payment is due
        # only when the prior territory move actually carried region data.
        last = state.move_history[-1] if state.move_history else None
        payment_due = bool(
            last
            and last.player == move.player
            and last.type
            in (MoveType.CHOOSE_TERRITORY_OPTION, MoveType.PROCESS_TERRITORY_REGION)
            and getattr(last, "disconnected_regions", None)
        )
        if payment_due != (move.type == MoveType.ELIMINATE_RINGS_FROM_STACK):
            return False

        # Reject unsupported move types and structurally invalid CHOOSE_TERRITORY_OPTION
        # moves BEFORE invoking TerritoryGenerator flood-fill.
        if move.type == MoveType.CHOOSE_TERRITORY_OPTION:
            if not move.disconnected_regions or len(move.disconnected_regions) != 1:
                return False
            region = move.disconnected_regions[0]
            cells = set(region.spaces)
            if (
                not region.is_disconnected
                or len(cells) != len(region.spaces)
                or move.to not in cells
            ):
                return False
            options = TerritoryGenerator().generate(state, move.player)
            # Flood-fill order can differ across the two engines.
            return any(
                # Older hosts recorded beneficiary P rather than border B.
                # R145 always awards the verified cells to P.
                set(candidate.spaces) == cells
                and (
                    region.controlling_player in (candidate.controlling_player, move.player)
                    or _legacy_island_label(state, candidate, region.controlling_player)
                )
                for option in options
                if option.type == move.type
                for candidate in option.disconnected_regions or ()
            )
        if move.type == MoveType.NO_TERRITORY_ACTION:
            return not TerritoryGenerator().generate(state, move.player)
        if move.type == MoveType.SKIP_TERRITORY_PROCESSING:
            options = TerritoryGenerator().generate(state, move.player)
            return any(m.type == move.type for m in options)
        if move.type == MoveType.ELIMINATE_RINGS_FROM_STACK:
            options = TerritoryGenerator().generate(state, move.player)
            # Older Python hosts omitted the amount. The board determines
            # the price and any recorded amount must agree with it.
            return any(
                option.type == move.type
                and option.to == move.to
                and option.elimination_context
                == (move.elimination_context or "territory")
                and (
                    move.eliminated_rings is None
                    or option.eliminated_rings == move.eliminated_rings
                )
                for option in options
            )
        return False
