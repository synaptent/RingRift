"""Placement validator for validating ring placement moves.

This module provides the PlacementValidator class which validates PLACE_RING
and SKIP_PLACEMENT moves during the ring placement phase, delegating board
geometry and ring cap validation to the canonical placement module.
"""

from app.models import BoardType, GamePhase, GameState, Move, MoveType
from app.rules.interfaces import Validator
from app.rules.placement import (
    PlacementContextPy,
    evaluate_skip_placement_eligibility_py,
    validate_placement_on_board_py,
)

_GAME_ENGINE = None


def _get_game_engine():
    global _GAME_ENGINE
    if _GAME_ENGINE is None:
        from app.game_engine import GameEngine
        _GAME_ENGINE = GameEngine
    return _GAME_ENGINE


def _find_player(players, player_number: int):
    for p in players:
        if p.player_number == player_number:
            return p
    return None


class PlacementValidator(Validator):
    """Validator for PLACE_RING and SKIP_PLACEMENT moves during ring placement phase.

    Handles phase/turn checks locally; delegates board geometry, ring caps, and
    no-dead-placement validation to the canonical placement module helpers.
    """

    def validate(self, state: GameState, move: Move) -> bool:
        """Validate PLACE_RING and SKIP_PLACEMENT moves.

        Phase/turn checks remain here; board geometry, caps, and
        no-dead-placement semantics are delegated to the canonical
        helpers in app.rules.placement, mirroring the TS
        PlacementAggregate.validatePlacement / validatePlacementOnBoard
        split.
        """
        # 1. Phase check
        if state.current_phase != GamePhase.RING_PLACEMENT:
            return False

        # 1.5. Skip-placement handling
        if move.type == MoveType.SKIP_PLACEMENT:
            # Turn check
            if move.player != state.current_player:
                return False

            player = _find_player(state.players, move.player)
            if not player:
                return False

            # Host-level tightening: skip-placement is only surfaced when
            # the player has at least one ring in hand. This mirrors the
            # backend/sandbox use of the shared skip-placement aggregate
            # plus a separate ringsInHand > 0 check.
            if player.rings_in_hand <= 0:
                return False

            result = evaluate_skip_placement_eligibility_py(state, move.player)
            return result.eligible

        # This validator only handles PLACE_RING / SKIP_PLACEMENT.
        if move.type != MoveType.PLACE_RING:
            return False

        # 2. Turn check
        if move.player != state.current_player:
            return False

        player = _find_player(state.players, move.player)
        if not player:
            return False

        if move.to is None:
            return False

        # An omitted count means one. An explicit zero is an invalid receipt.
        count = 1 if move.placement_count is None else move.placement_count
        if type(count) is not int or count < 1:
            return False

        board_type = state.board.type
        if (move.to.z is not None) != (board_type in (BoardType.HEX8, BoardType.HEXAGONAL)):
            return False
        game_engine = _get_game_engine()

        ctx = PlacementContextPy(
            board_type=board_type,
            player=move.player,
            rings_in_hand=player.rings_in_hand,
            rings_per_player_cap=game_engine._estimate_rings_per_player(state),
        )

        result = validate_placement_on_board_py(
            state.board,
            move.to,
            count,
            ctx,
        )

        return result.valid
