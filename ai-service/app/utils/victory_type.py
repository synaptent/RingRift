"""Standardized victory type derivation for RingRift game records.

This module provides canonical victory type categorization per GAME_RECORD_SPEC.md.
All scripts that generate game records should use these functions to ensure
consistent victory type reporting across DBs, JSONL, and training data.

Victory Types (canonical):
- ring_elimination: Winner reached ring elimination threshold (default: 3)
- territory: Winner reached territory threshold (default: 10)
- timeout: Game hit max_moves limit without decisive victory
- lps: Last-player-standing (opponent(s) have 0 total rings)
- stalemate: Bare-board stalemate resolved by tiebreaker ladder

Stalemate Tiebreakers:
- territory: Most collapsed spaces
- eliminated_rings: Most eliminated rings
- markers: Most markers on board
- last_actor: Tied player who most recently completed a turn action
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

__all__ = [
    "STALEMATE_TIEBREAKERS",
    "STALEMATE_TURN_ACTIONS",
    "VICTORY_TYPES",
    "derive_stalemate_tiebreaker",
    "derive_victory_type",
    "get_last_turn_actor",
    "is_valid_victory_type",
    "normalize_victory_type",
    "validate_stalemate_tiebreaker",
    "validate_victory_type",
]

if TYPE_CHECKING:
    from app.models import GameState, Move


# Turn actions for the RR-CANON-R173 final tie-break: the RR-CANON-R074 turn
# actions plus recovery_slide. Bookkeeping no_*_action moves, skips, swap_sides,
# departures, resignations and timeouts are not turn actions.
# Mirrors STALEMATE_TURN_ACTIONS in VictoryAggregate.ts.
STALEMATE_TURN_ACTIONS = frozenset({
    "place_ring",
    "move_stack",
    "overtaking_capture",
    "continue_capture_segment",
    "recovery_slide",
    "process_line",
    "choose_line_option",
    "choose_territory_option",
    "process_territory_region",  # legacy alias of choose_territory_option
    "eliminate_rings_from_stack",
    "forced_elimination",
})


def get_last_turn_actor(move_history: list[Move], candidates: Iterable[int]) -> int | None:
    """The player among ``candidates`` whose turn action is latest, if any."""
    tied = set(candidates)
    for move in reversed(move_history or []):
        if move.player in tied and move.type.value in STALEMATE_TURN_ACTIONS:
            return move.player
    return None


def derive_stalemate_tiebreaker(game_state: GameState) -> str:
    """Determine which tiebreaker resolved a stalemate victory.

    The RR-CANON-R173 ladder, each step comparing only the players still tied:
    1. Most collapsed spaces (territory) -> "territory"
    2. Most eliminated rings -> "eliminated_rings"
    3. Most markers -> "markers"
    4. Tied player who most recently completed a turn action -> "last_actor"

    Args:
        game_state: The final GameState after game completion

    Returns:
        The step that left the winner as the only tied player.
    """
    winner = game_state.winner
    if winner is None:
        return "unknown"

    from app.rules.real_moves import ended_without_real_move

    hand_counts = not game_state.board.stacks or ended_without_real_move(game_state)

    # Calculate scores for all players
    scores = {}
    for player in game_state.players:
        pid = player.player_number
        collapsed = sum(
            1 for owner in game_state.board.collapsed_spaces.values() if owner == pid
        )

        # Eliminated rings
        eliminated = player.eliminated_rings
        if hand_counts:
            eliminated += player.rings_in_hand

        # Markers
        markers = 0
        for m in game_state.board.markers.values():
            if m.player == pid:
                markers += 1

        scores[pid] = {
            "collapsed": collapsed,
            "eliminated": eliminated,
            "markers": markers,
        }

    from app.rules.recorded_departure import departed_seats

    departures = departed_seats(game_state)
    tied = [pid for pid in scores if pid not in departures]
    for key, name in (
        ("collapsed", "territory"),
        ("eliminated", "eliminated_rings"),
        ("markers", "markers"),
    ):
        best = max((scores[pid][key] for pid in tied), default=0)
        tied = [pid for pid in tied if scores[pid][key] == best]
        if tied == [winner]:
            return name

    if winner in tied and get_last_turn_actor(game_state.move_history, tied) == winner:
        return "last_actor"

    # The recorded winner does not follow from the ladder.
    return "unknown"


def derive_victory_type(
    game_state: GameState,
    max_moves: int | None = None,
) -> tuple[str, str | None]:
    """Derive the victory type from the final game state.

    Per GAME_RECORD_SPEC.md, canonical termination reasons are:
    - "ring_elimination": Winner reached ring elimination threshold
    - "territory": Winner reached territory threshold
    - "timeout": Game hit max_moves limit
    - "lps": Last-player-standing (opponent(s) eliminated)
    - "stalemate": Bare-board stalemate resolved by tiebreaker ladder

    Args:
        game_state: The final GameState after game completion
        max_moves: The max_moves limit used for this game (None if unlimited)

    Returns:
        Tuple of (victory_type, stalemate_tiebreaker).
        stalemate_tiebreaker is None unless victory_type is "stalemate".
    """
    winner = game_state.winner
    move_count = len(game_state.move_history) if game_state.move_history else 0

    # Check timeout first (max_moves reached without victory)
    if max_moves and move_count >= max_moves and winner is None:
        return ("timeout", None)

    # If no winner, it's a stalemate (trapped or drawn, resolved by tiebreakers)
    if winner is None:
        return ("stalemate", derive_stalemate_tiebreaker(game_state))

    winner_player = next(
        (p for p in game_state.players if p.player_number == winner),
        None,
    )

    # Check ring elimination victory
    from app.rules.multiplier_scoring import won_by_rings

    if winner_player is not None:
        if won_by_rings(game_state, winner):
            return ("ring_elimination", None)

    # Check territory victory
    territory_counts: dict[int, int] = {}
    for p_id in game_state.board.collapsed_spaces.values():
        territory_counts[p_id] = territory_counts.get(p_id, 0) + 1

    winner_territory = territory_counts.get(winner, 0)
    opponent_territory = sum(
        tc for pid, tc in territory_counts.items() if pid != winner
    )
    from app.rules.core import get_state_territory_victory_minimum, uses_land_target

    territory_threshold = get_state_territory_victory_minimum(game_state)

    if winner_territory >= territory_threshold and (
        uses_land_target(game_state.rules_options) or winner_territory > opponent_territory
    ):
        return ("territory", None)

    # Rounds counted by the real moves played (RR-CANON-R174)
    from app.rules.real_moves import counts_real_moves, ended_without_real_move

    if ended_without_real_move(game_state):
        return ("stalemate", derive_stalemate_tiebreaker(game_state))
    # Check if this is LPS (opponent(s) eliminated - total rings = 0)
    # vs stalemate (bare board resolved by tiebreaker ladder)
    def count_total_rings(player_number: int) -> int:
        """Count total rings for player (on board + in hand)."""
        player = next(
            (p for p in game_state.players if p.player_number == player_number),
            None,
        )
        rings_in_hand = player.rings_in_hand if player else 0
        rings_on_board = sum(
            1
            for stack in game_state.board.stacks.values()
            for ring_owner in stack.rings
            if ring_owner == player_number
        )
        return rings_in_hand + rings_on_board

    # A last-player win (RR-CANON-R172) needs a move to make. With no stacks and nothing
    # to place, the game was a stalemate (R173), even if the winner had just been alone.
    if not game_state.board.stacks:
        from app.game_engine import GameEngine

        if not GameEngine._has_any_legal_placement_on_bare_board(game_state, winner):
            return ("stalemate", derive_stalemate_tiebreaker(game_state))

    if counts_real_moves(game_state):
        return ("lps", None)

    # If canonical LPS tracking says the winner was exclusive for a completed
    # round, treat it as LPS.
    if game_state.lps_exclusive_player_for_completed_round == winner:
        return ("lps", None)

    # Otherwise, distinguish remaining-material wins from bare-board stalemate.
    if game_state.board.stacks:
        for p in game_state.players:
            if p.player_number != winner and count_total_rings(p.player_number) == 0:
                return ("lps", None)

    # Otherwise it's a stalemate victory (tiebreaker resolution)
    return ("stalemate", derive_stalemate_tiebreaker(game_state))


# Canonical victory type constants for validation
VICTORY_TYPES = frozenset({
    "ring_elimination",
    "territory",
    "timeout",
    "lps",
    "stalemate",
})

STALEMATE_TIEBREAKERS = frozenset({
    "territory",
    "eliminated_rings",
    "markers",
    "last_actor",
    "unknown",
})


def validate_victory_type(victory_type: str) -> bool:
    """Check if a victory_type string is valid."""
    return victory_type in VICTORY_TYPES


def validate_stalemate_tiebreaker(tiebreaker: str | None) -> bool:
    """Check if a stalemate_tiebreaker string is valid."""
    return tiebreaker is None or tiebreaker in STALEMATE_TIEBREAKERS


# Mapping from legacy/inconsistent terms to canonical victory types
_VICTORY_TYPE_ALIASES: dict[str, str] = {
    # Ring elimination variants
    "elimination": "ring_elimination",
    "ring_elimination": "ring_elimination",
    "RING_ELIMINATION": "ring_elimination",
    # Territory variants
    "territory": "territory",
    "territory_control": "territory",
    "TERRITORY_CONTROL": "territory",
    # Last player standing variants
    "lps": "lps",
    "last_player_standing": "lps",
    "LAST_PLAYER_STANDING": "lps",
    # Stalemate variants
    "stalemate": "stalemate",
    "structural": "stalemate",
    # Timeout
    "timeout": "timeout",
    "TIMEOUT": "timeout",
}


def normalize_victory_type(raw_value: str | None) -> str | None:
    """Normalize a victory type string to canonical form.

    Maps legacy and inconsistent victory type names to the canonical
    set defined in VICTORY_TYPES. Returns None for invalid/unknown types.

    Canonical types: ring_elimination, territory, lps, stalemate, timeout

    Args:
        raw_value: The raw victory type string from a game record

    Returns:
        Canonical victory type string, or None if the input is invalid
        (unknown, other, empty, None, or unrecognized).

    Examples:
        >>> normalize_victory_type("elimination")
        "ring_elimination"
        >>> normalize_victory_type("last_player_standing")
        "lps"
        >>> normalize_victory_type("unknown")
        None
        >>> normalize_victory_type("other")
        None
    """
    if not raw_value:
        return None

    # Handle status: prefixed values (e.g., "status:completed:ring_elimination")
    cleaned = raw_value.strip().lower()
    if ":" in cleaned:
        # Extract the last meaningful part
        parts = cleaned.split(":")
        for part in reversed(parts):
            part = part.strip()
            if part and part not in ("status", "completed", "active"):
                cleaned = part
                break

    # Check alias map
    if cleaned in _VICTORY_TYPE_ALIASES:
        return _VICTORY_TYPE_ALIASES[cleaned]

    # Check if it's already a valid canonical type
    if cleaned in VICTORY_TYPES:
        return cleaned

    # Invalid/unknown types return None (to be filtered out)
    return None


def is_valid_victory_type(raw_value: str | None) -> bool:
    """Check if a victory type is valid and should be kept.

    Returns False for unknown, other, or invalid victory types that
    should be filtered out of training data.

    Args:
        raw_value: The raw victory type string

    Returns:
        True if the victory type is valid, False otherwise.
    """
    return normalize_victory_type(raw_value) is not None
