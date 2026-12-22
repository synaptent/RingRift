"""Small helpers for working with GameState objects in AI code.

The Python AIs sometimes receive synthetic or partially-populated GameState
instances (for example in unit tests or data tooling). These helpers provide
robust defaults so search/evaluation code does not accidentally mis-classify
states based on missing fields.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from app.models import BoardType, GameState
from app.rules.core import (
    get_rings_per_player,
    get_territory_victory_minimum,
    get_victory_threshold,
)


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _parse_board_type(raw: Any) -> BoardType | None:
    if isinstance(raw, BoardType):
        return raw
    text = str(getattr(raw, "value", raw)).strip().lower()
    if not text:
        return None
    if text == "hex":
        return BoardType.HEXAGONAL
    try:
        return BoardType(text)
    except ValueError:
        pass
    try:
        return BoardType[text.upper()]
    except KeyError:
        return None


def infer_num_players(game_state: GameState) -> int:
    """Infer the number of players for a game state.

    Prefer the concrete ``players`` list when present; fall back to the
    declared ``max_players`` for synthetic states (for example unit tests).
    """
    players = getattr(game_state, "players", None)
    if players:
        return len(players)

    max_players: int | None = getattr(game_state, "max_players", None)
    if _is_positive_int(max_players):
        return max_players

    # Defensive default: treat unknown as 2p so legacy unit tests and small
    # tooling states do not trip multi-player guards.
    return 2


def _infer_board_type(state: Any) -> BoardType | None:
    raw = getattr(state, "board_type", getattr(state, "_board_type", None))
    if raw is not None:
        return _parse_board_type(raw)

    board = getattr(state, "board", getattr(state, "_board", None))
    if board is None:
        return None

    raw = getattr(board, "type", None)
    if raw is None:
        return None
    return _parse_board_type(raw)


def _get_player_counts(state: Any, player_number: int) -> tuple[int, int]:
    """Return (eliminated_rings, territory_spaces) for a player.

    Supports both immutable GameState (players list) and MutableGameState
    (players dict) used in search.
    """
    players = getattr(state, "players", None)
    if isinstance(players, dict):
        player = players.get(player_number)
        if player is None:
            return 0, 0
        eliminated = int(getattr(player, "eliminated_rings", 0))
        territory = int(getattr(player, "territory_spaces", 0))
        return eliminated, territory

    if players:
        for player in players:
            if getattr(player, "player_number", None) == player_number:
                eliminated = int(getattr(player, "eliminated_rings", 0))
                territory = int(getattr(player, "territory_spaces", 0))
                return eliminated, territory

    return 0, 0


def victory_progress_for_player(state: Any, player_number: int) -> float:
    """Estimate how close a player is to winning by any canonical path.

    We treat "victory progress" as the maximum of:
      - ring-elimination progress (eliminated_rings / victory_threshold)
      - territory-control progress (territory_spaces / territory_victory_threshold)
      - LPS proximity (exclusive-action streak nearing 3 consecutive rounds)

    This is used for Paranoid-style multi-player reductions to pick the
    "most dangerous opponent" without privileging any single victory type.
    """
    eliminated, territory = _get_player_counts(state, player_number)

    rules_options = getattr(
        state, "rules_options", getattr(state, "rulesOptions", None)
    )
    rings_override: int | None = None
    if isinstance(rules_options, dict):
        raw_rings_override = rules_options.get("ringsPerPlayer")
        if raw_rings_override is not None and not isinstance(raw_rings_override, bool):
            try:
                parsed = int(raw_rings_override)
                rings_override = parsed if parsed > 0 else None
            except (ValueError, TypeError):
                rings_override = None

    victory_threshold = getattr(
        state, "victory_threshold", getattr(state, "_victory_threshold", None)
    )
    territory_minimum = getattr(
        state,
        "territory_victory_minimum",
        getattr(state, "_territory_victory_minimum", None),
    )
    territory_threshold = getattr(
        state,
        "territory_victory_threshold",
        getattr(state, "_territory_victory_threshold", None),
    )

    board_type = _infer_board_type(state)
    player_numbers = list(_iter_player_numbers(state))
    num_players = len(player_numbers) if player_numbers else 2

    if not _is_positive_int(victory_threshold):
        if board_type is not None:
            victory_threshold = get_victory_threshold(
                board_type, num_players, rings_per_player_override=rings_override
            )
        else:
            victory_threshold = 1

    # RR-CANON-R062-v2: Prefer canonical player-count-aware territory_victory_minimum
    # (floor(N/num_players)+1) over legacy 2-player territory_victory_threshold (floor(N/2)+1).
    # When only the legacy field is present on a synthetic/custom state, take min(derived, legacy)
    # to preserve deliberately lowered custom thresholds while fixing 3p/4p threat detection.
    if _is_positive_int(territory_minimum):
        effective_territory_threshold = territory_minimum
    else:
        derived_minimum = (
            get_territory_victory_minimum(board_type, num_players)
            if board_type is not None
            else None
        )
        legacy_valid = _is_positive_int(territory_threshold)
        if derived_minimum is not None and legacy_valid:
            effective_territory_threshold = min(derived_minimum, territory_threshold)
        elif derived_minimum is not None:
            effective_territory_threshold = derived_minimum
        elif legacy_valid:
            effective_territory_threshold = territory_threshold
        else:
            effective_territory_threshold = 1

    elim_progress = float(eliminated) / float(victory_threshold)
    terr_progress = float(territory) / float(effective_territory_threshold)
    # Clamp for safety (synthetic states / legacy data can exceed thresholds).
    elim_progress = max(0.0, min(1.0, elim_progress))
    terr_progress = max(0.0, min(1.0, terr_progress))
    base_progress = max(elim_progress, terr_progress)

    lps_player = getattr(
        state,
        "lps_consecutive_exclusive_player",
        getattr(state, "_lps_consecutive_exclusive_player", None),
    )
    lps_rounds = getattr(
        state,
        "lps_consecutive_exclusive_rounds",
        getattr(state, "_lps_consecutive_exclusive_rounds", 0),
    )

    lps_progress = 0.0
    if lps_player == player_number and _is_positive_int(lps_rounds):
        required_rounds = getattr(
            state,
            "lps_rounds_required",
            getattr(state, "_lps_rounds_required", getattr(state, "lpsRoundsRequired", 3)),
        )
        if not _is_positive_int(required_rounds):
            required_rounds = 3

        # LPS can convert quickly once a player has any exclusive-round momentum.
        # Use a high-threat scale rather than a simple linear fraction.
        if lps_rounds >= required_rounds or required_rounds == 1:
            lps_progress = 1.0
        else:
            # Map 1..(required-1) → [0.90, 0.99] with the final pre-win round
            # treated as near-certain imminent threat.
            denom = float(required_rounds - 1)
            frac = min(1.0, max(0.0, float(lps_rounds) / denom))
            lps_progress = 0.90 + 0.09 * frac

    return max(base_progress, lps_progress)


def infer_rings_per_player(state: Any) -> int:
    """Infer the effective rings-per-player supply for this state.

    Prefer an explicit per-game override from ``rulesOptions.ringsPerPlayer``
    when present (used for ablation/optimization research). Fall back to the
    canonical board default.
    """
    board_type = _infer_board_type(state)
    if board_type is None:
        return 1

    rules_options = getattr(
        state, "rules_options", getattr(state, "rulesOptions", None)
    )
    override: int | None = None
    if isinstance(rules_options, dict):
        raw = rules_options.get("ringsPerPlayer")
        if raw is not None and not isinstance(raw, bool):
            try:
                parsed = int(raw)
                override = parsed if parsed > 0 else None
            except (ValueError, TypeError):
                override = None

    return get_rings_per_player(board_type, override=override)


def _iter_player_numbers(state: Any) -> Iterable[int]:
    players = getattr(state, "players", None)
    if isinstance(players, dict):
        return players.keys()
    if players:
        return [
            int(p.player_number)
            for p in players
            if getattr(p, "player_number", None) is not None
        ]
    return []


def select_threat_opponent(
    state: Any,
    perspective_player_number: int,
) -> int | None:
    """Select the opponent most likely to win soon.

    For 3p/4p Paranoid reductions we treat the leading opponent (by
    victory_progress_for_player) as the primary adversary.
    """
    best_player: int | None = None
    best_progress = -1.0

    for pid in _iter_player_numbers(state):
        if pid == perspective_player_number:
            continue
        progress = victory_progress_for_player(state, pid)
        if progress > best_progress:
            best_progress = progress
            best_player = pid

    return best_player
