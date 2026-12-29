"""Small helpers for working with GameState objects in AI code.

The Python AIs sometimes receive synthetic or partially-populated GameState
instances (for example in unit tests or data tooling). These helpers provide
robust defaults so search/evaluation code does not accidentally mis-classify
states based on missing fields.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from app.ai.feature_versions import supported_feature_version, uses_corrected_threat
from app.models import BoardType, GameState
from app.rules.core import (
    get_rings_per_player,
    get_territory_victory_minimum,
    get_territory_victory_threshold,
    get_victory_threshold,
    uses_land_target,
)
from app.rules.multiplier_scoring import points_now, points_target, uses_multiplier_scoring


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


def _multiplayer_territory(
    state: Any,
    player_number: int,
    player_numbers: list[int],
    board_type: BoardType | None,
    threshold: int,
) -> tuple[int, int]:
    """Spaces a player holds and needs for a Territory win with 3 or 4 players (RR-CANON-R062-v2).

    The victory check asks for both: the minimum for this number of players, and
    more than all opponents together; with the land target (RR-CANON-R064) only for
    the first. The opponents' spaces are taken as they are now.
    Spaces are counted on the board, as the victory check does: the search's
    ``MutableGameState.make_move`` doesn't add every collapsed space to
    ``territory_spaces``. Only a state without a board is measured by that field.
    The minimum is found as in ``core.get_state_territory_victory_minimum``;
    ``threshold`` is the older goal of half the board.
    """
    rules = getattr(state, "rules_options", None)
    minimum = getattr(
        state,
        "territory_victory_minimum",
        getattr(state, "_territory_victory_minimum", None),
    )
    if not _is_positive_int(minimum):
        minimum = threshold
        if board_type is not None:
            minimum = min(threshold, get_territory_victory_minimum(board_type, len(player_numbers), rules))
    collapsed = getattr(state, "collapsed_spaces", None)  # MutableGameState
    if collapsed is None:
        collapsed = getattr(getattr(state, "board", None), "collapsed_spaces", None)
    if collapsed is None:
        held = _get_player_counts(state, player_number)[1]
        opponents = sum(_get_player_counts(state, pid)[1] for pid in player_numbers if pid != player_number)
    else:
        held = sum(owner == player_number for owner in collapsed.values())
        opponents = len(collapsed) - held
    return held, minimum if uses_land_target(rules) else max(minimum, opponents + 1)


def victory_progress_for_player(state: Any, player_number: int) -> float:
    """Estimate how close a player is to winning by any canonical path.

    We treat "victory progress" as the maximum of:
      - ring-elimination progress (eliminated_rings / victory_threshold, or with
        multiplier scoring points / target)
      - territory-control progress (spaces held / spaces needed to win; with 3 or 4
        players see _multiplayer_territory)
      - LPS proximity (exclusive-action streak nearing 3 consecutive rounds)

    This is used for Paranoid-style multi-player reductions to pick the
    "most dangerous opponent" without privileging any single victory type.
    """
    return _victory_progress(state, player_number)


def _victory_progress(state: Any, player_number: int, *, half_board_goal: bool = False) -> float:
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

    if not _is_positive_int(territory_threshold):
        if board_type is not None:
            territory_threshold = get_territory_victory_threshold(board_type)
        else:
            territory_threshold = 1

    if num_players > 2 and not half_board_goal:
        territory, territory_threshold = _multiplayer_territory(
            state, player_number, player_numbers, board_type, territory_threshold
        )

    elim_progress = float(eliminated) / float(victory_threshold)
    if uses_multiplier_scoring(state):
        elim_progress = points_now(state, player_number) / points_target(state)
    terr_progress = float(territory) / float(territory_threshold)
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
    return _select_threat(state, perspective_player_number, half_board_goal=False)


def select_threat_opponent_half_board_goal(
    state: Any,
    perspective_player_number: int,
) -> int | None:
    """The choice that existing 3p/4p networks were trained with. Keep it as it is.

    It measures Territory by half the board and by the players' ``territory_spaces``,
    so it can miss an opponent who is about to win. Only the encoders use it, up to
    feature version 3, because another choice would change the inputs of those networks.
    Everything else uses ``select_threat_opponent``.
    """
    return _select_threat(state, perspective_player_number, half_board_goal=True)


def select_threat_opponent_for_inputs(
    state: Any,
    perspective_player_number: int,
    feature_version: int,
) -> int | None:
    """The opponent that the network inputs of this feature version describe."""
    if uses_corrected_threat(supported_feature_version(feature_version)):
        return select_threat_opponent(state, perspective_player_number)
    return select_threat_opponent_half_board_goal(state, perspective_player_number)


def _select_threat(state: Any, perspective_player_number: int, *, half_board_goal: bool) -> int | None:
    best_player: int | None = None
    best_progress = -1.0

    for pid in _iter_player_numbers(state):
        if pid == perspective_player_number:
            continue
        progress = _victory_progress(state, pid, half_board_goal=half_board_goal)
        if progress > best_progress:
            best_progress = progress
            best_player = pid

    return best_player
