"""Decide which self-play games may enter training under ``--learn-from measured``.

Under ``--learn-from all`` (the default), export keeps its legacy behavior.
Under ``--learn-from measured``, only games played by a player explicitly listed
in ``MEASURED_PLAYERS`` (for that board, player count, and minimum search size)
may enter training, with equal source weight 1.

``MEASURED_PLAYERS`` starts empty in code; entries are added only after a player
passes the measurement yardstick for that board and player count.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.training.move_targets import POLICY_TARGETS_SEARCH, validate_move_origins

LEARN_FROM_ALL = "all"
LEARN_FROM_MEASURED = "measured"
LEARN_FROM_CHOICES = (LEARN_FROM_ALL, LEARN_FROM_MEASURED)

# Reasons for leaving a game out under --learn-from measured (first matching row wins)
BAD_MARKS = "bad_marks"
STAND_IN = "stand_in"
NEAR_RANDOM = "near_random"
NOT_STATED = "not_stated"
NOT_MEASURED = "not_measured"
SMALLER_SEARCH = "smaller_search"

_REASON_PRIORITY = {
    BAD_MARKS: 0,
    STAND_IN: 1,
    NEAR_RANDOM: 2,
    NOT_STATED: 3,
    NOT_MEASURED: 4,
    SMALLER_SEARCH: 5,
}

# Known provenance fields storing the search size for each move_selection kind.
SEARCH_SIZE_FIELDS: dict[str, str] = {
    "whole-turn-search": "player_settings.think_time_ms",
    "gumbel-search": "simulation_budget",
}


@dataclass(frozen=True)
class MeasuredPlayer:
    """One measured player entry allowed by ``--learn-from measured``."""

    move_selection: str
    board_type: str
    num_players: int
    min_search_size: int | float
    report: str
    search_size_field: str | None = None

    def __post_init__(self) -> None:
        selection = self.move_selection.strip() if isinstance(self.move_selection, str) else ""
        if not selection or selection.lower() in {
            "unknown",
            "center-random",
            "policy-network+center-random",
        }:
            raise ValueError(
                f"MeasuredPlayer requires a real named player in move_selection, got {self.move_selection!r}"
            )


# Intentionally empty until each player passes its measurement report.
MEASURED_PLAYERS: tuple[MeasuredPlayer, ...] = ()


def _read_search_size(metadata: Mapping[str, Any], field_path: str | None) -> float | None:
    """Extract a finite non-boolean numeric search size from a dotted metadata path."""
    if not field_path:
        return None
    current: Any = metadata
    for part in field_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    if isinstance(current, bool) or not isinstance(current, (int, float)):
        return None
    value = float(current)
    return value if math.isfinite(value) else None


def learnable_game_reason(
    metadata: Mapping[str, Any] | None,
    board_type: Any,
    num_players: int,
    move_count: int,
    *,
    players: Sequence[MeasuredPlayer] | None = None,
) -> str | None:
    """Return the first reason to leave a game out under ``--learn-from measured``, or ``None``."""
    meta = metadata if isinstance(metadata, Mapping) else {}
    origins, origin_problem = validate_move_origins(meta, move_count)
    if origin_problem is not None:
        return BAD_MARKS

    raw_selection = meta.get("move_selection")
    selection = raw_selection.strip() if isinstance(raw_selection, str) else ""
    selection_lower = selection.lower()

    if (origins is not None and "fallback" in origins) or selection_lower == "policy-network+center-random":
        return STAND_IN

    # Near-random games are permanently excluded even if a list entry names center-random.
    if selection_lower == "center-random":
        return NEAR_RANDOM

    # Rating games (gauntlet, baseline_calibration, etc.) carry only a source and name no player.
    # A missing or unknown move_selection is never accepted, even if a list entry has an empty name.
    if not selection or selection_lower == "unknown":
        return NOT_STATED

    board = board_type.value if hasattr(board_type, "value") else str(board_type)
    accepted = MEASURED_PLAYERS if players is None else players
    matches = [
        entry
        for entry in accepted
        if isinstance(entry.move_selection, str)
        and entry.move_selection.strip()
        and entry.move_selection == selection
        and entry.board_type == board
        and int(entry.num_players) == int(num_players)
    ]
    if not matches:
        return NOT_MEASURED

    for entry in matches:
        field_path = entry.search_size_field or SEARCH_SIZE_FIELDS.get(entry.move_selection)
        size = _read_search_size(meta, field_path)
        if size is not None and size >= float(entry.min_search_size):
            return None
    return SMALLER_SEARCH


def validate_learn_from_options(
    learn_from: str,
    *,
    policy_targets: str,
    quality_tier: str | None,
    quality_weighted: bool,
) -> None:
    """Validate ``--learn-from`` and reject incompatible source-guessing combinations."""
    if learn_from not in LEARN_FROM_CHOICES:
        raise ValueError(f"Invalid learn_from={learn_from!r}; expected one of {LEARN_FROM_CHOICES}")
    if learn_from != LEARN_FROM_MEASURED:
        return
    if quality_tier is not None:
        raise ValueError(
            "--learn-from measured cannot be combined with --quality-tier (which guesses quality from source)"
        )
    if quality_weighted:
        raise ValueError(
            "--learn-from measured cannot be combined with --quality-weighted (which guesses weight from source)"
        )
    if policy_targets != POLICY_TARGETS_SEARCH:
        raise ValueError(
            "--learn-from measured requires --policy-targets search so random openings are not taught as good moves"
        )


def learn_from_spec(players: Sequence[MeasuredPlayer] | None = None) -> str:
    """Deterministic JSON text describing ``--learn-from measured`` and its accepted-players list."""
    accepted = MEASURED_PLAYERS if players is None else players
    return json.dumps(
        {
            "mode": LEARN_FROM_MEASURED,
            "players": [
                {
                    "move_selection": entry.move_selection,
                    "board_type": entry.board_type,
                    "num_players": int(entry.num_players),
                    "min_search_size": entry.min_search_size,
                    "search_size_field": entry.search_size_field or SEARCH_SIZE_FIELDS.get(entry.move_selection, ""),
                    "report": entry.report,
                }
                for entry in accepted
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def resolve_learn_from_reason(reasons: set[str]) -> str:
    """Pick a deterministic reason when copies of one unaccepted game fail differently."""
    return min(reasons, key=lambda name: (_REASON_PRIORITY.get(name, 99), name))


def learn_from_report(left_out: Mapping[str, int]) -> str:
    """Format a one-line summary of games left out by ``--learn-from measured``."""
    total = sum(left_out.values())
    detail = ", ".join(f"{reason} {count}" for reason, count in Counter(left_out).most_common())
    return f"Learn-from filter (measured): left out {total} games" + (f" ({detail})" if detail else "")
