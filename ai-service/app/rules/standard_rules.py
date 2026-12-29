"""The rules a new game gets. Mirrors ``src/shared/engine/standardRules.ts``.

A game carries its rules in ``rulesOptions``; one without ``scoring`` has the classic
rules from before 28 December 2026. Joined edges exist only in TypeScript.
"""
from __future__ import annotations

from app.models import BoardType

#: ``classic``: eliminated rings win. ``standard``: points win, and a claim leaves a stack.
#: ``sudden-death``: as ``standard``, but a claim may use the last stack.
RULES_CHOICES = ("classic", "standard", "sudden-death")
RULES_HELP = "Rules of the games; new games have had 'standard' since 28 December 2026 (default: classic)"

# Rings for each player, and the points that win with two, three and four players
_STANDARD: dict[BoardType, tuple[int, tuple[int, int, int]]] = {
    BoardType.SQUARE8: (24, (48, 24, 24)),
    BoardType.SQUARE19: (72, (120, 60, 48)),
    BoardType.HEX8: (24, (60, 36, 30)),
    BoardType.HEXAGONAL: (96, (336, 240, 168)),
}


def rules_for_new_game(board_type: BoardType, num_players: int, rules: str = "standard") -> dict[str, bool | int | str]:
    """The ``rulesOptions`` of a new game, as the TypeScript ``rulesForNewGame`` writes them."""
    if rules not in RULES_CHOICES:
        raise ValueError(f"rules must be one of {', '.join(RULES_CHOICES)}, got {rules!r}")
    options: dict[str, bool | int | str] = (
        {"swapRuleEnabled": False} if num_players == 2 else {"departureProtocol": "play-on-v1"}
    )
    if rules == "classic":
        return options
    rings, targets = _STANDARD[board_type]
    options.update(ringsPerPlayer=rings, scoring="multiplier", pointsTarget=targets[num_players - 2])
    if rules == "standard":
        options["territoryClaim"] = "keep-a-stack"
    return options
