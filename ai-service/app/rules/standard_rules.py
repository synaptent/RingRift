"""The rules a new game gets. Mirrors ``src/shared/engine/standardRules.ts``.

A game carries its rules in ``rulesOptions``; one without ``scoring`` has the classic
rules from before 28 December 2026. Joined edges exist only in TypeScript.
"""
from __future__ import annotations

import math

from app.models import BoardType
from app.rules.core import BOARD_CONFIGS, get_territory_victory_minimum

#: The three rulesets of the small boards, from the simplest to the one with the most choices.
RULES_LEVELS = ("simple", "skilled", "expert")
#: What ``standard`` means on the boards with levels.
DEFAULT_LEVEL = "skilled"
#: ``classic``: eliminated rings win. ``standard``: points win; on ``square8`` and ``hex8`` the default level.
#: ``sudden-death``, only on the other boards: as ``standard``, but a claim may use the last stack.
RULES_CHOICES = ("classic", "standard", "sudden-death", *RULES_LEVELS)
RULES_HELP = (
    "Rules of the games; new games have had 'standard' since 28 December 2026. square8 and hex8 have the levels "
    "simple, skilled and expert, the other boards sudden-death (default: classic)"
)

# Rings for each player, and the points that win, with two, three and four players.
_RINGS = {
    BoardType.SQUARE8: (24, 24, 24),
    BoardType.SQUARE10: (36, 36, 36),  # A tested option for the practice board
    BoardType.SQUARE19: (72, 72, 72),
    BoardType.HEX8: (24, 15, 15),
    BoardType.HEXAGONAL: (120, 96, 96),
}
_LEVEL_POINTS = {
    BoardType.SQUARE8: {"simple": (36, 30, 24), "skilled": (60, 42, 36), "expert": (72, 54, 48)},
    BoardType.HEX8: {"simple": (60, 27, 30), "skilled": (96, 48, 48), "expert": (120, 60, 60)},
}
_STANDARD_POINTS = {
    BoardType.SQUARE10: (66, 48, 39),
    BoardType.SQUARE19: (192, 144, 108),
    BoardType.HEXAGONAL: (720, 360, 240),
}
# What a player may do at each level
_LEVEL_RULES = {
    "simple": {"territoryClaim": "keep-a-stack", "recovery": "no-placement"},
    "skilled": {
        "territoryClaim": "stack-at-start", "recovery": "empty-hand", "leaveRing": "jumps", "leftRings": "safe",
    },
    "expert": {
        "territoryClaim": "any-when-ahead", "recovery": "empty-hand-or-no-stack", "leaveRing": "either",
        "leftRings": "safe",
    },
}
# The part of the board that wins, rounded up to whole spaces (RR-CANON-R064), and where test games chose another
_LAND_SHARES = (1 / 2, 3 / 8, 3 / 10)
_OTHER_SPACES = {
    BoardType.SQUARE10: {4: 31},
    BoardType.HEXAGONAL: {3: 149, 4: 141},
}
# Boards on which three and four players have the claim rule RR-CANON-R147. HEXAGONAL tested best without it.
_ONE_OWNER_CLAIMS = frozenset(BoardType) - {BoardType.HEXAGONAL}


def rules_for_new_game(
    board_type: BoardType,
    num_players: int,
    rules: str = "standard",
    claim_stacks: bool | None = None,
) -> dict[str, bool | int | str]:
    """The ``rulesOptions`` of a new game, as the TypeScript ``rulesForNewGame`` writes them.

    ``claim_stacks``: with three or four players, a claim only where at most one player has stacks (RR-CANON-R147).
        ``None`` is the usual rule of the board.
    """
    if rules not in RULES_CHOICES:
        raise ValueError(f"rules must be one of {', '.join(RULES_CHOICES)}, got {rules!r}")
    levels = _LEVEL_POINTS.get(board_type)
    if (rules in RULES_LEVELS and not levels) or (rules == "sudden-death" and levels):
        raise ValueError(f"{board_type.value} has no {rules} rules")
    options: dict[str, bool | int | str] = (
        {"swapRuleEnabled": False} if num_players == 2 else {"departureProtocol": "play-on-v1"}
    )
    if rules == "classic":
        return options
    seats = num_players - 2
    options.update(ringsPerPlayer=_RINGS[board_type][seats], scoring="multiplier", realMoves="played")
    if levels:
        level = DEFAULT_LEVEL if rules == "standard" else rules
        options.update(_LEVEL_RULES[level], pointsTarget=levels[level][seats])
    else:
        options["pointsTarget"] = _STANDARD_POINTS[board_type][seats]
        if rules == "standard":
            options["territoryClaim"] = "keep-a-stack"
    if num_players > 2:
        options["landTarget"] = "alone"
        if board_type in _ONE_OWNER_CLAIMS if claim_stacks is None else claim_stacks:
            options["claimStacks"] = "one-player"
    total = BOARD_CONFIGS[board_type].total_spaces
    spaces = _OTHER_SPACES.get(board_type, {}).get(num_players, math.ceil(total * _LAND_SHARES[seats]))
    if spaces != get_territory_victory_minimum(board_type, num_players, options):
        options["landSpaces"] = spaces
    return options
