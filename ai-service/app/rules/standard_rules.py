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
    BoardType.SQUARE10: (36, (60, 48, 42)),  # A tested option for the practice board
    BoardType.SQUARE19: (72, (120, 60, 48)),
    BoardType.HEX8: (24, (60, 36, 30)),
    BoardType.HEXAGONAL: (96, (336, 240, 168)),
}
# Points for three and four players with the land target or the claim rule. They were tested only
# with both rules together. Boards without tested ones keep theirs.
_LAND_TARGETS: dict[BoardType, tuple[int, int]] = {BoardType.SQUARE8: (30, 27)}


def rules_for_new_game(
    board_type: BoardType,
    num_players: int,
    rules: str = "standard",
    land_target: bool = False,
    claim_stacks: bool = False,
    real_moves: bool = False,
    leave_ring: bool = False,
) -> dict[str, bool | int | str]:
    """The ``rulesOptions`` of a new game, as the TypeScript ``rulesForNewGame`` writes them.

    ``land_target``: with three or four players, the land target of RR-CANON-R064.
    ``claim_stacks``: with three or four players, a claim only where at most one player has stacks (RR-CANON-R147).
    ``real_moves``: rounds counted by the real moves players made (RR-CANON-R174).
    ``leave_ring``: on 8x8 with two players, a stack may leave its top or bottom ring behind.
    """
    if rules not in RULES_CHOICES:
        raise ValueError(f"rules must be one of {', '.join(RULES_CHOICES)}, got {rules!r}")
    options: dict[str, bool | int | str] = (
        {"swapRuleEnabled": False} if num_players == 2 else {"departureProtocol": "play-on-v1"}
    )
    if rules == "classic":
        return options
    rings, targets = _STANDARD[board_type]
    land, one_owner = (chosen and num_players > 2 for chosen in (land_target, claim_stacks))
    if (land or one_owner) and board_type in _LAND_TARGETS:
        targets = (targets[0], *_LAND_TARGETS[board_type])
    options.update(ringsPerPlayer=rings, scoring="multiplier", pointsTarget=targets[num_players - 2])
    if rules == "standard":
        options["territoryClaim"] = "keep-a-stack"
    if land:
        options["landTarget"] = "alone"
    if one_owner:
        options["claimStacks"] = "one-player"
    if real_moves:
        options["realMoves"] = "played"
    if leave_ring and board_type == BoardType.SQUARE8 and num_players == 2:
        options.update(leaveRing="either", pointsTarget=72)
    return options
