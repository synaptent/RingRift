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

# (rings for each player, points that win) with two, three and four players, and the spaces that win
# where test games chose another number than the formula of RR-CANON-R064
_STANDARD: dict[BoardType, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {
    BoardType.SQUARE8: ((24, 48), (24, 30), (24, 27)),
    BoardType.SQUARE10: ((36, 60), (36, 48), (36, 42)),  # A tested option for the practice board
    BoardType.SQUARE19: ((72, 120), (72, 120), (72, 108)),
    BoardType.HEX8: ((24, 60), (15, 30, 21), (15, 29, 17)),
    BoardType.HEXAGONAL: ((96, 336), (96, 240), (96, 168)),
}
# Boards on which three and four players have the claim rule RR-CANON-R147. On HEXAGONAL it is still open.
_ONE_OWNER_CLAIMS = frozenset(BoardType) - {BoardType.HEXAGONAL}


def rules_for_new_game(
    board_type: BoardType,
    num_players: int,
    rules: str = "standard",
    claim_stacks: bool | None = None,
    real_moves: bool = False,
    leave_ring: bool = False,
) -> dict[str, bool | int | str]:
    """The ``rulesOptions`` of a new game, as the TypeScript ``rulesForNewGame`` writes them.

    Three and four players have the rules of 29 December 2026 (RR-CANON-R064, R174).
    ``claim_stacks``: with three or four players, a claim only where at most one player has stacks (RR-CANON-R147).
        ``None`` is the usual rule of the board.
    ``real_moves``: with two players too, rounds counted by the real moves players made (R174).
    ``leave_ring``: on 8x8 with two players, a stack may leave its top or bottom ring behind.
    """
    if rules not in RULES_CHOICES:
        raise ValueError(f"rules must be one of {', '.join(RULES_CHOICES)}, got {rules!r}")
    options: dict[str, bool | int | str] = (
        {"swapRuleEnabled": False} if num_players == 2 else {"departureProtocol": "play-on-v1"}
    )
    if rules == "classic":
        return options
    rings, points, *spaces = _STANDARD[board_type][num_players - 2]
    options.update(ringsPerPlayer=rings, scoring="multiplier", pointsTarget=points)
    if rules == "standard":
        options["territoryClaim"] = "keep-a-stack"
    if num_players > 2:
        options["landTarget"] = "alone"
        if spaces:
            options["landSpaces"] = spaces[0]
        if board_type in _ONE_OWNER_CLAIMS if claim_stacks is None else claim_stacks:
            options["claimStacks"] = "one-player"
    if real_moves or num_players > 2:
        options["realMoves"] = "played"
    if leave_ring and board_type == BoardType.SQUARE8 and num_players == 2:
        options.update(leaveRing="either", pointsTarget=72)
    return options
