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
    BoardType.SQUARE10: ((36, 66), (36, 48, 38), (36, 39, 31)),  # A tested option for the practice board
    BoardType.SQUARE19: ((72, 192), (72, 144, 136), (72, 108, 109)),
    BoardType.HEX8: ((24, 60), (15, 30, 23), (15, 30, 19)),
    BoardType.HEXAGONAL: ((120, 720), (96, 360, 149), (96, 240, 141)),
}
# Boards on which three and four players have the claim rule RR-CANON-R147. HEXAGONAL tested best without it.
_ONE_OWNER_CLAIMS = frozenset(BoardType) - {BoardType.HEXAGONAL}
# Two players: when a stack may leave a ring behind, and the points that then win
_LEAVE_RING = {BoardType.SQUARE8: ("either", 72), BoardType.HEX8: ("jumps", 96)}


def rules_for_new_game(
    board_type: BoardType,
    num_players: int,
    rules: str = "standard",
    claim_stacks: bool | None = None,
    real_moves: bool | None = None,
    leave_ring: bool | None = None,
) -> dict[str, bool | int | str]:
    """The ``rulesOptions`` of a new game, as the TypeScript ``rulesForNewGame`` writes them.

    Three and four players have the rules of 29 December 2026 (RR-CANON-R064, R174).
    ``claim_stacks``: with three or four players, a claim only where at most one player has stacks (RR-CANON-R147).
        ``None`` is the usual rule of the board.
    ``real_moves``: with two players, rounds counted by the real moves players made (R174). ``None``: yes,
        except in the starter rules.
    ``leave_ring``: a stack may leave its top or bottom ring behind, on the boards where that is the rule,
        but not with sudden death.
        ``False`` there gives the starter rules of 28 December 2026: stacks leave only markers.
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
    ring = _LEAVE_RING.get(board_type) if num_players == 2 else None
    # With a ring left behind, sudden death ended too many test games within 15 turns.
    leaves = ring if (rules == "standard" if leave_ring is None else leave_ring) else None
    if num_players > 2 or (real_moves if real_moves is not None else not (ring and not leaves)):
        options["realMoves"] = "played"
    if leaves:
        options.update(leaveRing=leaves[0], leftRings="safe", pointsTarget=leaves[1])
    return options
