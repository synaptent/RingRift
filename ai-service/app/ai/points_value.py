"""One judgement for games scored by points that every search can ask for.

It knows the points and their target, land, markers, rings and stacks of both
sides. The weights are log-odds of winning, fitted by logistic regression to
who won games between whole-turn searches under these rules (28 December 2026,
offline). Two players on square8 and hex8; anything else is not covered.
"""

from __future__ import annotations

from ..models import BoardType, GameState
from ..rules.multiplier_scoring import points_now, points_target, uses_multiplier_scoring

# One weight per term of ``_terms``, then the bonus for having just finished a turn.
WEIGHTS = {
    BoardType.SQUARE8: (
        0.24361, 0.43842, 0.58139, 1.29027, 0.54091, 2.30007, 0.06217, -1.33384, 0.08685,
        0.12032, 0.30722, 0.71035, 0.70700, 0.29638, -0.25264, -0.65098, -0.18931,
    ),
    BoardType.HEX8: (
        0.18404, 0.65622, 0.66073, 1.19047, 0.22035, 2.68410, -0.04861, -1.31016, -0.01750,
        0.00620, 0.16323, 0.68113, 0.71572, 0.31179, -0.62207, -0.51518, -0.17484,
    ),
}


def points_value(state: GameState, player: int) -> float | None:
    """The position for ``player`` in log-odds (+-1000: the game is over), or None if it is not covered."""
    weights = WEIGHTS.get(state.board.type)
    if weights is None or len(state.players) != 2 or not uses_multiplier_scoring(state):
        return None
    if state.game_status != "active":
        return 0.0 if state.winner is None else 1000.0 if state.winner == player else -1000.0
    one, two = _terms(state)
    value = sum(w * (a - b) for w, a, b in zip(weights, one, two, strict=False))
    value += weights[-1] if state.current_player == 2 else -weights[-1]
    return value if player == 1 else -value


def _terms(state: GameState) -> list[tuple]:
    board, target = state.board, points_target(state)
    land, markers, stacks, caps, tallest, buried, on_board = ([0, 0] for _ in range(7))
    for owner in board.collapsed_spaces.values():
        land[owner - 1] += 1
    for marker in board.markers.values():
        markers[marker.player - 1] += 1
    for stack in board.stacks.values():
        rings, top = stack.rings, stack.rings[-1] - 1
        height = len(rings)
        own = rings.count(top + 1)
        cap = 1
        while cap < height and rings[-1 - cap] == top + 1:
            cap += 1
        stacks[top] += 1
        caps[top] += cap
        tallest[top] = max(tallest[top], height)
        on_board[top] += own
        on_board[1 - top] += height - own
        buried[1 - top] += height - own
    half = state.territory_victory_threshold
    terms = []
    for q, seat in enumerate(state.players):
        hand, k = seat.rings_in_hand, stacks[q]
        start = (state.rules_options or {}).get("ringsPerPlayer") or hand + on_board[q] + seat.eliminated_rings or 1
        won, held = min(1.0, points_now(state, q + 1) / target), land[q] / half
        terms.append((
            won, won * won, held, held * held, markers[q] / half, hand / start, on_board[q] / start,
            hand == 0, k >= 1, k >= 2, k >= 3, max(0, k - 3) / 4, caps[q] / 10, tallest[q] / 10,
            buried[q] / 10, k == 0 and hand == 0,
        ))
    return terms
