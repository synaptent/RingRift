"""Convert a side-to-move network value into the searching player's value.

The production networks put one trained value in column 0: the expected
result for the player to move (features are encoded from that player's
view and carry no seat number). The other columns of the 3-4 player
networks are untrained (constant ~0). Searches need the value for the
searching (root) player instead.

Two players: the game is zero-sum, so an opponent-to-move value ``v`` is
``-v`` for the root. This module keeps that exactly.

Three or four players: ``-v`` is wrong. The side-to-move value has a large
board- and phase-dependent offset (column-0 means of about +0.7 on square8
3p and -0.7 on hexagonal 4p, near -0.99 throughout late hexagonal 4p
games), so negating it hands every move that passes the turn a constant
bonus or penalty of about twice that offset. Observed: hexagonal 4p
searches skipped a free territory claim because skipping passed the turn.

For N > 2 the conversion compares like with like. ``reference`` is the
network's value for the root player at the search root, taken once per
search. A position where the root player is to move scores ``v - reference``
(its change from where the root player stands now). A position where an
opponent is to move scores ``-(v - reference)``: in the paranoid frame the
searches use (all opponents form one coalition minimising the root player's
value), an opponent standing better than the root player stands now is that
much worse for the root player. A network that rates every player the same
(flat) then adds no bonus to either kind of move, whatever its offset.

Scale: ``v - reference`` spans [-2, 2], while finished games are worth +1
(win) and -1 (loss) in every search. On that mixed scale a win sat below
ordinary positions (square8 3p, reference +0.7: a win was 0.3 in MCTS, an
opponent-to-move position rated -0.5 was 1.2), and Descent's clamp to
+/-0.99 made many positions tie with or beat wins found deeper. For N > 2 the
centred value is therefore halved, which puts it in [-1, 1] with wins and
losses at the ends, the same scale as two-player values. Halving keeps the
order of non-terminal positions.

(Sharing the opponent's gain among the other N - 1 players, i.e.
``-(v - reference) / (N - 1)``, lost clearly in square8 3p Descent games:
mean rank score 0.42 against the old code's 0.58 over 24 games; the form
here was about even on rank score, 0.51 against 0.49, though it won only 7
of the 24 games.)
"""

from __future__ import annotations

import math
from typing import Any

from .inference_evidence import checked_values, record_fallback


def root_value_from_mover_value(
    value: float,
    mover_is_root: bool,
    num_players: int,
    reference: float = 0.0,
) -> float:
    """Value for the root player, given the side-to-move value ``value``.

    Two-player results are exactly ``value`` / ``-value`` (``reference`` is
    ignored), so 2-player search is unchanged. 3-4 player results are in
    [-1, 1], the scale of a finished game's +1 / -1.
    """
    if not math.isfinite(value):
        record_fallback()
        return 0.0
    if num_players <= 2:
        return value if mover_is_root else -value
    if not math.isfinite(reference):
        reference = 0.0
    centered = max(-1.0, min(1.0, (value - reference) / 2.0))
    return centered if mover_is_root else -centered


def mover_value_reference(evaluate: Any, state: Any) -> float:
    """Network side-to-move value of ``state`` (0.0 if it cannot be read).

    ``evaluate`` takes a list of states and returns ``(values, policies)``,
    e.g. ``NeuralNetAI.evaluate_batch``.
    """
    try:
        values, _ = evaluate([state])
        return checked_values(values, 1)[0]
    except Exception:  # noqa: BLE001 - search continues with an unshifted value
        record_fallback()
        return 0.0
