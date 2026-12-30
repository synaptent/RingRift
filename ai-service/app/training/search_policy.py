"""Lossless move names for JSONL and SQLite search distributions.

Use the same identity as the search, before merging visits. Coordinates alone
cannot distinguish different placements, line choices or recovery payments.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

    from app.models import BoardState, GameState, Move


def search_key(move: Move) -> str:
    from app.ai.mcts_tree import policy_move_key
    from app.models import MoveType

    count = getattr(move, "placement_count", None)
    if type(count) is int and count == 0 and getattr(move, "type", None) == MoveType.FORCED_ELIMINATION:
        count = None  # GameEngine offers forced eliminations with a count of 0
    if count is not None and (type(count) is not int or not 1 <= count <= 3):
        raise ValueError("Invalid placement count in search policy")
    return policy_move_key(move)


def _normalized(pairs: Iterable[tuple[str, float]]) -> dict[str, float]:
    # Validate before dropping zeros. Repeated visits to the *same* action
    # add mass. Distinct actions sharing a network slot merge only at export.
    weights: dict[str, list[float]] = {}
    for key, weight in pairs:
        if not isinstance(key, str) or not key:
            raise ValueError("Invalid search policy key")
        if isinstance(weight, bool) or not isinstance(weight, Real):
            raise ValueError("Invalid search policy weight")
        try:
            value = float(weight)
        except OverflowError as exc:
            raise ValueError("Search policy weight exceeds float range") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid search policy weight")
        if value:
            weights.setdefault(key, []).append(value)
    if not weights:
        return {}
    scale = max(max(values) for values in weights.values())
    sums = {k: math.fsum(w / scale for w in values) for k, values in weights.items()}
    total = math.fsum(sums.values())
    return {k: w / total for k, w in sums.items()}


def action_policy(actions: Iterable[Any]) -> dict[str, float]:
    """Convert visit counts from the selected search, never an action-list index."""
    return _normalized((search_key(a.move), a.visit_count) for a in actions)


def _read_visits(ai: Any) -> list[tuple[Move, float]]:
    """Read the optional distribution once. A partial pair must never be saved."""
    get_visits = getattr(ai, "get_visit_distribution", None)
    if get_visits is None:
        return []
    moves, weights = get_visits()
    return list(zip(moves, weights, strict=True))


def visit_policy(ai: Any) -> dict[str, float] | None:
    return _normalized((search_key(move), weight) for move, weight in _read_visits(ai)) or None


def recording_policies(ai: Any, board: BoardState) -> tuple[dict[str, float] | None, dict[int, float] | None]:
    """Produce SQLite search keys and GameRecord policy slots from one snapshot."""
    from app.ai.canonical_move_encoding import encode_move_for_board

    visits = _read_visits(ai)
    named = _normalized((search_key(move), weight) for move, weight in visits)
    if not named:
        return None, None
    indexed: dict[int, float] = {}
    by_key = {search_key(m): m for m, w in visits if w > 0}
    for key, probability in named.items():
        move = by_key[key]
        slot = encode_move_for_board(move, board)
        if slot < 0:
            raise ValueError("Unencodable search policy action")
        # Group aliases by actual board slot, never by the list offset.
        indexed[slot] = indexed.get(slot, 0.0) + probability
    return named, indexed


def record_policy(record: dict[str, Any], policy: dict[str, float]) -> None:
    """MultiTreeMCTS already emits search keys. Mark unsearched moves explicitly."""
    target = _normalized(policy.items())
    if target:
        record["mcts_policy"] = target
    else:
        record["policy_target"] = False


def policy_moves(state: GameState) -> list[Move]:
    """Recover the writer's legal actions from the position before the move.

    RR-CANON-R076 leaves mandatory bookkeeping to the host. Only the
    requirement for this phase may supply a move when the core has none.
    """
    from app.game_engine import GameEngine

    moves = GameEngine.get_valid_moves(state, state.current_player)
    if moves:
        return moves
    requirement = GameEngine.get_phase_requirement(state, state.current_player)
    if requirement is None:
        return []
    return [GameEngine.synthesize_bookkeeping_move(requirement, state)]


def policy_slots(
    choices: Iterable[tuple[Move, int]], *, current_names: bool = False
) -> dict[tuple[str, int | None], int]:
    """Index the legal moves before the turn, keeping legacy names only if unique.

    A historical SQLite move repr supplies the placement count separately.
    Never use the played move's count to infer the alternative moves.
    Omit legacy aliases when a distribution explicitly identifies the current writer.
    """
    from app.ai.mcts_tree import policy_move_key
    from app.training.mcts_labeling import build_move_key

    slots: dict[tuple[str, int | None], int] = {}
    ambiguous: set[tuple[str, int | None]] = set()
    for move, slot in choices:
        keys: list[tuple[str, int | None]] = [(search_key(move), None)]
        if not current_names:
            short = build_move_key(move)
            shifted = policy_move_key(move, shifted_fields=True)
            keys.extend(((shifted, None), (short, None), (short, move.placement_count)))
        for key in keys:
            if slots.setdefault(key, slot) != slot:
                ambiguous.add(key)
    for key in ambiguous:
        del slots[key]
    return slots
