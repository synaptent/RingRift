"""Decide which stored moves may provide a policy target during training export.

Under ``--policy-targets all`` (the default), export keeps its legacy behavior:
every move without stored search probabilities teaches the played move as a
one-hot target. Under ``--policy-targets search``, only moves backed by real
search decisions provide a policy target; all other positions stay in the NPZ
with an empty policy target so they still teach the value head.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

POLICY_TARGETS_ALL = "all"
POLICY_TARGETS_SEARCH = "search"
POLICY_TARGETS_CHOICES = (POLICY_TARGETS_ALL, POLICY_TARGETS_SEARCH)

VALID_MOVE_ORIGINS = frozenset({"search", "random", "fallback", "forced", "drawn"})
UNMARKED_PLAYED_MOVE_SELECTIONS = frozenset({"hybrid-search", "maxn-search"})

USE_SEARCH_PROBS = "search_probs"
USE_PLAYED_MOVE = "played_move"
USE_NONE = "none"

BAD_ORIGINS_WRONG_LENGTH = "wrong_length"
BAD_ORIGINS_UNKNOWN_WORD = "unknown_word"
_BAD_ORIGINS_PRIORITY = {
    BAD_ORIGINS_WRONG_LENGTH: 0,
    BAD_ORIGINS_UNKNOWN_WORD: 1,
}


def validate_move_origins(
    metadata: Mapping[str, Any] | None,
    move_count: int,
) -> tuple[tuple[str, ...] | None, str | None]:
    """Validate optional per-move ``move_origins`` marks in ``metadata_json``.

    Returns ``(origins, problem)``:
    - ``(None, None)`` when ``move_origins`` is absent or ``None``.
    - ``(tuple_of_words, None)`` when present and valid.
    - ``(None, problem)`` when present but malformed (wrong length or unknown word).
    """
    if not metadata or "move_origins" not in metadata or metadata["move_origins"] is None:
        return None, None
    raw = metadata["move_origins"]
    if not isinstance(raw, (list, tuple)) or len(raw) != move_count:
        return None, BAD_ORIGINS_WRONG_LENGTH
    for word in raw:
        if not isinstance(word, str) or word not in VALID_MOVE_ORIGINS:
            return None, BAD_ORIGINS_UNKNOWN_WORD
    return tuple(raw), None


def select_move_target(
    origin: str | None,
    *,
    has_search_probs: bool,
    move_selection: str | None = None,
) -> tuple[str, str]:
    """Apply the ``--policy-targets search`` rule (first matching row wins).

    Returns ``(action, reason)`` where ``action`` is one of ``USE_SEARCH_PROBS``,
    ``USE_PLAYED_MOVE``, or ``USE_NONE``.
    """
    if origin == "fallback":
        return USE_NONE, "fallback"
    if has_search_probs and origin in (None, "search", "random"):
        return USE_SEARCH_PROBS, "search_probs"
    if origin == "search":
        return USE_PLAYED_MOVE, "search_played"
    if origin in ("random", "forced", "drawn"):
        return USE_NONE, origin
    selection = move_selection.strip() if isinstance(move_selection, str) else ""
    if origin is None and selection in UNMARKED_PLAYED_MOVE_SELECTIONS:
        return USE_PLAYED_MOVE, "unmarked_search_played"
    return USE_NONE, "unmarked_other"


def resolve_bad_move_origins(reasons: set[str]) -> str:
    """Pick a deterministic reason when copies of one unaccepted game fail differently."""
    return min(reasons, key=lambda name: (_BAD_ORIGINS_PRIORITY.get(name, 99), name))


def move_targets_report(
    reason_counts: Mapping[str, int],
    bad_marks_counts: Mapping[str, int] | None = None,
) -> str:
    """Format a one-line summary of ``--policy-targets search`` counts."""
    kept_keys = ("search_probs", "search_played", "unmarked_search_played")
    kept = sum(reason_counts.get(k, 0) for k in kept_keys)
    total = sum(reason_counts.values())
    detail = ", ".join(f"{reason} {count}" for reason, count in Counter(reason_counts).most_common())
    parts = [f"Policy targets (search): kept {kept} of {total} positions" + (f" ({detail})" if detail else "")]
    if bad_marks_counts:
        bad_total = sum(bad_marks_counts.values())
        bad_detail = ", ".join(f"{reason} {count}" for reason, count in Counter(bad_marks_counts).most_common())
        parts.append(f"bad move_origins left out {bad_total} games ({bad_detail})")
    return ". ".join(parts)
