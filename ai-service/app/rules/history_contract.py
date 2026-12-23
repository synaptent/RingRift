"""Canonical phase ↔ move contract shared by history validators and DB writers.

This module is intentionally free of GameReplayDB or engine imports so it can
be used safely from both read‑side tooling (parity, offline validation) and
write‑side paths (GameReplayDB._store_move_conn).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CanonicalPhase = Literal[
    "ring_placement",
    "movement",
    "capture",
    "chain_capture",
    "line_processing",
    "territory_processing",
    "forced_elimination",
    "game_over",  # Terminal phase - no moves should occur, but handle gracefully
]

# Move types that are always valid regardless of phase (meta/terminal moves).
ALWAYS_VALID_MOVE_TYPES: tuple[str, ...] = (
    "resign",
    "timeout",
)


_PHASE_MOVE_CONTRACT: dict[CanonicalPhase, tuple[str, ...]] = {
    "ring_placement": (
        "place_ring",
        "skip_placement",
        # RR‑CANON‑R075: forced no‑op when no placement is possible.
        "no_placement_action",
        # Pie rule (2‑player): Player 2 may swap sides after P1's first placement.
        "swap_sides",
    ),
    "movement": (
        "move_stack",
        "overtaking_capture",
        # RR‑CANON‑R110–R115: recovery action when eligible.
        "recovery_slide",
        # RR-CANON-R115: recovery-eligible players may skip recovery to preserve buried rings.
        "skip_recovery",
        # RR‑CANON‑R075: forced no‑op when no movement/capture is possible.
        "no_movement_action",
    ),
    "capture": (
        "overtaking_capture",
        "skip_capture",
    ),
    "chain_capture": (
        "continue_capture_segment",
    ),
    "line_processing": (
        "process_line",
        "choose_line_option",
        "no_line_action",
        # RR-CANON-R123: line elimination is a separate move
        "eliminate_rings_from_stack",
    ),
    "territory_processing": (
        "choose_territory_option",
        "eliminate_rings_from_stack",
        "skip_territory_processing",
        "no_territory_action",
    ),
    "forced_elimination": (
        "forced_elimination",
    ),
}

_PHASE_ALLOWED_SETS: dict[str, frozenset[str]] = {
    phase: frozenset(moves) for phase, moves in _PHASE_MOVE_CONTRACT.items()
}

_ALWAYS_VALID_MOVE_TYPE_SET: frozenset[str] = frozenset(ALWAYS_VALID_MOVE_TYPES)

_MOVE_TYPE_TO_PHASE: dict[str, str] = {}
for _phase in reversed(list(_PHASE_MOVE_CONTRACT.keys())):
    for _move_type in _PHASE_MOVE_CONTRACT[_phase]:  # type: ignore[literal-required]
        _MOVE_TYPE_TO_PHASE[_move_type] = _phase


def phase_move_contract() -> dict[CanonicalPhase, tuple[str, ...]]:
    """
    Canonical mapping from phase -> allowed move types for recordings.

    This encodes the RR‑CANON‑R070/R075 phase‑to‑MoveType contract at the
    storage level. Moves that do not appear here are treated as
    non‑canonical for parity/recording purposes even if legacy engines
    might still accept them.
    """
    return dict(_PHASE_MOVE_CONTRACT)


def _move_type_to_phase_map() -> dict[str, str]:
    """
    Inverted mapping from move_type -> canonical phase.

    Used to infer phase when the stored phase field is empty (legacy
    recordings that didn't track phase at the Move level). For move types
    that appear in multiple phases (e.g. 'overtaking_capture' in both
    movement and capture), we return the most common/primary phase.
    """
    return dict(_MOVE_TYPE_TO_PHASE)


def derive_phase_from_move_type(move_type: str) -> str:
    """
    Derive the canonical phase for a given move_type.

    Returns empty string if the move_type is not in the canonical contract.
    """
    if not isinstance(move_type, str):
        return ""
    return _MOVE_TYPE_TO_PHASE.get(move_type, "")


@dataclass(frozen=True)
class CanonicalMoveCheckResult:
    """Result of validating a single (phase, move_type) pair."""

    ok: bool
    effective_phase: str
    reason: str | None = None


def validate_canonical_move(phase: str | None, move_type: str) -> CanonicalMoveCheckResult:
    """
    Validate a single (phase, move_type) pair against the canonical contract.

    - If phase is empty/None, we infer it from move_type.
    - If move_type is unknown, or the phase is not canonical, or the pair
      is inconsistent, ok will be False and reason will describe why.
    - Terminal game_over never admits a move.
    """
    raw_phase = (phase or "").strip()

    if raw_phase == "game_over":
        return CanonicalMoveCheckResult(False, raw_phase, "move_after_game_over")

    if move_type in _ALWAYS_VALID_MOVE_TYPE_SET:
        if not raw_phase:
            return CanonicalMoveCheckResult(
                ok=False,
                effective_phase="",
                reason=f"missing_phase_for_meta_move:{move_type}",
            )
        if raw_phase not in _PHASE_ALLOWED_SETS:
            return CanonicalMoveCheckResult(
                ok=False,
                effective_phase=raw_phase,
                reason=f"non_canonical_phase:{raw_phase}",
            )
        return CanonicalMoveCheckResult(ok=True, effective_phase=raw_phase, reason=None)

    eff_phase = raw_phase or derive_phase_from_move_type(move_type)

    if not eff_phase:
        return CanonicalMoveCheckResult(
            ok=False,
            effective_phase="",
            reason=f"non_canonical_move_type:{move_type}",
        )

    allowed = _PHASE_ALLOWED_SETS.get(eff_phase)
    if allowed is None:
        return CanonicalMoveCheckResult(
            ok=False,
            effective_phase=eff_phase,
            reason=f"non_canonical_phase:{eff_phase}",
        )

    if move_type not in allowed:
        return CanonicalMoveCheckResult(
            ok=False,
            effective_phase=eff_phase,
            reason=f"phase_move_mismatch:{eff_phase}:{move_type}",
        )

    return CanonicalMoveCheckResult(ok=True, effective_phase=eff_phase, reason=None)
