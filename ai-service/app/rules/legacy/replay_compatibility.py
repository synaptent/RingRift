"""Legacy replay compatibility layer for RingRift AI service.

This module provides functions for replaying games that were recorded under
previous versions of the rules engine. It attempts canonical replay first,
falling back to legacy handling when necessary.

Usage:
    from app.rules.legacy import replay_with_legacy_fallback, requires_legacy_replay

    # Check if a game needs legacy handling
    if requires_legacy_replay(game_record, schema_version=5):
        # Use legacy fallback
        result = replay_with_legacy_fallback(game_record)

Design Goals:
    1. Canonical rules are always tried first
    2. Legacy fallback is logged with deprecation warnings
    3. Games using legacy replay are tracked for future migration
"""

from __future__ import annotations

import copy
import logging
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, SupportsInt

ReplayRecord = dict[str, object]

if TYPE_CHECKING:
    from app.models import GameState, Move

logger = logging.getLogger(__name__)

# Schema versions that definitely require legacy handling
# Games from these versions may have bugs/differences that canonical rules reject
LEGACY_SCHEMA_VERSIONS: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6, 7})

# Schema version where hex geometry changed (radius 10 -> 12)
HEX_GEOMETRY_CHANGE_VERSION: int = 8

# Current canonical schema version
CANONICAL_SCHEMA_VERSION: int = 9


@dataclass
class ReplayResult:
    """Result of a game replay attempt."""

    success: bool
    final_state: GameState | None
    used_legacy: bool
    error_message: str | None = None
    warnings: list[str] | None = None


def _move_type_names(record: ReplayRecord) -> list[str]:
    """Read flat move fields and the nested payload from get_move_records."""
    names = []
    for source in (record, record.get("move")):
        if isinstance(source, dict):
            for key in ("move_type", "type", "moveType"):
                value = source.get(key)
                if value is not None and value != "":
                    # MoveType is a str enum. str(value) includes its class name.
                    names.append(value if isinstance(value, str) else str(value))
    return names


def _old_hex_geometry(initial: object, board_type: object) -> bool:
    if not isinstance(initial, dict):
        return False
    board = initial.get("board")
    if not isinstance(board, dict):
        return False
    kind = board_type or initial.get("board_type") or initial.get("boardType") or board.get("type")
    positions = board.get("positions") or board.get("cells") or {}
    return kind in ("hexagonal", "hex8") and len(positions) == 331


def requires_legacy_replay(
    game_record: ReplayRecord,
    schema_version: int | None = None,
    board_type: str | None = None,
) -> bool:
    """Determine if a game record requires legacy replay handling.

    Args:
        game_record: Game record dictionary from replay database
        schema_version: Database schema version (if known)
        board_type: Board type string (e.g., 'hexagonal', 'square8')

    Returns:
        True if the game likely needs legacy replay handling

    Detection heuristics:
        1. Old schema versions (< 8) may have move format differences
        2. Hexagonal games from before geometry change need legacy handling
        3. Games with legacy move types need conversion
    """
    # Old schema versions
    if schema_version is not None and schema_version in LEGACY_SCHEMA_VERSIONS:
        logger.debug(f"LEGACY_REPLAY: Game from schema v{schema_version} requires legacy handling")
        return True

    if _old_hex_geometry(game_record.get("initial_state"), board_type or game_record.get("board_type")):
        return True

    # Check for legacy move types in move history
    moves = game_record.get("moves", [])
    if isinstance(moves, (list, tuple)) and moves:
        from app.rules.legacy.move_type_aliases import is_legacy_move_type

        for move in moves[:10]:  # Check first 10 moves
            if isinstance(move, dict):
                for name in _move_type_names(move):
                    if is_legacy_move_type(name):
                        logger.debug("LEGACY_REPLAY: Detected legacy move type '%s'", name)
                        return True

    return False


def replay_with_legacy_fallback(
    game_record: ReplayRecord,
    schema_version: int | None = None,
    strict: bool = False,
) -> ReplayResult:
    """Replay current records directly, converting older formats only when needed.

    A compatibility result describes the replay path, never training eligibility.
    Read actions once so an alias late in an iterator cannot lose the prefix.
    An invalid action fails the whole replay. With strict=True it raises.
    """
    old_schema = schema_version in LEGACY_SCHEMA_VERSIONS
    warnings = [f"Legacy schema v{schema_version}"] if old_schema else []
    try:
        final_state = _replay_record(game_record, old_schema, warnings)
    except Exception as exc:
        _replay_metrics.record_failure()
        error = f"Game replay failed: {exc}"
        logger.error("LEGACY_FALLBACK_FAILED: %s", error)
        if strict:
            raise ValueError(error) from exc
        return ReplayResult(False, None, bool(warnings), error, [*warnings, error])

    if not warnings:
        _replay_metrics.record_canonical()
        return ReplayResult(True, final_state, False)

    _replay_metrics.record_legacy(f"schema_v{schema_version}" if old_schema else "fallback")
    logger.warning("LEGACY_REPLAY_USED: %s", warnings[0])
    return ReplayResult(True, final_state, True, warnings=warnings)


def _opening(record: ReplayRecord, warnings: list[str]) -> GameState:
    from app.models import BoardType, GameState
    from app.rules.legacy.state_normalization import normalize_legacy_state
    from app.training.initial_state import create_initial_state

    initial = copy.deepcopy(record.get("initial_state"))
    if isinstance(initial, GameState):
        return initial
    if initial is not None:
        if not isinstance(initial, dict) or not {"board", "players"}.issubset(initial):
            raise ValueError("Invalid initial_state")
        if _old_hex_geometry(initial, record.get("board_type")):
            warnings.append("Legacy hex geometry")
        # Python-mode model dumps contain enums. Normalizing those as strings
        # first would turn GameStatus.ACTIVE into the invalid "gamestatus.active".
        try:
            return GameState.model_validate(initial)
        except ValueError:
            warnings.append("Applied legacy state normalization")
            return GameState.model_validate(normalize_legacy_state(initial))

    board = record.get("board_type", "square8")
    count = record.get("num_players", 2)
    if not isinstance(count, (SupportsInt, str, bytes, bytearray)):
        raise ValueError("Invalid player count")
    players = int(count)
    if not 2 <= players <= 4:
        raise ValueError("Invalid player count")
    board_type = board if isinstance(board, BoardType) else BoardType(str(board).lower())
    return create_initial_state(board_type=board_type, num_players=players)


def _read_move(data: object, index: int, player: int, warnings: list[str]) -> Move:
    from app.models import GamePhase, Move
    from app.rules.legacy.move_type_aliases import LEGACY_TO_CANONICAL_MOVE_TYPE

    if isinstance(data, Move):
        if data.type.value.upper() not in LEGACY_TO_CANONICAL_MOVE_TYPE:
            return data.model_copy(deep=True)
        data = data.model_dump(mode="json")
    if not isinstance(data, dict):
        raise ValueError(f"Invalid move at index {index}")
    payload = data.get("move", data)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid move payload at index {index}")
    if "player" in data and "player" in payload and str(data["player"]) != str(payload["player"]):
        raise ValueError(f"Conflicting move players at index {index}")

    # Pydantic accepts some old move names and ignores old position keys.
    # Send those through conversion even when the payload would parse.
    names = _move_type_names(data)
    name = payload.get("type")
    if (
        isinstance(name, str)
        and name.islower()
        and name.upper() not in LEGACY_TO_CANONICAL_MOVE_TYPE
        and all(other == name for other in names)
        and {"player", "id"}.issubset(payload)
        and (payload.get("phase") is None or payload["phase"] in tuple(GamePhase))
        and not {"from_position", "to_position", "target_position"}.intersection(payload)
    ):
        return Move.model_validate(payload)
    if not warnings:
        warnings.append(f"Converted legacy move at index {index}")
    return _coerce_legacy_move(payload, names, index, data.get("player", player))


def _replay_record(record: ReplayRecord, old_schema: bool, warnings: list[str]) -> GameState:
    from app.db.replay_validation import ReplayIntegrityError, apply_recorded_action
    from app.game_engine import GameEngine
    from app.models import GameStatus

    state = _opening(record, warnings)
    moves = record.get("moves", [])
    if not isinstance(moves, Iterable) or isinstance(moves, (str, bytes, bytearray, Mapping)):
        raise ValueError("Expected a sequence of moves")

    # Standalone continuations keep the opening's action count. A complete
    # GameReplayDB record starts its own numbering even for a fork. Pick the
    # origin once so a later change of row format cannot restart the sequence.
    offset = len(state.move_history)
    for index, row in enumerate(moves):
        if isinstance(row, dict) and "move" in row:
            # Match the DB reader before an old last-player win is rewound.
            # Row offsets are zero-based and the actions themselves one-based.
            if index == 0 and row.get("moveNumber", row.get("move_number")) == 0:
                offset = 0
            if not old_schema and (
                any(row[key] != offset + index for key in ("moveNumber", "move_number") if key in row)
                or row.get("phase") not in (None, state.current_phase.value)
            ):
                raise ValueError(f"Contradictory metadata at index {index}")
        move = _read_move(row, index, state.current_player, warnings)
        number = offset + index + 1
        if move.move_number is None:
            move = move.model_copy(update={"move_number": number})
            if not warnings:
                warnings.append(f"Inferred legacy move number at index {index}")
        if old_schema:
            # Versions 1–7 predate today's phase and sequence conventions.
            state = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
            continue

        if state.game_status in (GameStatus.COMPLETED, GameStatus.ABANDONED):
            state = GameEngine.before_last_player_win(state)
            if state.game_status != GameStatus.ACTIVE:
                raise ValueError(f"Cannot apply move at index {index} after the game ended")
            if not warnings:
                warnings.append("Continued an old last-player recording")

        # Recorded replay also accepts these two pre-R075 skip spellings.
        if not warnings and (
            GameEngine._is_legacy_blocked_skip(state, move)
            or GameEngine._is_legacy_no_slide_skip_recovery(state, move)
        ):
            warnings.append(f"Replayed a legacy blocked skip at index {index}")

        # Never retry a contradictory current record via trace mode: it can
        # change the player and phase to match the action rather than the board.
        try:
            state = apply_recorded_action(state, move, number)
        except ReplayIntegrityError as exc:
            raise ValueError(f"Invalid move at index {index}: {exc.__cause__ or exc}") from exc
    return state


def _coerce_legacy_move(
    move_data: dict[str, object],
    raw_names: list[str],
    index: int,
    default_player: object,
) -> Move:
    """Normalize old names without overlaying a database row's storage offset."""
    from app.models import Move, MoveType
    from app.rules.legacy.move_type_aliases import convert_legacy_move_type
    from app.rules.legacy.state_normalization import normalize_legacy_state

    names = {convert_legacy_move_type(name, warn=False) for name in raw_names}
    if not names:
        raise ValueError(f"Missing move type at index {index}")
    if len(names) != 1:
        raise ValueError(f"Conflicting move types at index {index}")
    name = names.pop()
    try:
        move_type = MoveType(name)
    except ValueError as exc:
        raise ValueError(f"Unknown move type {name!r} at index {index}") from exc

    payload = copy.deepcopy(move_data)
    normalize_legacy_state(payload)
    payload["id"] = str(move_data.get("id") or f"legacy-{index + 1}")
    payload["type"] = move_type
    payload.setdefault("player", default_player)

    if "from_pos" not in payload and "from" not in payload and "from_position" in move_data:
        payload["from_pos"] = move_data["from_position"]
    if "to" not in payload and "to_position" in move_data:
        payload["to"] = move_data["to_position"]
    if "capture_target" not in payload and "captureTarget" not in payload and "target_position" in move_data:
        payload["capture_target"] = move_data["target_position"]
    return Move.model_validate(payload)


# =============================================================================
# Legacy Replay Metrics Tracking
# =============================================================================


@dataclass
class LegacyReplayMetrics:
    """Thread-safe metrics for legacy replay tracking."""

    legacy_replays: int = 0
    canonical_replays: int = 0
    fallback_replays: int = 0  # Started canonical, fell back to legacy
    failed_replays: int = 0
    legacy_by_reason: dict[str, int] = field(default_factory=dict)
    last_reset: str = field(default_factory=lambda: datetime.now().isoformat())
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_canonical(self) -> None:
        """Record a successful canonical replay."""
        with self._lock:
            self.canonical_replays += 1

    def record_legacy(self, reason: str = "unknown") -> None:
        """Record a legacy replay with reason."""
        with self._lock:
            self.legacy_replays += 1
            if reason == "fallback":
                self.fallback_replays += 1
            self.legacy_by_reason[reason] = self.legacy_by_reason.get(reason, 0) + 1

    def record_fallback(self) -> None:
        """Record a fallback from canonical to legacy."""
        self.record_legacy("fallback")

    def record_failure(self) -> None:
        """Record a failed replay attempt."""
        with self._lock:
            self.failed_replays += 1

    def to_dict(self) -> dict[str, object]:
        """Export metrics as dictionary."""
        with self._lock:
            total = self.canonical_replays + self.legacy_replays
            return {
                "legacy_replays_total": self.legacy_replays,
                "canonical_replays_total": self.canonical_replays,
                "fallback_replays": self.fallback_replays,
                "failed_replays": self.failed_replays,
                "legacy_fallback_rate": (self.legacy_replays / total if total > 0 else 0.0),
                "legacy_by_reason": dict(self.legacy_by_reason),
                "last_reset": self.last_reset,
                "total_replays": total,
            }

    def reset(self) -> None:
        """Reset all counters."""
        with self._lock:
            self.legacy_replays = 0
            self.canonical_replays = 0
            self.fallback_replays = 0
            self.failed_replays = 0
            self.legacy_by_reason.clear()
            self.last_reset = datetime.now().isoformat()


# Global metrics instance
_replay_metrics = LegacyReplayMetrics()


def get_legacy_replay_stats() -> dict[str, object]:
    """Get statistics about legacy replay usage.

    Returns:
        Dictionary with legacy replay statistics
    """
    return _replay_metrics.to_dict()


def reset_legacy_replay_stats() -> None:
    """Reset legacy replay statistics."""
    _replay_metrics.reset()
    logger.info("LEGACY_REPLAY_STATS: Metrics reset")
