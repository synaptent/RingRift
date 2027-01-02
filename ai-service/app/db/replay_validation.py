"""Replay reconstruction helpers for GameReplayDB."""

from __future__ import annotations

import os
import sqlite3
import zlib
from contextlib import closing, contextmanager, suppress
from pathlib import Path

from app.db.replay_serialization import _deserialize_move
from app.models import GameState, Move


def closed_snapshot_path(path: Path) -> Path:
    """Reject uncheckpointed writes. The caller must supply a quiescent copy."""
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError("Replay inspection requires a regular SQLite database file")
    bases = (resolved,) if path == resolved else (path, resolved)
    for base in bases:
        for suffix in ("-wal", "-journal"):
            journal = Path(f"{base}{suffix}")
            if not os.path.lexists(journal):
                continue
            try:
                if not journal.is_file() or journal.stat().st_size:
                    raise ValueError(
                        "Replay inspection requires a closed database without pending writes"
                    )
            except OSError as exc:
                raise ValueError(
                    "Replay inspection requires a closed database without pending writes"
                ) from exc
    return resolved


class ReplayIntegrityError(ValueError):
    """A saved position cannot be proved from its stored action prefix."""


def apply_recorded_action(state: GameState, move: Move, number: int) -> GameState:
    """Validate the live actor and phase before legacy trace coercion runs."""
    from app.game_engine import GameEngine
    from app.rules import recorded_departure
    from app.rules.history_contract import validate_canonical_move

    if move.move_number != number:
        raise ReplayIntegrityError(f"Wrong action number or player at move {number}")
    state = GameEngine.before_last_player_win(state)
    if recorded_departure.enabled(state) and move.type in recorded_departure.TYPES:
        if not recorded_departure.valid(state, move):
            raise ReplayIntegrityError(f"Illegal departure action at move {number}")
        try:
            return GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
        except (ValueError, RuntimeError, KeyError, IndexError, TypeError, AssertionError) as exc:
            raise ReplayIntegrityError(f"Illegal action at move {number}") from exc

    phase = state.current_phase.value
    if move.player != state.current_player:
        raise ReplayIntegrityError(f"Wrong action number or player at move {number}")
    if (move.phase is not None and move.phase != phase) or not validate_canonical_move(
        phase, move.type.value
    ).ok:
        raise ReplayIntegrityError(f"Wrong phase or action at move {number}")
    # Trace mode leaves mandatory decisions explicit. Supplying the actual
    # phase keeps the old missing-phase heuristic from inventing a transition.
    checked = move if move.phase else move.model_copy(update={"phase": phase})
    try:
        return GameEngine.apply_move(state, checked, trace_mode=True, recorded_replay=True)
    except (ValueError, RuntimeError, KeyError, IndexError, TypeError, AssertionError) as exc:
        raise ReplayIntegrityError(f"Illegal action at move {number}") from exc


class ReplayValidationMixin:
    """Replay reconstruction and legacy phase-injection helpers."""

    @contextmanager
    def _snapshot_conn(self):
        uri = self._db_path.as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            yield conn

    def _cache_table_columns(self, conn: sqlite3.Connection) -> None:
        # table_info returns no rows for absent tables, including legacy schemas.
        self._schema_columns = {row[1] for row in conn.execute("PRAGMA table_info(games)")}
        self._game_moves_columns = {row[1] for row in conn.execute("PRAGMA table_info(game_moves)")}
        # An invalid UTF-8 TEXT cell otherwise aborts SQLite's entire cursor
        # before the per-game JSON validator can report it. A BLOB cast in a
        # UTF-16 database would expose UTF-16 bytes, so let SQLite transcode there.
        utf8 = conn.execute("PRAGMA encoding").fetchone()[0] == "UTF-8"
        self._move_json_field = "CAST(move_json AS BLOB) AS move_json" if utf8 else "move_json"
        self._inline_fields = "moves"
        self._metadata_fields = "*"
        self._inline_metadata_keys = None
        if utf8 and "moves" in self._schema_columns:
            # SELECT * would decode a damaged legacy copy even when normalized
            # moves take precedence. Preserve every other field and storage type.
            columns = conn.execute("SELECT * FROM games LIMIT 0").description
            self._inline_metadata_keys = [column[0] for column in columns]
            value = "CASE WHEN typeof(moves)='text' THEN CAST(moves AS BLOB) ELSE moves END AS moves"
            fields = [
                value if name == "moves" else '"' + name.replace('"', '""') + '"'
                for name in self._inline_metadata_keys
            ]
            self._metadata_fields = ", ".join([*fields, "typeof(moves)"])
            self._inline_fields = value + ", typeof(moves)"

    def _inline_value(self, row: sqlite3.Row) -> str | bytes | int | float | None:
        value = row["moves"]
        if self._inline_metadata_keys is not None and row[-1] == "text":
            return value.decode("utf-8")
        return value

    def _game_metadata(self, row: sqlite3.Row) -> dict:
        if self._inline_metadata_keys is None:
            return dict(row)
        # The final expression is the storage type, not a metadata field.
        metadata = dict(zip(self._inline_metadata_keys, row[:-1], strict=True))
        # Keep unreadable bytes for inspection. Only a move read can reject this game.
        with suppress(UnicodeDecodeError):
            metadata["moves"] = self._inline_value(row)
        return metadata

    def get_state_at_move(
        self,
        game_id: str,
        move_number: int,
        auto_inject: bool | None = None,
    ) -> GameState | None:
        """Reconstruct state at a specific move number."""
        if auto_inject is None:
            auto_inject = not self._enforce_canonical_history

        from app.game_engine import GameEngine

        if auto_inject:
            state = self.get_initial_state(game_id)
            if state is None or move_number < 0:
                return state
            for move in self.get_moves(game_id, start=0, end=move_number + 1):
                state = self._auto_inject_before_move(state, move)
                state = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
            return state

        metadata = self.get_game_metadata(game_id)
        if metadata is None:
            return None
        try:
            state = self.get_initial_state(game_id, allow_default=False)
        except (ValueError, TypeError, OSError, EOFError, zlib.error) as exc:
            raise ReplayIntegrityError("Unreadable initial state") from exc
        if (
            state is None
            or state.board.type.value != metadata["board_type"]
            or len(state.players) != metadata["num_players"]
        ):
            raise ReplayIntegrityError("Missing or mismatched initial state")
        if move_number < 0:
            return state
        if not self._has_move_json_column:
            raise ReplayIntegrityError("Missing canonical action data at move 1")

        # The SQL cursor is zero-based. The payload and user-visible action
        # numbers are one-based. Stop at the first gap even for partial reads.
        with self._get_conn() as conn:
            rows = conn.execute(
                f"SELECT move_number, player, phase, move_type, {self._move_json_field} FROM game_moves "
                "WHERE game_id=? AND move_number BETWEEN 0 AND ? ORDER BY move_number",
                (game_id, move_number),
            ).fetchall()
        for index in range(move_number + 1):
            number = index + 1
            if index >= len(rows) or rows[index]["move_number"] != index:
                raise ReplayIntegrityError(f"Missing move {number}")
            row = rows[index]
            try:
                move = _deserialize_move(row["move_json"])
            except (ValueError, TypeError) as exc:
                raise ReplayIntegrityError(f"Unreadable move {number}") from exc
            if (
                move.player != row["player"]
                or move.type.value != row["move_type"]
                or state.current_phase.value != row["phase"]
            ):
                raise ReplayIntegrityError(f"Contradictory metadata at move {number}")
            state = apply_recorded_action(state, move, number)
        return state

    def get_state_at_move_legacy(
        self,
        game_id: str,
        move_number: int,
    ) -> GameState | None:
        """Legacy replay helper that always enables phase injection."""
        return self.get_state_at_move(game_id, move_number, auto_inject=True)

    def _get_game_move_count(self, game_id: str) -> int:
        """Get total number of moves recorded for a game."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) as count FROM game_moves WHERE game_id = ?",
                (game_id,),
            ).fetchone()
            return row["count"] if row else 0

    def _is_move_redundant_for_phase(self, state: GameState, move: Move) -> bool:
        """Check if a bookkeeping move is redundant for the current phase."""
        current_phase = (
            state.current_phase.value
            if hasattr(state.current_phase, "value")
            else str(state.current_phase)
        )
        move_type = move.type.value if hasattr(move.type, "value") else str(move.type)
        valid_phases = {
            "no_placement_action": ("ring_placement",),
            "no_movement_action": ("movement", "capture", "chain_capture"),
            "no_line_action": ("line_processing",),
            "no_territory_action": ("territory_processing",),
        }
        return move_type in valid_phases and current_phase not in valid_phases[move_type]

    def _auto_inject_before_move(self, state: GameState, next_move: Move) -> GameState:
        """Delegate legacy bookkeeping injection before replaying a move."""
        from app.rules.legacy import auto_inject_before_move

        return auto_inject_before_move(state, next_move)

    def _auto_inject_no_action_moves(self, state: GameState) -> GameState:
        """Delegate legacy NO_LINE_ACTION/NO_TERRITORY_ACTION injection."""
        from app.rules.legacy import auto_inject_no_action_moves

        return auto_inject_no_action_moves(state)
