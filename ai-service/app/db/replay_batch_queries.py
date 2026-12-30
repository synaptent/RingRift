"""Batch and legacy replay query helpers for GameReplayDB."""

from __future__ import annotations

import json
import logging
import sqlite3
import zlib
from gzip import BadGzipFile
from typing import Any

from pydantic import ValidationError

from app.models import BoardType, GameState, Move

from .replay_serialization import (
    UnreadableInitialStateError,
    _decompress_json,
    _deserialize_move,
    _deserialize_state,
    _move_from_columns,
    _parse_inline_moves,
    _short_reason,
    _why_no_moves,
)

logger = logging.getLogger("app.db.game_replay")

_SQL_IN_CHUNK_SIZE = 500


def _iter_chunks(items: list[str], chunk_size: int = _SQL_IN_CHUNK_SIZE):
    """Yield bounded slices to stay under SQLite's variable limit (999 on older builds)."""
    for idx in range(0, len(items), chunk_size):
        yield items[idx : idx + chunk_size]


def _opening_rows(conn: sqlite3.Connection, table: str, fields: str, ids: list[str]):
    """Use fixed schema expressions and bind the requested IDs in bounded groups."""
    for chunk in _iter_chunks(ids):
        # SQLite may store "7" as an integer. Return the caller's key even when
        # the table applies numeric affinity or a case-insensitive collation.
        values = ",".join(["(?)"] * len(chunk))
        yield from conn.execute(
            f"WITH requested(id) AS (VALUES {values}) "
            f"SELECT requested.id, {fields} FROM requested JOIN {table} ON {table}.game_id = requested.id",
            chunk,
        )


class ReplayBatchQueriesMixin:
    """Batch-access helpers shared by GameReplayDB."""

    def _replay_exclusions(self, *, exclude_non_canonical: bool, exclude_training_excluded: bool) -> list[str]:
        # Use the cached schema so older databases can omit either column.
        columns = self._schema_columns or set()
        conditions = []
        if exclude_non_canonical and "parity_status" in columns:
            conditions.append("COALESCE(parity_status, 'pending') != 'non_canonical_history'")
        if exclude_training_excluded and "excluded_from_training" in columns:
            conditions.append("COALESCE(excluded_from_training, 0) = 0")
        return conditions

    def query_replay_ids(self, *, selected: set[str] | None = None, limit: int = 0) -> list[str]:
        """Snapshot eligible IDs newest first, applying a positive limit after selection.

        Finish the single read before replaying. Never keep a database cursor open
        during the TypeScript subprocess or load game metadata and inline moves.
        """
        conditions = self._replay_exclusions(exclude_non_canonical=True, exclude_training_excluded=True)
        where = " AND ".join(conditions) or "1=1"
        ids = []
        with self._get_conn() as conn:
            for (game_id,) in conn.execute(f"SELECT game_id FROM games WHERE {where} ORDER BY created_at DESC"):
                if selected is not None and game_id not in selected:
                    continue
                ids.append(game_id)
                if limit > 0 and len(ids) == limit:
                    break
        return ids

    def get_initial_states_batch(
        self, game_ids: list[str]
    ) -> dict[str, GameState | None]:
        """Return None for unavailable openings. Report damaged games separately."""
        return self._read_initial_states(game_ids, allow_default=True, strict=False)

    def _read_initial_states(
        self, game_ids: list[str], *, allow_default: bool, strict: bool
    ) -> dict[str, GameState | None]:
        """Share schema detection, decoding and legacy fallback with single-game reads."""
        states: dict[str, GameState | None] = dict.fromkeys(game_ids)
        if not states:
            return states

        unreadable: dict[str, str] = {}

        def invalid(game_id: str, exc: Exception) -> None:
            # Don't put the contents of the recording in logs or validation summaries.
            reason = f"Unreadable initial state for game {game_id} ({type(exc).__name__})"
            if strict:
                raise UnreadableInitialStateError(reason) from exc
            states[game_id] = None
            unreadable[game_id] = reason

        with self._get_conn() as conn:
            columns = {row[1].lower() for row in conn.execute("PRAGMA table_info(game_initial_state)")}
            if columns:
                # Older archives used state_json or omitted the compression flag.
                payload = "initial_state_json" if "initial_state_json" in columns else "state_json"
                # Invalid UTF-8 in either TEXT cell would terminate SQLite's
                # result iterator before we could isolate the affected game.
                flag = "0"
                if "compressed" in columns:
                    flag = (
                        "CASE WHEN compressed IS NULL OR compressed IN (0, '0') THEN 0 "
                        "WHEN compressed IN (1, '1') THEN 1 ELSE -1 END"
                    )
                fields = f"CAST({payload} AS BLOB), {flag}"
                for game_id, data, compressed in _opening_rows(conn, "game_initial_state", fields, list(states)):
                    if states[game_id] is not None or game_id in unreadable:
                        invalid(game_id, ValueError("Multiple recorded openings"))
                        continue
                    try:
                        if compressed == 1:
                            data = _decompress_json(data)
                        elif compressed != 0:
                            raise ValueError("Unknown opening compression")
                        states[game_id] = _deserialize_state(data)
                    except (ValueError, TypeError, BadGzipFile, EOFError, zlib.error, RecursionError) as exc:
                        invalid(game_id, exc)

            # A damaged row is evidence of an actual opening. Never replace it
            # with the empty board used for old games with no recorded opening.
            if allow_default and not getattr(self, "_read_only_snapshot", False):
                missing = [gid for gid, state in states.items() if state is None and gid not in unreadable]
                if missing:
                    from app.training.initial_state import create_initial_state

                    for game_id, board, players in _opening_rows(conn, "games", "board_type, num_players", missing):
                        try:
                            board_type = BoardType(board) if board else BoardType.SQUARE8
                            states[game_id] = create_initial_state(board_type=board_type, num_players=players)
                        except (ValueError, TypeError) as exc:
                            invalid(game_id, exc)

        if unreadable:
            self.unreadable_games.update(unreadable)
            logger.warning(
                "%s: left out %d games with unreadable initial states, such as %s",
                self._db_path, len(unreadable), next(iter(unreadable.values())),
            )
        return states

    def _query_games_to_read(self, filters: dict[str, Any]) -> list[dict]:
        """Query games for an iterator, at most 10,000 unless the filters have a limit.

        With require_moves the query drops games without rows in game_moves. Those that
        should have moves are added to unreadable_games here, so that they are counted.
        """
        filters = {"limit": 10000, **filters}
        games = self.query_games(**filters)
        if filters.get("require_moves") and "total_moves" in (self._schema_columns or set()):
            with self._get_conn() as conn:
                without_rows = {
                    row[0]
                    for row in conn.execute(
                        "SELECT game_id FROM games WHERE total_moves > 0 AND NOT EXISTS "
                        "(SELECT 1 FROM game_moves m WHERE m.game_id = games.game_id)"
                    )
                }
            if without_rows:
                wanted = self.query_games(**{**filters, "require_moves": False})
                game_ids = [g["game_id"] for g in wanted if g["game_id"] in without_rows]
                for i in range(0, len(game_ids), 1000):
                    self.get_moves_batch(game_ids[i:i + 1000])
        return games

    def get_moves_batch(self, game_ids: list[str]) -> dict[str, list[Move]]:
        """Get moves for multiple games in a single query.

        A game whose moves can't be read is left out of the result, logged, and kept
        with the reason in unreadable_games. That includes a game that should have moves but
        has none. A game with 0 moves has an empty list.
        """
        if not game_ids:
            return {}

        unique_ids = list(dict.fromkeys(game_ids))
        results: dict[str, list[Move]] = {game_id: [] for game_id in unique_ids}
        unreadable: dict[str, str] = {}
        with self._get_conn() as conn:
            if self._has_move_json_column:
                for chunk in _iter_chunks(unique_ids):
                    placeholders = ",".join("?" * len(chunk))
                    rows = conn.execute(
                        f"""
                        SELECT game_id, move_json
                        FROM game_moves
                        WHERE game_id IN ({placeholders})
                        ORDER BY game_id, move_number
                        """,
                        chunk,
                    ).fetchall()
                    for row in rows:
                        if row["game_id"] in unreadable:
                            continue
                        try:
                            results[row["game_id"]].append(_deserialize_move(row["move_json"]))
                        except ValidationError as exc:
                            unreadable[row["game_id"]] = _short_reason(exc)
            elif self._has_column_schema:
                for chunk in _iter_chunks(unique_ids):
                    placeholders = ",".join("?" * len(chunk))
                    rows = conn.execute(
                        f"""
                        SELECT game_id, move_number, player, position_q, position_r, move_type
                        FROM game_moves
                        WHERE game_id IN ({placeholders})
                        ORDER BY game_id, move_number
                        """,
                        chunk,
                    ).fetchall()

                    for row in rows:
                        game_id = row["game_id"]
                        if game_id in unreadable:
                            continue
                        move = _move_from_columns(row)
                        if move is not None:
                            results[game_id].append(move)
                        else:
                            unreadable[game_id] = (
                                f"move {row['move_number']} has no usable type, player or position"
                            )

            games_without_moves = [game_id for game_id in unique_ids if not results[game_id] and game_id not in unreadable]
            if games_without_moves:
                self._get_moves_batch_from_inline_json(conn, games_without_moves, results, unreadable)

        if unreadable:
            for game_id in unreadable:
                del results[game_id]
            self.unreadable_games.update(unreadable)
            game_id, reason = next(iter(unreadable.items()))
            logger.warning(
                "%s: left out %d games whose moves can't be read (%d so far), such as %s: %s",
                self._db_path, len(unreadable), len(self.unreadable_games), game_id, reason,
            )

        return results

    def _get_moves_batch_from_inline_json(
        self,
        conn: sqlite3.Connection,
        game_ids: list[str],
        results: dict[str, list[Move]],
        unreadable: dict[str, str],
    ) -> None:
        """Fallback: get moves from inline JSON for multiple games."""
        columns = getattr(self, "_schema_columns", None) or set()
        if "moves" in columns:
            for chunk in _iter_chunks(game_ids):
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(f"SELECT game_id, moves FROM games WHERE game_id IN ({placeholders})", chunk)
                for row in rows.fetchall():
                    try:
                        results[row["game_id"]] = _parse_inline_moves(row["moves"])
                    except ValueError as exc:
                        unreadable[row["game_id"]] = _short_reason(exc)

        for game_id in game_ids:
            if not results[game_id] and game_id not in unreadable:
                reason = _why_no_moves(conn, game_id, columns)
                if reason:
                    unreadable[game_id] = reason

    def get_move_probs_batch(
        self,
        game_ids: list[str],
    ) -> dict[str, dict[int, dict[str, float]]]:
        """Get soft policy targets for multiple games in a single query.

        Raises:
            ValueError: If those of a game can't be read. An export stops there, so the
                message names the database and the game.
        """
        if not game_ids:
            return {}

        # A closed snapshot is never migrated. Pre-v10 and inline-only
        # snapshots have no policy column, just like a game with no targets.
        if self._read_only_snapshot and "move_probs" not in (self._game_moves_columns or set()):
            return {}

        unique_ids = list(dict.fromkeys(game_ids))
        results: dict[str, dict[int, dict[str, float]]] = {}
        with self._get_conn() as conn:
            for chunk in _iter_chunks(unique_ids):
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"""
                    SELECT game_id, move_number, move_probs FROM game_moves
                    WHERE game_id IN ({placeholders})
                    ORDER BY game_id, move_number
                    """,
                    chunk,
                )
                # get_moves_batch returns a compact list. A numbering gap would
                # shift every later probability onto a different move.
                bad_numbers = set()
                next_number: dict[str, int] = {}
                for row in rows:
                    game_id = row["game_id"]
                    number = row["move_number"]
                    expected = next_number.get(game_id, 0)
                    if type(number) is not int or number != expected:
                        bad_numbers.add(game_id)
                    next_number[game_id] = expected + 1
                    if row["move_probs"] is None:
                        continue
                    try:
                        policy = json.loads(row["move_probs"])
                    except (json.JSONDecodeError, TypeError) as exc:
                        raise ValueError(f"{self._db_path}: game {game_id}: Malformed move_probs JSON at move {number}") from exc
                    if not isinstance(policy, dict) or not policy:
                        raise ValueError(f"{self._db_path}: game {game_id}: Expected nonempty move_probs object at move {number}")
                    results.setdefault(game_id, {})[number] = policy
                if refused := sorted(bad_numbers.intersection(results)):
                    others = f" (and {len(refused) - 1} more)" if len(refused) > 1 else ""
                    raise ValueError(
                        f"{self._db_path}: game {refused[0]}{others}: Non-contiguous move numbers for move_probs"
                    )

        return results

    def get_move_records(
        self,
        game_id: str,
        start: int = 0,
        end: int | None = None,
    ) -> list[dict[str, Any]]:
        """Get move records with full metadata including v2 fields."""
        with self._get_conn() as conn:
            if end is None:
                rows = conn.execute(
                    """
                    SELECT move_number, turn_number, player, phase, move_type, move_json,
                           timestamp, think_time_ms, time_remaining_ms, engine_eval,
                           engine_eval_type, engine_depth, engine_nodes, engine_pv,
                           engine_time_ms
                    FROM game_moves
                    WHERE game_id = ? AND move_number >= ?
                    ORDER BY move_number
                    """,
                    (game_id, start),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT move_number, turn_number, player, phase, move_type, move_json,
                           timestamp, think_time_ms, time_remaining_ms, engine_eval,
                           engine_eval_type, engine_depth, engine_nodes, engine_pv,
                           engine_time_ms
                    FROM game_moves
                    WHERE game_id = ? AND move_number >= ? AND move_number < ?
                    ORDER BY move_number
                    """,
                    (game_id, start, end),
                ).fetchall()

        result = []
        for row in rows:
            result.append(
                {
                    "moveNumber": row["move_number"],
                    "turnNumber": row["turn_number"],
                    "player": row["player"],
                    "phase": row["phase"],
                    "moveType": row["move_type"],
                    "move": json.loads(row["move_json"]) if row["move_json"] else None,
                    "timestamp": row["timestamp"],
                    "thinkTimeMs": row["think_time_ms"],
                    "timeRemainingMs": row["time_remaining_ms"],
                    "engineEval": row["engine_eval"],
                    "engineEvalType": row["engine_eval_type"],
                    "engineDepth": row["engine_depth"],
                    "engineNodes": row["engine_nodes"],
                    "enginePV": json.loads(row["engine_pv"]) if row["engine_pv"] else None,
                    "engineTimeMs": row["engine_time_ms"],
                }
            )
        return result
