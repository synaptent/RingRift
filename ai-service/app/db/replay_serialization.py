"""Serialization and hashing helpers for replay database storage."""

from __future__ import annotations

import gzip
import json
import sqlite3

from pydantic import TypeAdapter, ValidationError

from app.models import GameState, Move, MoveType, Position


def _compress_json(data: str) -> bytes:
    """Compress JSON string using gzip."""
    return gzip.compress(data.encode("utf-8"))


def _decompress_json(data: bytes) -> str:
    """Decompress gzip-compressed JSON."""
    return gzip.decompress(data).decode("utf-8")


def _serialize_state(state: GameState) -> str:
    """Serialize GameState to JSON string."""
    return state.model_dump_json(by_alias=True)


def _deserialize_state(json_str: str | bytes) -> GameState:
    """Deserialize JSON string to GameState."""
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        return GameState.model_validate_json(json_str)

    if isinstance(data, dict):
        if data.get("gameStatus") == "finished":
            data["gameStatus"] = "completed"
        if data.get("game_status") == "finished":
            data["game_status"] = "completed"
    return GameState.model_validate(data)


def _serialize_move(move: Move) -> str:
    """Serialize Move to JSON string after validating required positions."""
    from app.rules.move_validation import MovePositionError, validate_move_positions

    valid, error = validate_move_positions(move)
    if not valid:
        raise MovePositionError(
            f"Cannot serialize move {move.id} (type={move.type.value}): {error}",
            move_type=move.type.value,
        )
    return move.model_dump_json(by_alias=True)


class UnreadableInitialStateError(ValueError):
    """An opening could not be decoded or built from legacy metadata."""


class UnreadableMovesError(ValueError):
    """A game has moves that can't be read. It is not a game without moves."""

    def __init__(self, game_id: str, reason: object):
        super().__init__(f"The moves of game {game_id} can't be read: {reason}")
        self.game_id = game_id
        self.reason = str(reason)

    def __reduce__(self):  # So that a worker process can raise it
        return type(self), (self.game_id, self.reason)


def _short_reason(error: Exception) -> str:
    """Say in one line why a stored move was refused."""
    if isinstance(error, ValidationError):
        first = error.errors(include_url=False)[0]
        where = ".".join(map(str, first["loc"]))
        return f"{where}: {first['msg']}" if where else first["msg"]
    return str(error)


def _unwrap_move_record(outer: object) -> object:
    """Keep the outer object for normal moves and inconsistent legacy wrappers."""
    if not isinstance(outer, dict) or "type" in outer or "move_json" not in outer:
        return outer
    inner = outer["move_json"]
    try:
        move = json.loads(inner) if isinstance(inner, str) else inner
    except ValueError:
        return outer
    if not isinstance(move, dict) or "type" not in move or "player" not in move:
        return outer
    if outer.get("move_type") not in (None, move["type"]) or outer.get("player") not in (None, move["player"]):
        return outer
    return move


def _unwrap_move_json(json_str: str | bytes) -> str | bytes:
    """Return the move inside a second layer of JSON, or the text as it is if there is none.

    Some games were stored as {"move_number", "player", "move_type", "move_json": "<move>"}.
    If the two layers contradict each other, the text stays as it is, so it can't be read.
    """
    try:
        outer = json.loads(json_str)
    except (ValueError, TypeError):
        return json_str
    move = _unwrap_move_record(outer)
    return json_str if move is outer else json.dumps(move)


def _deserialize_move(json_str: str | bytes) -> Move:
    """Deserialize JSON text or UTF-8 bytes to Move."""
    try:
        return Move.model_validate_json(json_str)
    except ValidationError:
        inner = _unwrap_move_json(json_str)
        if inner is json_str:
            raise
    return Move.model_validate_json(inner)


def read_all_moves(game_id: str, move_jsons: list[str | bytes | None], total_moves: int | None) -> list[Move]:
    """Read every move of a game, for code that queries game_moves itself.

    Raises UnreadableMovesError if one can't be read, or if there are none although the game
    should have some. So no one uses just the first part of a damaged game.
    """
    if not move_jsons and total_moves:
        raise UnreadableMovesError(game_id, f"it should have {total_moves} moves, but none are stored")
    if total_moves is not None and len(move_jsons) != total_moves:
        raise UnreadableMovesError(game_id, f"it should have {total_moves} moves, but has {len(move_jsons)}")
    try:
        return [_deserialize_move(move_json or "") for move_json in move_jsons]
    except ValidationError as e:
        raise UnreadableMovesError(game_id, _short_reason(e)) from e


def read_numbered_moves(
    conn: sqlite3.Connection,
    game_id: str,
    total_moves: int,
    *,
    with_phase: bool = False,
    allow_one_based: bool = False,
) -> tuple[list, list[Move]]:
    """Read the entire recording before a sampler can use any of it.

    A missing row changes the position of every subsequent action. Some legacy
    policy databases count from one. Keep their SQL indices for sample weights
    and curriculum filters. Snapshot positions always use zero-based indices.
    """
    # Match GameReplayDB. A bad UTF-8 text cell must fail inside move decoding,
    # not in fetchall() where it would discard a worker's other games.
    utf8 = conn.execute("PRAGMA encoding").fetchone()[0] == "UTF-8"
    payload = "CAST(move_json AS BLOB) AS move_json" if utf8 else "move_json"
    metadata = ", phase, move_type" if with_phase else ""
    rows = conn.execute(
        f"SELECT move_number, {payload}{metadata} FROM game_moves WHERE game_id = ? ORDER BY move_number",
        (game_id,),
    ).fetchall()
    if type(total_moves) is not int or total_moves < 0:
        raise UnreadableMovesError(game_id, "invalid recorded move count")
    if rows:
        first = rows[0][0]
        start = 1 if allow_one_based and first == 1 else 0
        if len(rows) != total_moves or any(
            type(row[0]) is not int or row[0] != number for number, row in enumerate(rows, start)
        ):
            raise UnreadableMovesError(
                game_id, f"it should have moves {start} to {start + total_moves - 1}, but has {len(rows)}, "
                f"numbered from {first} to {rows[-1][0]}"
            )
    return rows, read_all_moves(game_id, [row[1] for row in rows], total_moves)


def _parse_inline_moves(text: object) -> list[Move]:
    """Read the games.moves column. Raises ValueError if it holds anything but a list of moves."""
    if text is not None and not isinstance(text, (str, bytes, bytearray)):
        raise ValueError("games.moves must be JSON text")
    data = json.loads(text) if text else None
    if isinstance(data, str):  # Encoded twice
        data = json.loads(data)
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError(f"games.moves holds a {type(data).__name__}, not a list")
    return [
        _deserialize_move(move) if isinstance(move, str) else Move.model_validate(_unwrap_move_record(move))
        for move in data
    ]


def _why_no_moves(conn: sqlite3.Connection, game_id: str, game_columns: set[str]) -> str | None:
    """Say what is wrong with a game for which no moves were found, or None if it has none."""
    try:
        rows = conn.execute("SELECT COUNT(*) FROM game_moves WHERE game_id = ?", (game_id,)).fetchone()[0]
    except sqlite3.OperationalError:  # No such table
        rows = 0
    if rows:
        return f"its {rows} rows in game_moves have neither move_json nor positions"
    if "total_moves" in game_columns:
        game = conn.execute("SELECT total_moves FROM games WHERE game_id = ?", (game_id,)).fetchone()
        if game and game[0]:
            return f"it should have {game[0]} moves, but none are stored"
    return None


_coordinate = TypeAdapter(int)


def _move_from_columns(row: sqlite3.Row) -> Move | None:
    """Reconstruct a Move object from column-based schema fields."""
    move_type_str = row["move_type"]
    player = row["player"]
    if not move_type_str or player is None:
        return None

    try:
        move_type = MoveType(move_type_str)
    except ValueError:
        return None

    q = row["position_q"]
    r = row["position_r"]
    needs_position = move_type in (
        MoveType.PLACE_RING,
        MoveType.MOVE_STACK,
        MoveType.OVERTAKING_CAPTURE,
        MoveType.CONTINUE_CAPTURE_SEGMENT,
        MoveType.RECOVERY_SLIDE,
    )
    if needs_position and (q is None or r is None):
        return None

    try:
        to_pos = None
        if q is not None and r is not None:
            # Legacy SQLite columns may store signed integers as text. Validate
            # both before doing arithmetic, without truncating fractional values.
            q = _coordinate.validate_python(q)
            r = _coordinate.validate_python(r)
            to_pos = Position(x=q, y=r, z=-(q + r))
        return Move(id=f"col_{row['move_number']}", type=move_type, player=player, to=to_pos)
    except ValidationError:
        return None


def _compute_state_hash(state: GameState) -> str:
    """Compute a deterministic cross-engine state hash."""
    from app.rules.core import hash_game_state

    fingerprint = hash_game_state(state)
    return _simple_hash(fingerprint)


def _simple_hash(value: str) -> str:
    """Simple string hash matching TypeScript simpleHash for parity."""
    h1 = 0xDEADBEEF
    h2 = 0x41C6CE57
    for char in value:
        code = ord(char)
        h1 = ((h1 ^ code) * 2654435761) & 0xFFFFFFFF
        h2 = ((h2 ^ code) * 1597334677) & 0xFFFFFFFF

    h1 = (
        ((h1 ^ (h1 >> 16)) * 2246822507)
        ^ ((h2 ^ (h2 >> 13)) * 3266489909)
    ) & 0xFFFFFFFF
    h2 = (
        ((h2 ^ (h2 >> 16)) * 2246822507)
        ^ ((h1 ^ (h1 >> 13)) * 3266489909)
    ) & 0xFFFFFFFF
    combined = (h2 << 32) | h1
    return format(combined, "016x")[:16]


def _fingerprint_state(state: GameState) -> str:
    """Return the readable canonical fingerprint of a game state."""
    from app.rules.core import hash_game_state

    return hash_game_state(state)


__all__ = [
    "_compress_json",
    "_compute_state_hash",
    "_decompress_json",
    "_deserialize_move",
    "_deserialize_state",
    "_fingerprint_state",
    "_move_from_columns",
    "_serialize_move",
    "_serialize_state",
    "_simple_hash",
]
