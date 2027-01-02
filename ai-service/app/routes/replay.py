"""FastAPI router for game replay endpoints.

Provides REST API for browsing, querying, and replaying games stored in the
GameReplayDB SQLite database. Used by the sandbox UI replay panel.

See docs/archive/plans/GAME_REPLAY_DB_SANDBOX_INTEGRATION_PLAN.md for specification.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import sqlite3
import threading
import zlib
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError, field_validator

from app.db.game_replay import GameReplayDB
from app.db.replay_choice_queries import read_recorded_choices
from app.db.replay_serialization import (
    UnreadableInitialStateError,
    UnreadableMovesError,
    _serialize_state,
)
from app.db.replay_snapshot_queries import (
    read_recorded_final_state,
    read_recorded_initial_state,
    read_recorded_phases,
)
from app.db.replay_validation import ReplayIntegrityError, apply_recorded_action
from app.models import GameState
from app.models.core import MOST_LEVELS
from app.utils.error_utils import sanitize_error_detail

logger = logging.getLogger(__name__)

# Default database path - can be overridden via environment variable
DEFAULT_DB_PATH = os.getenv(
    "GAME_REPLAY_DB_PATH",
    "data/games/selfplay.db",
)

# Singleton DB instance (lazy-loaded)
_db_instance: GameReplayDB | None = None
_db_lock = threading.Lock()


def get_replay_db() -> GameReplayDB:
    """Get or create the replay database instance."""
    global _db_instance
    with _db_lock:
        if _db_instance is None:
            db_path = os.getenv("GAME_REPLAY_DB_PATH", DEFAULT_DB_PATH)
            logger.info(f"Initializing GameReplayDB at {db_path}")
            _db_instance = GameReplayDB(db_path)
        return _db_instance


def reset_replay_db() -> None:
    """Reset the DB instance (for testing)."""
    global _db_instance
    with _db_lock:
        if _db_instance is not None:
            _db_instance.close()
        _db_instance = None


# =============================================================================
# Request/Response Models
# =============================================================================


class PlayerMetadata(BaseModel):
    """Per-player metadata in game list."""

    playerNumber: int
    playerType: str
    aiType: str | None = None
    aiDifficulty: int | None = None
    aiMode: str | None = None
    requestedDifficulty: int | None = None
    localAfterMove: int | None = None
    finalEliminatedRings: int | None = None
    finalTerritorySpaces: int | None = None
    finalRingsInHand: int | None = None


class GameMetadata(BaseModel):
    """Game metadata returned in list/detail endpoints."""

    gameId: str
    boardType: str
    numPlayers: int
    winner: int | None = None
    terminationReason: str | None = None
    totalMoves: int
    totalTurns: int
    createdAt: str
    completedAt: str | None = None
    durationMs: int | None = None
    source: str | None = None
    # v2 fields
    timeControlType: str | None = None
    initialTimeMs: int | None = None
    timeIncrementMs: int | None = None
    # v5+: full recording metadata decoded from games.metadata_json
    metadata: dict[str, Any] | None = None
    # Player details (included when fetching single game)
    players: list[PlayerMetadata] | None = None


class GameListResponse(BaseModel):
    """Response for game list queries."""

    games: list[GameMetadata]
    total: int
    hasMore: bool


class MoveRecord(BaseModel):
    """A single move with all metadata."""

    moveNumber: int
    turnNumber: int
    player: int
    phase: str
    moveType: str
    move: dict[str, Any]
    timestamp: str | None = None
    thinkTimeMs: int | None = None
    # v2 fields
    timeRemainingMs: int | None = None
    engineEval: float | None = Field(None, allow_inf_nan=False)
    engineEvalType: str | None = None
    engineDepth: int | None = None
    engineNodes: int | None = None
    enginePV: list[str] | None = None
    engineTimeMs: int | None = None


class MovesResponse(BaseModel):
    """Response for move list queries."""

    moves: list[MoveRecord]
    hasMore: bool


class ReplayStateResponse(BaseModel):
    """Response for state-at-move queries."""

    gameState: dict[str, Any]
    moveNumber: int
    totalMoves: int
    engineEval: float | None = Field(None, allow_inf_nan=False)
    enginePV: list[str] | None = None


class ChoiceRecord(BaseModel):
    """A player choice record."""

    choiceType: str
    player: int
    options: list[dict[str, Any]]
    selected: dict[str, Any]
    reasoning: str | None = None


class ChoicesResponse(BaseModel):
    """Response for choices queries."""

    choices: list[ChoiceRecord]


class StatsResponse(BaseModel):
    """Database statistics response."""

    totalGames: int
    gamesByBoardType: dict[str, int]
    gamesByStatus: dict[str, int]
    gamesByTermination: dict[str, int]
    totalMoves: int
    schemaVersion: int


# =============================================================================
# Router
# =============================================================================

router = APIRouter(prefix="/api/replay", tags=["replay"])


def _decoded_metadata(game: dict[str, Any]) -> dict[str, Any] | None:
    try:
        value = json.loads(game.get("metadata_json") or "null")
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _opponent_seats(metadata: dict[str, Any] | None) -> list[dict[str, Any]]:
    entries = (metadata or {}).get("players")
    if not isinstance(entries, list):
        return []
    return [
        seat for seat in entries
        if isinstance(seat, dict) and seat.get("playerType") == "ai"
        and seat.get("aiMode") in ("service", "local_heuristic")
        and isinstance(seat.get("playerId"), str)
    ]


def _with_opponents(state: Any, game: dict[str, Any], move_number: int) -> dict[str, Any]:
    """Restore UI profiles by identity across swaps, without changing the rules state."""
    result = state.model_dump(by_alias=True)
    seats = {s["playerId"]: s for s in _opponent_seats(_decoded_metadata(game))}
    for player in result["players"]:
        seat = seats.get(player["id"])
        if not seat or player["type"] != "ai" or seat["aiMode"] != "local_heuristic":
            continue
        after = seat.get("localAfterMove")
        if type(after) is not int or not 0 <= after <= move_number:
            continue
        level = seat.get("requestedDifficulty")
        if type(level) is int and 1 <= level <= MOST_LEVELS:
            player["aiDifficulty"] = None
            player["aiProfile"] = {
                "difficulty": level,
                "mode": "local_heuristic",
                "localAfterMove": after,
            }
    return result


@router.get("/games", response_model=GameListResponse)
async def list_games(
    board_type: str | None = Query(None, max_length=50, description="Filter by board type"),
    num_players: int | None = Query(None, ge=2, le=4, description="Filter by player count"),
    winner: int | None = Query(None, ge=1, le=4, description="Filter by winning player"),
    termination_reason: str | None = Query(None, max_length=50, description="Filter by termination reason"),
    source: str | None = Query(None, max_length=100, description="Filter by game source"),
    min_moves: int | None = Query(None, ge=0, le=100000, description="Minimum move count"),
    max_moves: int | None = Query(None, ge=0, le=100000, description="Maximum move count"),
    limit: int = Query(20, ge=1, le=100, description="Max results to return"),
    offset: int = Query(0, ge=0, le=1000000, description="Offset for pagination"),
):
    """List games with optional filters.

    Returns paginated list of games matching the specified criteria.
    Games are ordered by creation date (newest first).
    """
    if min_moves is not None and max_moves is not None and min_moves > max_moves:
        raise HTTPException(
            status_code=400,
            detail=f"min_moves ({min_moves}) cannot exceed max_moves ({max_moves})",
        )

    try:
        db = await asyncio.to_thread(get_replay_db)

        # Build filter kwargs
        filters: dict[str, Any] = {}
        if board_type:
            filters["board_type"] = board_type
        if num_players:
            filters["num_players"] = num_players
        if winner is not None:
            filters["winner"] = winner
        if termination_reason:
            filters["termination_reason"] = termination_reason
        if source:
            filters["source"] = source
        if min_moves is not None:
            filters["min_moves"] = min_moves
        if max_moves is not None:
            filters["max_moves"] = max_moves

        # Fetch one extra to determine hasMore
        # Wrap blocking SQLite calls in asyncio.to_thread to prevent event loop blocking
        games = await asyncio.to_thread(
            db.query_games, **filters, limit=limit + 1, offset=offset
        )
        has_more = len(games) > limit
        games = games[:limit]

        # Get total count for this filter set
        total = await asyncio.to_thread(db.get_game_count, **filters)

        # Convert to response format
        game_list = []
        for g in games:
            decoded_metadata = _decoded_metadata(g)
            game_list.append(
                GameMetadata(
                    gameId=g["game_id"],
                    boardType=g["board_type"],
                    numPlayers=g["num_players"],
                    winner=g.get("winner"),
                    terminationReason=g.get("termination_reason"),
                    totalMoves=g["total_moves"],
                    totalTurns=g["total_turns"],
                    createdAt=g["created_at"],
                    completedAt=g.get("completed_at"),
                    durationMs=g.get("duration_ms"),
                    source=g.get("source"),
                    timeControlType=g.get("time_control_type"),
                    initialTimeMs=g.get("initial_time_ms"),
                    timeIncrementMs=g.get("time_increment_ms"),
                    metadata=decoded_metadata,
                )
            )

        return GameListResponse(games=game_list, total=total, hasMore=has_more)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing games: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


@router.get("/games/{game_id}", response_model=GameMetadata)
async def get_game(game_id: str):
    """Get detailed metadata for a specific game including player info."""
    try:
        db = await asyncio.to_thread(get_replay_db)
        # Wrap blocking SQLite call in asyncio.to_thread to prevent event loop blocking
        game = await asyncio.to_thread(db.get_game_with_players, game_id)

        if game is None:
            raise HTTPException(status_code=404, detail=f"Game {game_id} not found")

        # Older archives may omit player details entirely. When present, the
        # query orders rows by seat. Validate before overlaying opponent data.
        count = game["num_players"]
        winner = game.get("winner")
        rows = game.get("players", [])
        if (
            type(count) is not int
            or not 2 <= count <= 4
            or (winner is not None and (type(winner) is not int or not 1 <= winner <= count))
            or (rows and [row.get("playerNumber") for row in rows] != list(range(1, count + 1)))
        ):
            raise HTTPException(status_code=409, detail="Inconsistent replay player details.")

        players = []
        for p in rows:
            players.append(
                PlayerMetadata(
                    playerNumber=p["playerNumber"],
                    playerType=p["playerType"],
                    aiType=p.get("aiType"),
                    aiDifficulty=p.get("aiDifficulty"),
                    finalEliminatedRings=p.get("finalEliminatedRings"),
                    finalTerritorySpaces=p.get("finalTerritorySpaces"),
                    finalRingsInHand=p.get("finalRingsInHand"),
                )
            )

        decoded_metadata = _decoded_metadata(game)
        by_number = {p.playerNumber: p for p in players}
        for seat in _opponent_seats(decoded_metadata):
            number = seat.get("playerNumber")
            player = by_number.get(number) if type(number) is int else None
            if not player or player.playerType != "ai":
                continue
            player.aiMode = seat["aiMode"]
            if player.aiMode == "local_heuristic":
                player.aiDifficulty = player.aiType = None
                after = seat.get("localAfterMove")
                level = seat.get("requestedDifficulty")
                if type(after) is int and 0 <= after <= game["total_moves"]:
                    player.localAfterMove = after
                if type(level) is int and 1 <= level <= MOST_LEVELS:
                    player.requestedDifficulty = level

        return GameMetadata(
            gameId=game["game_id"],
            boardType=game["board_type"],
            numPlayers=count,
            winner=winner,
            terminationReason=game.get("termination_reason"),
            totalMoves=game["total_moves"],
            totalTurns=game["total_turns"],
            createdAt=game["created_at"],
            completedAt=game.get("completed_at"),
            durationMs=game.get("duration_ms"),
            source=game.get("source"),
            timeControlType=game.get("time_control_type"),
            initialTimeMs=game.get("initial_time_ms"),
            timeIncrementMs=game.get("time_increment_ms"),
            metadata=decoded_metadata,
            players=players,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting game {game_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


def _valid_engine_pv(value: Any) -> list[str] | None:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    return None


@router.get("/games/{game_id}/state", response_model=ReplayStateResponse)
async def get_state_at_move(
    game_id: str,
    move_number: int = Query(0, ge=0, description="Move number (0 = initial state)"),
    legacy: bool = Query(
        False,
        description=(
            "Enable legacy replay phase injection for non-canonical records. "
            "Use only for historical/legacy DBs."
        ),
    ),
):
    """Get reconstructed game state at a specific move.

    Replays the exact prefix. Only explicit legacy reads may supply missing phases.
    """
    try:
        db = await asyncio.to_thread(get_replay_db)

        # Check game exists - wrap blocking SQLite call
        meta = await asyncio.to_thread(db.get_game_metadata, game_id)
        if meta is None:
            raise HTTPException(status_code=404, detail=f"Game {game_id} not found")

        total_moves = meta["total_moves"]

        # Validate move number
        if move_number > total_moves:
            raise HTTPException(
                status_code=400,
                detail=f"Move number {move_number} exceeds total moves {total_moves}",
            )

        # Get state at move - wrap blocking SQLite calls
        reader = db.get_state_at_move_legacy if legacy else db.get_state_at_move
        try:
            state = await asyncio.to_thread(reader, game_id, move_number - 1)
        except ReplayIntegrityError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (UnreadableInitialStateError, UnreadableMovesError) as exc:
            logger.warning("Unreadable replay record for game %s: %s", game_id, exc)
            raise HTTPException(
                status_code=409,
                detail="Unreadable replay initial state or moves.",
            ) from exc

        if state is None:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to reconstruct state at move {move_number}",
            )

        # Get engine eval for this move if available
        engine_eval = None
        engine_pv = None
        if move_number > 0:
            try:
                move_records = await asyncio.to_thread(
                    db.get_move_records, game_id, start=move_number - 1, end=move_number
                )
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring unreadable optional engine metadata for game %s at move %d: %s",
                    game_id,
                    move_number,
                    exc,
                )
                move_records = []
            if move_records:
                raw_eval = move_records[0].get("engineEval")
                if (
                    isinstance(raw_eval, (int, float))
                    and not isinstance(raw_eval, bool)
                    and math.isfinite(raw_eval)
                ):
                    engine_eval = float(raw_eval)
                engine_pv = _valid_engine_pv(move_records[0].get("enginePV"))

        return ReplayStateResponse(
            gameState=_with_opponents(state, meta, move_number),
            moveNumber=move_number,
            totalMoves=total_moves,
            engineEval=engine_eval,
            enginePV=engine_pv,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting state for game {game_id} at move {move_number}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


@router.get("/games/{game_id}/moves", response_model=MovesResponse)
async def get_moves(
    game_id: str,
    start: int = Query(0, ge=0, description="Start move number (inclusive)"),
    end: int | None = Query(None, ge=0, description="End move number (exclusive)"),
    limit: int = Query(100, ge=1, le=1000, description="Max moves to return"),
):
    """Get moves for a game in a range.

    Returns move records with full metadata including v2 engine evaluation fields.
    """
    try:
        db = await asyncio.to_thread(get_replay_db)

        # Check game exists - wrap blocking SQLite call
        meta = await asyncio.to_thread(db.get_game_metadata, game_id)
        if meta is None:
            raise HTTPException(status_code=404, detail=f"Game {game_id} not found")

        if end is not None and end < start:
            raise HTTPException(
                status_code=400,
                detail=f"end ({end}) cannot be less than start ({start})",
            )

        effective_end = start + limit
        if end is not None:
            effective_end = min(end, effective_end)

        # Fetch moves - wrap blocking SQLite call
        try:
            move_records = await asyncio.to_thread(
                db.get_move_records, game_id, start=start, end=effective_end
            )
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("Corrupt replay move JSON for game %s: %s", game_id, exc)
            raise HTTPException(status_code=409, detail="Corrupt replay move record.") from exc

        # The player seeks by totalMoves. A short final page would let it seek
        # past its move list. Validate the zero-based DB rows, not the payload IDs.
        total_moves = meta["total_moves"]
        expected_count = max(0, min(effective_end, total_moves) - start)
        if len(move_records) != expected_count or any(
            record["moveNumber"] != number for number, record in enumerate(move_records, start)
        ):
            raise HTTPException(status_code=409, detail="Replay moves do not match the requested range.")

        try:
            moves = [MoveRecord(**r) for r in move_records]
        except (ValidationError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Invalid replay move record schema for game %s: %s", game_id, exc)
            raise HTTPException(status_code=409, detail="Corrupt replay move record.") from exc
        return MovesResponse(moves=moves, hasMore=effective_end < total_moves)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting moves for game {game_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


@router.get("/games/{game_id}/choices", response_model=ChoicesResponse)
async def get_choices(
    game_id: str,
    move_number: int = Query(..., ge=0, description="Move number to get choices for"),
):
    """Get player choices made at a specific move."""
    try:
        db = await asyncio.to_thread(get_replay_db)

        # Check game exists - wrap blocking SQLite call
        meta = await asyncio.to_thread(db.get_game_metadata, game_id)
        if meta is None:
            raise HTTPException(status_code=404, detail=f"Game {game_id} not found")

        # Wrap blocking SQLite call
        try:
            choices = await asyncio.to_thread(db.get_choices_at_move, game_id, move_number)
            choice_records = [
                ChoiceRecord(
                    choiceType=c["choice_type"],
                    player=c["player"],
                    options=c["options"],
                    selected=c["selected"],
                    reasoning=c.get("reasoning"),
                )
                for c in choices
            ]
        except (json.JSONDecodeError, ValidationError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Corrupt replay choice record for game %s at move %d: %s", game_id, move_number, exc)
            raise HTTPException(status_code=409, detail="Corrupt replay choice record.") from exc

        return ChoicesResponse(choices=choice_records)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting choices for game {game_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get database statistics."""
    try:
        db = await asyncio.to_thread(get_replay_db)
        # Wrap blocking SQLite call
        stats = await asyncio.to_thread(db.get_stats)

        return StatsResponse(
            totalGames=stats["total_games"],
            gamesByBoardType=stats["games_by_board_type"],
            gamesByStatus=stats["games_by_status"],
            gamesByTermination=stats.get("games_by_termination", {}),
            totalMoves=stats["total_moves"],
            schemaVersion=stats.get("schema_version", 1),
        )

    except Exception as e:
        logger.error(f"Error getting stats: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


# =============================================================================
# POST Endpoint for Storing Games (from sandbox)
# =============================================================================


class StoreGameRequest(BaseModel):
    """Request to store a game from sandbox."""

    gameId: str | None = Field(None, max_length=100, description="Optional game ID (generated if not provided)")
    initialState: dict[str, Any] = Field(..., description="Initial game state")
    finalState: dict[str, Any] = Field(..., description="Final game state")
    moves: list[dict[str, Any]] = Field(..., description="List of moves (max 10000)")
    choices: list[dict[str, Any]] | None = Field(None, description="List of choices (max 1000)")
    metadata: dict[str, Any] | None = Field(None, description="Optional metadata")

    @field_validator("moves")
    @classmethod
    def validate_moves_length(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(v) > 10000:
            raise ValueError("moves list cannot exceed 10000 items")
        return v

    @field_validator("choices")
    @classmethod
    def validate_choices_length(
        cls,
        v: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]] | None:
        if v is not None and len(v) > 1000:
            raise ValueError("choices list cannot exceed 1000 items")
        return v


class StoreGameResponse(BaseModel):
    """Response after storing a game."""

    gameId: str
    totalMoves: int
    success: bool
    message: str | None = None
    acceptedForTraining: bool = False
    parityStatus: str | None = None
    deduplicated: bool = False
    matchedContent: bool = False


def _choice_values(choice: dict[str, Any]) -> dict[str, Any]:
    """Project the persisted fields with the same defaults as GameReplayDB."""
    return {
        "choiceType": choice["choice_type"],
        "player": choice.get("player", 0),
        "options": choice.get("options", []),
        "selected": choice.get("selected", {}),
        "reasoning": choice.get("reasoning"),
    }


def _choices_for_storage(choices: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Resolve wire and DB keys without altering the submitted recording digest."""
    if not choices:
        return choices

    normalized = []
    seen: set[tuple[int, str]] = set()
    for index, choice in enumerate(choices):
        number = choice.get("move_number", choice.get("moveNumber", 0))
        kind = choice.get("choice_type", choice.get("choiceType", "unknown"))
        # Check both spellings before comparing. True and 1.0 compare equal
        # to 1 in Python, and SQLite binds signed 64-bit integer keys.
        for value in (number, choice.get("moveNumber", number)):
            if type(value) is not int or not 0 <= value < 2**63 or value != number:
                raise HTTPException(status_code=400, detail=f"choices[{index}]: invalid or conflicting move number")
        for value in (kind, choice.get("choiceType", kind)):
            if not isinstance(value, str) or not value.strip() or value != kind:
                raise HTTPException(status_code=400, detail=f"choices[{index}]: invalid or conflicting choice type")

        # game_choices uses INSERT OR REPLACE, keyed independently of player.
        key = (number, kind)
        if key in seen:
            raise HTTPException(status_code=400, detail=f"choices[{index}]: duplicate move and choice type")
        seen.add(key)
        entry = {**choice, "move_number": number, "choice_type": kind}
        values = _choice_values(entry)
        try:
            record = ChoiceRecord.model_validate(values, strict=True)
            if not -(2**63) <= record.player < 2**63:
                raise ValueError("Player does not fit a SQLite integer")
            # Nested option data is arbitrary JSON. Reject non-finite numbers
            # and lone surrogates that would fail or change on a UTF-8 GET.
            json.dumps(values, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail=f"choices[{index}]: invalid choice content") from None
        normalized.append(entry)
    return normalized


def _recording_digest(request: StoreGameRequest) -> str:
    """Identify the submitted trajectory, independent of key order and upload intent."""
    recording = [request.initialState, request.moves, request.choices or [], request.finalState]
    encoded = json.dumps(recording, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _stored_moves_match(
    db: GameReplayDB,
    game_id: str,
    submitted: list[dict[str, Any]],
    initial: GameState,
    total_turns: int,
    quarantined: bool,
) -> bool:
    """Check the stored actions without requiring a quarantined game to replay."""
    from app.models import Move
    from app.rules.history_contract import derive_phase_from_move_type, validate_canonical_move

    try:
        # Include stray negative row keys, which normal paging skips.
        records = db.get_move_records(game_id, start=-(2**63))
        if len(records) != len(submitted):
            return False
        turn, player = 0, initial.current_player
        phases = None
        for number, (record, raw) in enumerate(zip(records, submitted, strict=True)):
            move = Move.model_validate(raw)
            # Also require that the stored row is readable by GET /moves.
            row = MoveRecord.model_validate(record, strict=True)
            if move.player != player:
                turn += 1
                player = move.player
            # Mirror GameReplayDB.store_game. A tracked capture may belong to
            # either movement or capture. Only untracked uploads infer by type.
            phase = move.phase
            if phase is None and not quarantined:
                if phases is None:
                    phases = read_recorded_phases(db, game_id)
                expected_phase = phases[number]
            else:
                expected_phase = (phase or "").strip() or derive_phase_from_move_type(move.type.value)
            if (
                row.moveNumber != number
                or row.turnNumber != turn
                or row.player != move.player
                or row.moveType != move.type.value
                or row.timestamp != (move.timestamp.isoformat() if move.timestamp else None)
                or row.thinkTimeMs != move.think_time
                or not row.phase
                or row.phase != expected_phase
                or not validate_canonical_move(row.phase, move.type.value).ok
            ):
                return False
            # Mirror storage aliases/defaults. Comparing JSON preserves the
            # difference between true and 1, which Python dict equality loses.
            expected = move.model_dump(mode="json", by_alias=True)
            if json.dumps(record["move"], sort_keys=True) != json.dumps(expected, sort_keys=True):
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return total_turns == turn + 1


def _upload_initial_state(raw: dict[str, Any]) -> GameState:
    # The separate moves list supplies the trajectory. Only the submitted
    # state gets normalized here, never the stored row being checked.
    state = GameState.model_validate(raw)
    if state.move_history:
        return state.model_copy(update={"move_history": []})
    return state


def _snapshot_matches(stored: str | None, state: GameState) -> bool:
    """Compare writer JSON without restoring missing fields or coercing stored values."""
    if stored is None:
        return False
    expected = _serialize_state(state)
    return stored == expected or json.dumps(json.loads(stored), sort_keys=True) == json.dumps(
        json.loads(expected), sort_keys=True
    )


def _valid_upload_seats(initial: GameState, final: GameState) -> bool:
    count = len(initial.players)
    seats = list(range(1, count + 1))
    return (
        2 <= count <= 4
        and initial.board.type == initial.board_type == final.board_type == final.board.type
        and sorted(p.player_number for p in initial.players) == seats
        and sorted(p.player_number for p in final.players) == seats
        and (final.winner is None or final.winner in seats)
    )


def _stored_players_match(db: GameReplayDB, game_id: str, final: GameState, request: StoreGameRequest) -> bool:
    # A legacy GET can omit the entire roster. The HTTP writer always records
    # every seat, even for quarantined uploads, before issuing a receipt.
    game = db.get_game_with_players(game_id)
    if game is None or len(game["players"]) != len(final.players):
        return False
    opponents: dict[str, Any] = {}
    _record_opponents(opponents, request.finalState, final, len(request.moves))
    # The rules model omits aiProfile. Replay restores it from the separate
    # identity-based overlay, where a boolean switch index is not an integer.
    saved = _decoded_metadata(game)
    if saved is None or json.dumps(saved.get("players"), sort_keys=True) != json.dumps(
        opponents["players"], sort_keys=True
    ):
        return False
    players = sorted(final.players, key=lambda p: p.player_number)
    for raw, player in zip(game["players"], players, strict=True):
        row = PlayerMetadata.model_validate(raw, strict=True)
        number = player.player_number
        local = opponents.get(f"player_{number}_ai_mode") == "local_heuristic"
        if (
            row.playerNumber != number
            or row.playerType != player.type
            or row.aiType != opponents.get(f"player_{number}_ai_type")
            or row.aiDifficulty != (player.ai_difficulty if player.type == "ai" and not local else None)
            or row.finalEliminatedRings != player.eliminated_rings
            or row.finalTerritorySpaces != player.territory_spaces
            or row.finalRingsInHand != player.rings_in_hand
        ):
            return False
    return True


def _stored_recording_matches(
    db: GameReplayDB, game_id: str, existing: dict[str, Any], request: StoreGameRequest, *, quarantined: bool
) -> bool:
    try:
        initial = _upload_initial_state(request.initialState)
        final = GameState.model_validate(request.finalState)
        winner = existing["winner"]
        return (
            _valid_upload_seats(initial, final)
            and existing["board_type"] == initial.board_type.value
            and existing["num_players"] == len(initial.players)
            and existing["game_status"] == final.game_status.value
            and (winner is None or type(winner) is int)
            and winner == final.winner
            and _stored_players_match(db, game_id, final, request)
            and _snapshot_matches(read_recorded_initial_state(db, game_id), initial)
            and _snapshot_matches(read_recorded_final_state(db, game_id, len(request.moves)), final)
            and _stored_moves_match(db, game_id, request.moves, initial, existing["total_turns"], quarantined)
            and _stored_choices_match(db, game_id, request.choices)
        )
    except (EOFError, HTTPException, KeyError, OSError, TypeError, ValueError, zlib.error):
        return False


def _stored_choices_match(db: GameReplayDB, game_id: str, submitted: list[dict[str, Any]] | None) -> bool:
    try:
        choices = _choices_for_storage(submitted) or []
    except HTTPException:
        # Older uploads could overwrite choices or store unreadable payloads.
        return False

    rows = read_recorded_choices(db, game_id, len(choices))
    if len(rows) != len(choices):
        return False
    expected = {(c["move_number"], c["choice_type"]): c for c in choices}
    try:
        for row in rows:
            choice = expected.pop((row["move_number"], row["choice_type"]))
            stored = ChoiceRecord.model_validate(
                {
                    "choiceType": row["choice_type"],
                    "player": row["player"],
                    "options": json.loads(row["options_json"]),
                    "selected": json.loads(row["selected_option_json"]),
                    "reasoning": row["ai_reasoning"],
                },
                strict=True,
            )
            # Compare the fields persisted by the writer, including its defaults.
            # Sorted JSON ignores object key order but distinguishes true, 1 and 1.0.
            if json.dumps(stored.model_dump(), sort_keys=True, allow_nan=False) != json.dumps(
                _choice_values(choice), sort_keys=True, allow_nan=False
            ):
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _confirm_identical_upload(
    db: GameReplayDB, existing: dict[str, Any], game_id: str, digest: str, request: StoreGameRequest
) -> StoreGameResponse:
    move_count = len(request.moves)
    # An acknowledgement allows the client to discard its offline copy. Never
    # acknowledge a different recording or an older row we cannot verify.
    try:
        metadata = json.loads(existing.get("metadata_json") or "{}")
    except (TypeError, ValueError):
        metadata = None
    if (
        not isinstance(metadata, dict)
        or metadata.get("upload_sha256_v1") != digest
        or existing.get("total_moves") != move_count
        or existing.get("game_status") == "in_progress"
        or not _stored_recording_matches(
            db, game_id, existing, request, quarantined=metadata.get("parity_status") == "non_canonical_history"
        )
    ):
        raise HTTPException(
            status_code=409,
            detail="Replay ID already exists without matching content. Keep the local copy.",
        )
    return StoreGameResponse(
        gameId=game_id,
        totalMoves=move_count,
        success=True,
        message="Identical recording already saved.",
        parityStatus=existing.get("parity_status"),
        deduplicated=True,
        matchedContent=True,
    )


def _metadata_player_types(metadata: dict[str, Any]) -> list[str]:
    """Extract player types from explicit client metadata."""
    raw_types = metadata.get("playerTypes")
    if isinstance(raw_types, list):
        return [str(t).lower() for t in raw_types if t is not None]

    players_info = metadata.get("players", [])
    if isinstance(players_info, list) and players_info:
        player_types: list[str] = []
        for player in players_info:
            if not isinstance(player, dict):
                continue
            player_type = player.get("playerType") or player.get("type")
            if player_type is not None:
                player_types.append(str(player_type).lower())
        if player_types:
            return player_types

    return []


def _normalize_store_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Normalize submission metadata so training gates can reason about provenance."""
    normalized = dict(metadata)
    player_types = _metadata_player_types(normalized)
    if player_types:
        normalized.setdefault("playerTypes", player_types)

    has_human = "human" in player_types
    has_ai = "ai" in player_types
    # This HTTP endpoint receives sandbox uploads only. A client-supplied
    # source or parity label cannot turn an upload into gated self-play.
    human_source = "human" in str(normalized.get("source", "")).lower()
    if has_human or human_source:
        source = "human_vs_ai" if has_ai or normalized.get("source") == "human_vs_ai" else "human"
        normalized.setdefault("engine_mode", source)
    else:
        source = "sandbox"
    normalized["source"] = source
    normalized["excluded_from_training"] = True
    normalized["parity_status"] = "pending"
    for key in ("parity_checked_at", "parity_divergence_move", "replay_validation_error"):
        normalized.pop(key, None)

    return normalized


def _record_opponents(
    metadata: dict[str, Any], raw: dict[str, Any], final_state: Any, move_count: int
) -> None:
    """Keep actual sandbox seats, never a model guess or a stale setup level.

    Profiles are part of the content-hashed final state. The Python rules model
    drops this UI-only field, so take it from the corresponding raw player.
    """
    seats = []
    local_count = 0
    for player, entry in zip(final_state.players, raw["players"], strict=True):
        number = player.player_number
        seat: dict[str, Any] = {"playerNumber": number, "playerType": player.type}
        seats.append(seat)
        if player.type != "ai":
            continue
        seat["playerId"] = player.id
        profile = entry.get("aiProfile")
        if not isinstance(profile, dict):
            profile = {}
        mode = profile.get("mode")
        # Passing an explicit null also suppresses the historic heuristic default.
        key = f"player_{number}_ai_type"
        metadata[key] = None
        metadata.pop(f"player_{number}_profile_id", None)
        if mode == "local_heuristic":
            local_count += 1
            seat["aiMode"] = mode
            metadata[f"player_{number}_ai_mode"] = mode
            level = profile.get("difficulty", player.ai_difficulty)
            if type(level) is int and 1 <= level <= MOST_LEVELS:
                seat["requestedDifficulty"] = level
            after = profile.get("localAfterMove")
            if after is not None:
                if type(after) is not int or not 0 <= after <= move_count:
                    raise HTTPException(status_code=400, detail="Invalid local AI switch position")
                seat["localAfterMove"] = after
        else:
            metadata.pop(f"player_{number}_ai_mode", None)
            if mode == "service":
                seat["aiMode"] = mode
            if player.ai_difficulty is not None:
                seat["aiDifficulty"] = player.ai_difficulty
            if isinstance(profile.get("aiType"), str):
                metadata[key] = seat["aiType"] = profile["aiType"]
    metadata["players"] = seats
    metadata["playerTypes"] = [seat["playerType"] for seat in seats]
    if local_count:
        mode = "local_heuristic" if local_count == metadata["playerTypes"].count("ai") else "mixed"
        metadata["engine_mode"] = metadata["opponent_type"] = mode
        metadata.pop("opponent_model_id", None)
        metadata.pop("aiDiagnostics", None)


def _validate_replay_sequence(
    initial_state: Any, moves: list[Any], final_state: Any
) -> tuple[bool, str | None]:
    """Check the submitted trajectory and result before independent TS parity."""
    from app.rules.core import hash_game_state
    from app.rules.history_contract import validate_canonical_move

    state = initial_state
    for move_index, move in enumerate(moves):
        if move.move_number != move_index + 1 or move.player != state.current_player:
            return False, f"move {move_index + 1}: wrong action number or player"
        current_phase = getattr(state, "current_phase", None)
        phase_str = current_phase.value if hasattr(current_phase, "value") else str(current_phase)
        move_type = getattr(move, "type", None)
        if hasattr(move_type, "value"):
            move_type = move_type.value
        canonical_check = validate_canonical_move(phase_str, str(move_type))
        if not canonical_check.ok:
            player = getattr(move, "player", None)
            return (
                False,
                (
                    f"move {move_index + 1}: phase={phase_str} type={move_type} "
                    f"player={player}: {canonical_check.reason}"
                ),
            )
        try:
            state = apply_recorded_action(state, move, move_index + 1)
        except Exception as exc:
            player = getattr(move, "player", None)
            return (
                False,
                f"move {move_index + 1}: type={move_type} player={player}: {exc}",
            )

    def identities(position: Any) -> list[tuple[int, str, str]]:
        return sorted((p.player_number, p.id, p.type) for p in position.players)

    if identities(state) != identities(final_state):
        return False, "final player identities differ from replay"
    if state.game_status != final_state.game_status:
        return False, "final status differs from replay"
    if state.winner != final_state.winner:
        return False, "final winner differs from replay"
    # Report the specific mismatch before the ordered fingerprint rejects it.
    if state.board.stacks.keys() != final_state.board.stacks.keys() or any(
        stack.rings != final_state.board.stacks[key].rings
        for key, stack in state.board.stacks.items()
    ):
        return False, "final stack contents differ from replay"
    if (
        state.board.type != final_state.board.type
        or state.board.size != final_state.board.size
        or state.total_rings_eliminated != final_state.total_rings_eliminated
        or hash_game_state(state) != hash_game_state(final_state)
    ):
        return False, "final position differs from replay"
    return True, None


def _prepare_store_game(
    request: StoreGameRequest, game_id: str
) -> tuple[GameState, GameState, list[Any], list[dict[str, Any]] | None, dict[str, Any]]:
    """Validate upload payloads and quality gate in a worker thread."""
    from app.db.unified_recording import RecordingQualityGate
    from app.models import Move

    try:
        initial_state = _upload_initial_state(request.initialState)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid initialState payload",
        ) from exc

    try:
        final_state = GameState.model_validate(request.finalState)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid finalState payload",
        ) from exc

    if not _valid_upload_seats(initial_state, final_state):
        raise HTTPException(status_code=400, detail="Inconsistent replay board or player seats.")

    # Parse moves
    moves = []
    for index, raw_move in enumerate(request.moves):
        try:
            moves.append(Move.model_validate(raw_move))
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid move payload at moves[{index}]",
            ) from exc
    choices = _choices_for_storage(request.choices)

    # Prepare metadata and classify human/sandbox provenance before validation.
    metadata = _normalize_store_metadata(request.metadata or {})
    _record_opponents(metadata, request.finalState, final_state, len(moves))

    # Infer a canonical termination reason for completed games when callers
    # omit it. This keeps sandbox callers lightweight while still satisfying
    # the recording quality gate.
    if metadata.get("termination_reason") is None:
        from app.utils.victory_type import derive_victory_type

        final_status = (
            final_state.game_status.value
            if hasattr(final_state.game_status, "value")
            else str(final_state.game_status)
        )
        if final_status in ("completed", "finished"):
            termination_reason, _ = derive_victory_type(final_state)
            metadata["termination_reason"] = termination_reason

    # Validate game quality before storing
    gate = RecordingQualityGate()
    valid, error = gate.validate(initial_state, final_state, moves, metadata)
    if not valid:
        logger.warning(f"Game {game_id} rejected by quality gate: {error}")
        raise HTTPException(status_code=400, detail=f"Invalid game data: {error}")

    return initial_state, final_state, moves, choices, metadata


@router.post("/games", response_model=StoreGameResponse)
async def store_game(request: StoreGameRequest):
    """Archive sandbox games for replay only. Uploads never authorize training."""
    try:
        import uuid

        db = await asyncio.to_thread(get_replay_db)

        game_id = request.gameId or str(uuid.uuid4())
        digest = await asyncio.to_thread(_recording_digest, request)
        existing = await asyncio.to_thread(db.get_game_metadata, game_id)
        if existing is not None:
            return await asyncio.to_thread(_confirm_identical_upload, db, existing, game_id, digest, request)

        initial_state, final_state, moves, choices, metadata = await asyncio.to_thread(
            _prepare_store_game, request, game_id
        )

        replay_ok, replay_error = await asyncio.to_thread(
            _validate_replay_sequence, initial_state, moves, final_state
        )
        if not replay_ok:
            metadata["source"] += "_quarantine"
            metadata["parity_status"] = "non_canonical_history"
            metadata["replay_validation_error"] = replay_error
            logger.warning("Recording quarantined replay %s: %s", game_id, replay_error)

        # The server owns this value, even when supplied by an older client.
        metadata["upload_sha256_v1"] = digest
        try:
            await asyncio.to_thread(
                db.store_game,
                game_id=game_id,
                initial_state=initial_state,
                final_state=final_state,
                moves=moves,
                choices=choices,
                metadata=metadata,
                store_history_entries=replay_ok,
                snapshot_interval=20 if replay_ok else 0,
            )
        except sqlite3.IntegrityError:
            # A competing save may have committed between the lookup and INSERT.
            existing = await asyncio.to_thread(db.get_game_metadata, game_id)
            if existing is None:
                raise
            return await asyncio.to_thread(_confirm_identical_upload, db, existing, game_id, digest, request)

        source_type = metadata.get("source", "sandbox")
        logger.info(f"Stored game {game_id} with {len(moves)} moves (source={source_type})")
        parity_status = metadata.get("parity_status")

        return StoreGameResponse(
            gameId=game_id,
            totalMoves=len(moves),
            success=True,
            message=(
                "Replay saved. Independent parity checks are pending."
                if replay_ok
                else "Replay saved for review. The recorded game could not be reproduced."
            ),
            acceptedForTraining=False,
            parityStatus=str(parity_status) if parity_status is not None else None,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error storing game: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))
