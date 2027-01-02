"""Administrator review of closed human-vs-AI replay snapshots.

Human games are evaluation holdouts, even if old metadata claims otherwise.
Do not open a source for writing, migrate it or use it for training.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, ValidationError

from app.db.game_replay import GameReplayDB
from app.models import BoardType
from app.models.core import MOST_LEVELS
from app.routes.replay import _decoded_metadata
from app.utils.game_discovery import GameDiscovery

router = APIRouter(prefix="/human-games", tags=["human-games"])
_discovery: GameDiscovery | None = None
_discovery_lock = threading.Lock()


def get_discovery() -> GameDiscovery:
    global _discovery
    with _discovery_lock:
        if _discovery is None:
            _discovery = GameDiscovery()
        return _discovery


class HumanGameMetadata(BaseModel):
    game_id: str
    board_type: BoardType
    num_players: int
    winner: int | None
    human_player: int | None
    human_won: bool
    ai_difficulty: int | None
    ai_type: str | None
    total_moves: int
    created_at: str
    completed_at: str | None = None
    eligible_for_training: Literal[False] = False


class HumanGamesListResponse(BaseModel):
    games: list[HumanGameMetadata]
    total: int
    has_more: bool
    skipped_databases: int


def _summary(row: dict[str, Any]) -> HumanGameMetadata:
    meta = _decoded_metadata(row) or {}
    entries = meta.get("players")
    players = (
        [p for p in entries if isinstance(p, dict)] if isinstance(entries, list) else []
    )
    people = [p.get("playerNumber") for p in players if p.get("playerType") == "human"]
    bots = [p for p in players if p.get("playerType") == "ai"]
    # Final seat metadata already reflects a side swap. Never use a saved
    # humanWon flag or infer a sole human from an ambiguous multiplayer game.
    person = (
        (people[0] if len(people) == 1 else None)
        if players
        else meta.get("humanPlayer")
    )
    if type(person) is not int or not 1 <= person <= row["num_players"]:
        person = None
    bot = (bots[0] if len(bots) == 1 else {}) if players else meta
    difficulty, kind = bot.get("aiDifficulty"), bot.get("aiType")
    if bot.get("aiMode") == "local_heuristic":
        difficulty, kind = None, "local_heuristic"
    winner = row.get("winner")
    if winner is not None and (
        type(winner) is not int or not 1 <= winner <= row["num_players"]
    ):
        raise ValueError("Invalid recorded winner")
    return HumanGameMetadata(
        game_id=row["game_id"],
        board_type=row["board_type"],
        num_players=row["num_players"],
        winner=winner,
        human_player=person,
        human_won=person is not None and winner == person,
        ai_difficulty=difficulty
        if type(difficulty) is int and 1 <= difficulty <= MOST_LEVELS
        else None,
        ai_type=kind if isinstance(kind, str) else None,
        total_moves=row["total_moves"],
        created_at=row["created_at"],
        completed_at=row.get("completed_at"),
    )


def _review(
    board_type: BoardType | None, num_players: int | None
) -> tuple[list[HumanGameMetadata], int]:
    discovery = get_discovery()
    databases = (
        discovery.find_databases_for_config(
            board_type.value, num_players, use_cache=False
        )
        if board_type and num_players
        else discovery.find_all_databases(use_cache=False)
    )
    games: dict[str, HumanGameMetadata] = {}
    skipped = 0
    for path in sorted({Path(info.path) for info in databases}):
        try:
            batch = []
            with GameReplayDB(str(path), read_only_snapshot=True) as db:
                while True:
                    rows = db.query_games(
                        board_type=board_type,
                        num_players=num_players,
                        source="human_vs_ai",
                        exclude_training_excluded=False,
                        limit=500,
                        offset=len(batch),
                    )
                    batch.extend(_summary(row) for row in rows)
                    if len(rows) < 500:
                        break
        except (
            OSError,
            sqlite3.Error,
            ValueError,
            TypeError,
            KeyError,
            ValidationError,
        ):
            skipped += 1
            continue
        for game in batch:
            if games.setdefault(game.game_id, game) != game:
                raise HTTPException(
                    status_code=409, detail="Conflicting review game copies"
                )
    return sorted(
        games.values(), key=lambda g: (g.created_at, g.game_id), reverse=True
    ), skipped


@router.get("/list")
async def list_human_games(
    response: Response,
    board_type: BoardType,
    num_players: int = Query(..., ge=2, le=4),
    human_wins_only: bool = False,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> HumanGamesListResponse:
    response.headers["Cache-Control"] = "private, no-store"
    games, skipped = await asyncio.to_thread(_review, board_type, num_players)
    if human_wins_only:
        games = [game for game in games if game.human_won]
    return HumanGamesListResponse(
        games=games[offset : offset + limit],
        total=len(games),
        has_more=offset + limit < len(games),
        skipped_databases=skipped,
    )


@router.get("/export", deprecated=True, status_code=410)
async def export_human_games_for_training() -> None:
    """The registry excludes all human games from training."""
    raise HTTPException(
        status_code=410, detail="Human games are reserved for evaluation"
    )


def _counts(games: list[HumanGameMetadata]) -> dict[str, int]:
    wins = sum(g.human_won for g in games)
    losses = sum(
        g.human_player is not None and g.winner is not None and not g.human_won
        for g in games
    )
    return {
        "total_games": len(games),
        "human_wins": wins,
        "human_losses": losses,
        "unassigned": len(games) - wins - losses,
    }


@router.get("/stats")
async def get_human_games_stats(
    response: Response,
    board_type: BoardType | None = None,
    num_players: int | None = Query(None, ge=2, le=4),
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "private, no-store"
    games, skipped = await asyncio.to_thread(_review, board_type, num_players)
    groups: dict[str, list[HumanGameMetadata]] = {}
    for g in games:
        groups.setdefault(f"{g.board_type.value}_{g.num_players}p", []).append(g)
    counts = _counts(games)
    decided = counts["human_wins"] + counts["human_losses"]
    return {
        **counts,
        "skipped_databases": skipped,
        "by_config": {k: _counts(v) for k, v in groups.items()},
        "human_win_rate": round(counts["human_wins"] / decided, 3) if decided else None,
    }
