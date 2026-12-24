"""Administrative inspection of historical shadow models.

Human play is reserved for evaluation. The retired update endpoint cannot
create, copy or change any weights.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Path as FastAPIPath, Query

from app.models import BoardType

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/online-learning", tags=["online-learning"])
SHADOW_MODEL_DIR = Path("models/shadow")
_VALID_BOARD_TYPES = frozenset(bt.value for bt in BoardType)
MAX_VALIDATION_GAMES = 200


def _validate_model_config(board_type: str | BoardType, num_players: int) -> tuple[str, int]:
    board_value = board_type.value if isinstance(board_type, BoardType) else board_type
    if not isinstance(board_value, str) or board_value not in _VALID_BOARD_TYPES:
        raise ValueError(f"Unsupported board_type: {board_type!r}")
    if type(num_players) is not int or not 2 <= num_players <= 4:
        raise ValueError(f"Unsupported num_players: {num_players!r}")
    return board_value, num_players


@router.post("/learn_from_game", deprecated=True, status_code=410)
async def learn_from_game() -> None:
    """Human games are excluded from training, including model updates."""
    raise HTTPException(
        status_code=410, detail="Human games are reserved for evaluation"
    )


def _get_shadow_model_path(board_type: str | BoardType, num_players: int) -> Path:
    """Get path for shadow model that receives online updates."""
    board_value, players = _validate_model_config(board_type, num_players)
    return SHADOW_MODEL_DIR / f"{board_value}_{players}p_online.pth"


def _get_canonical_model_path(board_type: str | BoardType, num_players: int) -> Path:
    """Get path for canonical model to copy for shadow model."""
    board_value, players = _validate_model_config(board_type, num_players)
    return Path(f"models/canonical_{board_value}_{players}p.pth")


@router.get("/shadow_models")
async def list_shadow_models() -> dict[str, Any]:
    """List all shadow models and their status.

    Returns information about shadow models that have received
    online updates and are candidates for merging.
    """
    models: list[dict[str, Any]] = []

    if SHADOW_MODEL_DIR.exists():
        for model_file in SHADOW_MODEL_DIR.glob("*_online.pth"):
            try:
                stat = model_file.stat()
            except FileNotFoundError:
                continue
            models.append(
                {
                    "name": model_file.name,
                    "path": str(model_file),
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "modified": stat.st_mtime,
                }
            )

    return {
        "shadow_model_dir": str(SHADOW_MODEL_DIR),
        "models": models,
        "count": len(models),
    }


@router.post("/validate_merge/{board_type}/{num_players}")
async def validate_shadow_for_merge(
    board_type: BoardType,
    num_players: int = FastAPIPath(..., ge=2, le=4),
    games: int = Query(20, ge=1, le=MAX_VALIDATION_GAMES),
) -> dict[str, Any]:
    """Validate if shadow model should be merged into canonical.

    Runs a mini-gauntlet between shadow and canonical models.
    Shadow must win >= 55% to be considered for merge.

    Args:
        board_type: Board type (e.g., hex8)
        num_players: Number of players (2-4)
        games: Number of games to play (default: 20)

    Returns:
        Validation results including win rate and merge recommendation
    """
    shadow_path = _get_shadow_model_path(board_type, num_players)
    canonical_path = _get_canonical_model_path(board_type, num_players)

    if not shadow_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Shadow model not found: {shadow_path}",
        )

    if not canonical_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Canonical model not found: {canonical_path}",
        )

    def _run_validation() -> dict[str, Any]:
        # Import gauntlet runner
        try:
            from app.training.game_gauntlet import run_gauntlet_evaluation
        except ImportError:
            return {
                "error": "Gauntlet module not available",
                "shadow_wins": 0,
                "total_games": 0,
                "win_rate": 0.0,
                "should_merge": False,
            }

        # Run mini-gauntlet
        try:
            results = run_gauntlet_evaluation(
                model_path=str(shadow_path),
                board_type=board_type.value,
                num_players=num_players,
                opponent_model=str(canonical_path),
                num_games=games,
            )

            shadow_wins = results.get("wins", 0)
            total = results.get("total", games)
            win_rate = shadow_wins / total if total > 0 else 0.0

            return {
                "shadow_wins": shadow_wins,
                "total_games": total,
                "win_rate": round(win_rate, 3),
                "should_merge": win_rate >= 0.55,
                "threshold": 0.55,
            }

        except Exception as e:
            logger.error(f"Gauntlet validation failed: {e}")
            return {
                "error": str(e),
                "shadow_wins": 0,
                "total_games": 0,
                "win_rate": 0.0,
                "should_merge": False,
            }

    result = await asyncio.to_thread(_run_validation)
    return result
