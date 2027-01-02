"""Administrative inspection of historical shadow models.

Human play is reserved for evaluation. The retired update and comparison
endpoints cannot create, copy or change any weights, or play games.
"""

from __future__ import annotations

import asyncio
import stat as stat_mod
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/online-learning", tags=["online-learning"])
SHADOW_MODEL_DIR = Path("models/shadow")


@router.post("/learn_from_game", deprecated=True, status_code=410)
async def learn_from_game() -> None:
    """Human games are excluded from training, including model updates."""
    raise HTTPException(
        status_code=410, detail="Human games are reserved for evaluation"
    )


def _scan_shadow_models(shadow_dir: Path) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    if shadow_dir.exists():
        # Unlike glob, iterdir fails when the folder cannot be read
        matched = sorted(
            (path for path in shadow_dir.iterdir() if path.match("*_online.pth")),
            key=lambda p: p.name,
        )
        for model_file in matched:
            try:
                file_stat = model_file.stat()
            except FileNotFoundError:
                continue
            if not stat_mod.S_ISREG(file_stat.st_mode):
                continue
            models.append(
                {
                    "name": model_file.name,
                    "path": str(model_file),
                    "size_mb": round(file_stat.st_size / (1024 * 1024), 2),
                    "modified": file_stat.st_mtime,
                }
            )
    return models


@router.get("/shadow_models")
async def list_shadow_models() -> dict[str, Any]:
    """List all shadow models and their status.

    Returns information about shadow models that once received
    online updates. Fails when the folder or a file cannot be read.
    """
    models = await asyncio.to_thread(_scan_shadow_models, SHADOW_MODEL_DIR)

    return {
        "shadow_model_dir": str(SHADOW_MODEL_DIR),
        "models": models,
        "count": len(models),
    }


@router.post("/validate_merge/{board_type}/{num_players}", deprecated=True, status_code=410)
async def validate_shadow_for_merge() -> None:
    """The comparison of a shadow model with the canonical model is retired."""
    raise HTTPException(status_code=410, detail="The comparison of shadow models is retired")
