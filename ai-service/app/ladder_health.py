"""Parts of the ladder health check: its query, and the rows of the new ladder."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from fastapi import HTTPException

from .ai.easy_turn import EASY
from .ai.points_judgement import NEW_LADDERS, new_ladder_enabled, new_ladder_rules
from .config.ladder_config import LadderTierConfig
from .models import AI_BOARDS


def checked_board(board_type: str | None, num_players: int | None, difficulty: int | None) -> str | None:
    """The board asked for, in lower case. A query no ladder can answer is a 400."""
    board = board_type.strip().lower() if board_type else None
    allowed = {known.value for known in AI_BOARDS}
    if board and board not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported board_type={board_type!r}; expected one of {sorted(allowed)}",
        )
    if num_players is not None and num_players not in (2, 3, 4):
        raise HTTPException(status_code=400, detail="num_players must be 2, 3, or 4")
    most = max(len(rows) for _, rows in NEW_LADDERS.values()) if new_ladder_enabled() else 10
    if difficulty is not None and not 1 <= difficulty <= most:
        raise HTTPException(status_code=400, detail=f"difficulty must be between 1 and {most}")
    return board


def new_ladder_row(level: int, tier: LadderTierConfig, fields: dict, whole_turn: str) -> dict[str, Any]:
    """A level of the new ladder, with all its parts, as it plays the rules that ladder covers.

    ``whole_turn`` is the name of the whole-turn player in replies.
    """
    tier, net = replace(tier, **fields), fields.get("whole_turn_net")
    kind = "heuristic" if tier.whole_turn_bot == "careful" else "easy" if tier.whole_turn_bot in EASY else whole_turn if tier.whole_turn_ms else tier.ai_type.value
    # Two levels of one board can be minimax. The picker names a level by its player, so they need two names.
    method = "minimax_brief" if kind == "minimax" and (tier.think_time_ms or 1_000) < 1_000 else kind
    return {
        "difficulty": level,
        "board_type": tier.board_type.value,
        "num_players": tier.num_players,
        "ai_type": kind,
        "use_neural_net": net is not None,
        "randomness": 0.0,
        # The time of a bot program is a limit it seldom comes near: not reported as thinking time.
        "think_time_ms": None if tier.whole_turn_bot else tier.whole_turn_ms or tier.think_time_ms,
        "model_id": net,
        "heuristic_profile_id": None,
        "availability": "available",
        "overridden": False,
        "rules": new_ladder_rules(tier.board_type),
        "artifacts": {"new_ladder": {
            "player": f"{tier.ai_type.value}_or_{tier.whole_turn_bot}" if tier.whole_turn_share < 1 else tier.whole_turn_bot or (tier.whole_turn_style if tier.whole_turn_ms else method),
            "missing": [],
        }},
    }
