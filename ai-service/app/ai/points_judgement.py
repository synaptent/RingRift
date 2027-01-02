"""Which judgement the levels use in games with points."""

from __future__ import annotations

import logging
import os
from dataclasses import replace

from ..config.ladder_config import LadderTierConfig
from ..models import AIType, BoardType, GameState
from ..rules.multiplier_scoring import uses_multiplier_scoring
from ..utils.paths import MODELS_DIR
from . import fast_turn_search
from .bot_program import program_of
from .easy_turn import EASY

logger = logging.getLogger(__name__)


def _easy_rows(*players: str) -> list[tuple[int, dict]]:
    """Random moves, these ``players`` of easy_turn.py and the one-step heuristic."""
    return [(1, {}), *((1 if name.startswith("best_of") else 2, {"whole_turn_ms": 5_000, "whole_turn_bot": name})
                       for name in players), (2, {})]


# The new ladder for two players on square8, 24 rings each to 48 points, a claim leaves a stack.
# One row a level, from level 1 up, in the order of strength, each measured against the one below it (games
# between programs, 28 to 30 Dec 2026, 400 for each step up to best reply; no games against people). A new
# row should surely win more than 60% of its games against the row below, and no more than about 75%. A row is
# the level of today it starts from and the fields that differ from it. When its program or network file is
# missing, it plays as that level of today.
NEW_LADDER: list[tuple[int, dict]] = [
    *_easy_rows("best_of_3", "best_of_6", "quarter", "half"),
    (2, {"whole_turn_ms": 5_000, "whole_turn_bot": "careful"}),  # the row above, but it often sees your win coming
    (3, {"whole_turn_ms": 10_000, "whole_turn_bot": "greedy"}),  # the best whole turn, no look ahead
    (3, {"whole_turn_ms": 10_000, "whole_turn_bot": "tree_4"}),  # the tree search with 4 trial games a turn
    (3, {"whole_turn_ms": 10_000, "whole_turn_bot": "tree_8"}),
    (4, {"ai_type": AIType.BRS, "think_time_ms": 1_000, "turn_limit": None}),  # best reply search
    (5, {"ai_type": AIType.MINIMAX, "think_time_ms": 1_000, "turn_limit": None}),
    # The two players around it, each in half of the turns, drawn turn by turn.
    (5, {"ai_type": AIType.MINIMAX, "think_time_ms": 1_000, "turn_limit": None,
         "whole_turn_ms": 15_000, "whole_turn_bot": "styles", "whole_turn_share": 0.5}),
    (6, {"whole_turn_ms": 15_000, "whole_turn_bot": "styles"}),  # one of six styles a game, mostly 2 to 3 s a turn
    (7, {"whole_turn_ms": 4_000, "whole_turn_style": "alpha_beta"}),
    (8, {"whole_turn_ms": 1_000, "whole_turn_style": "descent"}),
    (9, {"whole_turn_ms": 20_000, "whole_turn_bot": "tree"}),  # mostly 1 to 2 s a turn
    # The gumbel search with turn_net_square8_2p.bin and 2 s was no level above it: 52% [47, 56] of 400.
]
# The same for two players on hex8, 24 rings each to 60 points, a claim leaves a stack.
NEW_HEX8_LADDER: list[tuple[int, dict]] = [
    *_easy_rows("best_of_3", "quarter", "mostly"),
    (3, {"whole_turn_ms": 10_000, "whole_turn_bot": "greedy"}),
    (4, {"ai_type": AIType.BRS, "think_time_ms": 1_000, "turn_limit": None}),
    # 63.5% [60.1, 66.8] against the row above, and the row below 69% [66, 72] against it, 800 games each.
    (5, {"ai_type": AIType.MINIMAX, "think_time_ms": 300, "turn_limit": None}),
    (5, {"ai_type": AIType.MINIMAX, "think_time_ms": 1_000, "turn_limit": None}),
    (6, {"whole_turn_ms": 15_000, "whole_turn_bot": "styles"}),
    (7, {"whole_turn_ms": 1_000, "whole_turn_style": "alpha_beta"}),
    (8, {"whole_turn_ms": 1_500, "whole_turn_style": "descent"}),
    (9, {"whole_turn_ms": 300, "whole_turn_style": "gumbel", "whole_turn_net": "turn_net_hex8_2p.bin"}),
    # best_first with the same network and 3 s was no level above it: 57% [52, 62] of 400.
]
# Each board's new ladder and the points it plays to.
NEW_LADDERS: dict[BoardType, tuple[int, list[tuple[int, dict]]]] = {
    BoardType.SQUARE8: (48, NEW_LADDER), BoardType.HEX8: (60, NEW_HEX8_LADDER),
}


def new_ladder_enabled() -> bool:
    """Off unless RINGRIFT_NEW_LADDER=1."""
    return os.getenv("RINGRIFT_NEW_LADDER", "0").strip().lower() in {"1", "true", "yes", "on"}


def _rows(board: BoardType, num_players: int) -> list[tuple[int, dict]] | None:
    """The new ladder of these games, if it is on and there is one."""
    return NEW_LADDERS[board][1] if board in NEW_LADDERS and num_players == 2 and new_ladder_enabled() else None


def _row(level: int, state: GameState | None) -> tuple[int, dict]:
    """The row of ``level`` in this game: a level of today, 1 to 10, and what differs from it."""
    rows = _rows(state.board.type, len(state.players)) if state and _new_ladder_covers(state) else None
    return rows[min(level, len(rows)) - 1] if rows else (min(level, 10), {})


def level_of_today(level: int, state: GameState | None) -> int:
    """The level of today, 1 to 10, that a request for ``level`` starts from in this game."""
    return _row(level, state)[0]


def ladder_levels(tiers: list[LadderTierConfig]) -> list[tuple[int, dict, LadderTierConfig]]:
    """The levels a player can ask for, from today's ``tiers``: number, what the new ladder changes, tier of today."""
    levels = []
    for tier in tiers:
        rows = _rows(tier.board_type, tier.num_players)
        if rows is None:
            levels += [(tier.difficulty, {}, tier)] if tier.difficulty <= 10 else []
        else:
            levels += [(n, fields, tier) for n, (today, fields) in enumerate(rows, 1) if today == tier.difficulty]
    return levels


def missing_parts(fields: dict) -> list[str]:
    """What a level with these ``fields`` needs and this server lacks. It then plays as without the new ladder."""
    if not fields.get("whole_turn_ms"):
        return []
    core = fast_turn_search.get_core()
    if core is None:
        return ["the compiled turn search (app/ai/native/build.py)"]
    bot, net = fields.get("whole_turn_bot"), fields.get("whole_turn_net")
    if bot and bot not in EASY and not os.access(program_of(bot), os.X_OK):
        return [f"{program_of(bot).name} (app/ai/native/build_bots.py)"]
    if net:
        try:
            core.net(MODELS_DIR / net)
        except ValueError:
            return [f"models/{net}"]
    return []


def new_ladder_missing() -> list[str]:
    """The missing parts of every level of the new ladder, for the log at the start."""
    return [f"{board.value} level {level}: {part}" for board, (_, ladder) in NEW_LADDERS.items()
            for level, (_, fields) in enumerate(ladder, 1) for part in missing_parts(fields)]


def log_missing_parts() -> None:
    """At the start of the service: an error for each missing part of the new ladder, if it is on."""
    for part in new_ladder_missing() if new_ladder_enabled() else ():
        logger.error("[New ladder] Missing, its level plays as without the new ladder: %s", part)


def new_ladder_rules(board: BoardType) -> dict:
    """The rules options a game needs for the new ladder of ``board``."""
    return {"scoring": "multiplier", "pointsTarget": NEW_LADDERS[board][0], "ringsPerPlayer": 24, "territoryClaim": "keep-a-stack"}


def _new_ladder_covers(state: GameState) -> bool:
    options = state.rules_options or {}
    return (_two_player_points(state, *NEW_LADDERS) and not options.get("leaveRing")  # not measured with it
            and all(options.get(name) == value for name, value in new_ladder_rules(state.board.type).items()))


def hand_judgement_is_better(state: GameState, ai_type: AIType) -> bool:
    """Two players on square8 with points: the networks learned the rules without points.

    With the same search and 2 s a turn the hand judgement beat them in 36 of 40 games
    (Descent), 29 of 40 (MCTS) and 29 of 40 (minimax), 28 Dec 2026. The hex8 networks
    held up in the same test (13, 13 and 22 of 40 for the hand judgement). Other boards
    and player counts are not measured; they keep their networks. Gumbel search needs one.
    """
    return _two_player_points(state, BoardType.SQUARE8) and ai_type in (AIType.MINIMAX, AIType.DESCENT, AIType.MCTS)


def points_level(tier: LadderTierConfig, state: GameState, level: int) -> LadderTierConfig:
    """The tier as it plays this game: another one only in two-player games
    with points on square8 and hex8. ``level`` is the number asked for, ``tier`` that of ``level_of_today``.

    Levels 4 to 10 search with minimax for the time they have and judge by points_value
    (AIConfig.race_scoring). Played offline, 24 rings each to 48 points, 28 Dec 2026:
    level 5 beat itself with the hand judgement in 30 of 40 games. With points_value
    minimax beat Descent at level 6 in 30 of 40. Against three other kinds of player
    the new level 6 won 28 of 120, the old one 2.
    Hex8, 24 rings each to 60 points, 29 Dec 2026, against the same level with its
    network and search: levels 4, 6, 8 and 10 won 38, 39, 40 and 40 of 40 games.
    """
    if tier.difficulty >= 4 and _two_player_points(state, BoardType.SQUARE8, BoardType.HEX8):
        tier = replace(tier, ai_type=AIType.MINIMAX, use_neural_net=False, turn_tactics=False, race_scoring=True)
    fields = _row(level, state)[1]
    return replace(tier, **fields) if fields else tier


def _two_player_points(state: GameState, *boards: BoardType) -> bool:
    return uses_multiplier_scoring(state) and state.board.type in boards and len(state.players) == 2
