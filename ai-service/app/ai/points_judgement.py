"""Which judgement the levels use in games with points."""

from __future__ import annotations

import logging
import os
from dataclasses import replace

from ..config.ladder_config import LadderTierConfig
from ..models import AIType, BoardType, GameState
from ..rules.multiplier_scoring import points_target, uses_multiplier_scoring
from ..utils.paths import MODELS_DIR
from . import fast_turn_search
from .bot_program import program_of

logger = logging.getLogger(__name__)

# The new ladder for two players on square8, 24 rings each to 48 points, a claim leaves a stack:
# ten approaches in the order of their strength, each measured against the one below it
# (12,000 games between programs, 28 and 29 Dec 2026; no games against people). Levels 1 and 2
# stay as they are. Fields not named here, and what a level does when its program or
# network file is missing, are those of the level without this table.
NEW_LADDER: dict[int, dict] = {
    3: {"whole_turn_ms": 10_000, "whole_turn_bot": "greedy"},  # the best whole turn, no look ahead
    4: {"ai_type": AIType.BRS, "think_time_ms": 1_000, "turn_limit": None},  # best reply search
    5: {"ai_type": AIType.MINIMAX, "think_time_ms": 1_000, "turn_limit": None},
    6: {"whole_turn_ms": 15_000, "whole_turn_bot": "styles"},  # one of six styles a game, mostly 2 to 3 s a turn
    7: {"whole_turn_ms": 500, "whole_turn_style": "alpha_beta"},
    8: {"whole_turn_ms": 1_000, "whole_turn_style": "descent"},
    9: {"whole_turn_ms": 20_000, "whole_turn_bot": "tree"},  # mostly 1 to 2 s a turn
    10: {"whole_turn_ms": 2_000, "whole_turn_style": "gumbel", "whole_turn_net": "turn_net_square8_2p.bin"},
}
# The same for two players on hex8, 24 rings each to 60 points, a claim leaves a stack. Levels 5 to 9
# beat the one below in 65 to 89% of 80 games (29 Dec 2026). DRAFT: levels 3 and 4 are not measured in
# these places, and level 10 is not shown to be stronger than level 9 (60% [50, 71]).
NEW_HEX8_LADDER: dict[int, dict] = {
    3: {"whole_turn_ms": 10_000, "whole_turn_bot": "greedy"},
    4: {"ai_type": AIType.BRS, "think_time_ms": 1_000, "turn_limit": None},
    5: {"ai_type": AIType.MINIMAX, "think_time_ms": 1_000, "turn_limit": None},
    6: {"whole_turn_ms": 15_000, "whole_turn_bot": "styles"},
    7: {"whole_turn_ms": 1_000, "whole_turn_style": "alpha_beta"},
    8: {"whole_turn_ms": 1_500, "whole_turn_style": "descent"},
    9: {"whole_turn_ms": 300, "whole_turn_style": "gumbel", "whole_turn_net": "turn_net_hex8_2p.bin"},
    10: {"whole_turn_ms": 3_000, "whole_turn_style": "best_first", "whole_turn_net": "turn_net_hex8_2p.bin"},
}
# Each board's new ladder and the points it plays to.
NEW_LADDERS: dict[BoardType, tuple[int, dict[int, dict]]] = {
    BoardType.SQUARE8: (48, NEW_LADDER), BoardType.HEX8: (60, NEW_HEX8_LADDER),
}


def new_ladder_enabled() -> bool:
    """Off unless RINGRIFT_NEW_LADDER=1."""
    return os.getenv("RINGRIFT_NEW_LADDER", "0").strip().lower() in {"1", "true", "yes", "on"}


def new_ladder_level(board: BoardType, num_players: int, level: int) -> dict | None:
    """The fields of this level in the new ladder, or None: it is off or leaves the level as it is."""
    if board not in NEW_LADDERS or num_players != 2 or not new_ladder_enabled():
        return None
    return NEW_LADDERS[board][1].get(level)


def missing_parts(fields: dict) -> list[str]:
    """What a level with these ``fields`` needs and this server lacks. It then plays as without the new ladder."""
    if not fields.get("whole_turn_ms"):
        return []
    core = fast_turn_search.get_core()
    if core is None:
        return ["the compiled turn search (app/ai/native/build.py)"]
    bot, net = fields.get("whole_turn_bot"), fields.get("whole_turn_net")
    if bot and not os.access(program_of(bot), os.X_OK):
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
            for level, fields in ladder.items() for part in missing_parts(fields)]


def log_missing_parts() -> None:
    """At the start of the service: an error for each missing part of the new ladder, if it is on."""
    for part in new_ladder_missing() if new_ladder_enabled() else ():
        logger.error("[New ladder] Missing, its level plays as without the new ladder: %s", part)


def _new_ladder_covers(state: GameState) -> bool:
    options = state.rules_options or {}
    return (_two_player_points(state, *NEW_LADDERS) and points_target(state) == NEW_LADDERS[state.board.type][0]
            and options.get("ringsPerPlayer") == 24 and options.get("territoryClaim") == "keep-a-stack")


def hand_judgement_is_better(state: GameState, ai_type: AIType) -> bool:
    """Two players on square8 with points: the networks learned the rules without points.

    With the same search and 2 s a turn the hand judgement beat them in 36 of 40 games
    (Descent), 29 of 40 (MCTS) and 29 of 40 (minimax), 28 Dec 2026. The hex8 networks
    held up in the same test (13, 13 and 22 of 40 for the hand judgement). Other boards
    and player counts are not measured; they keep their networks. Gumbel search needs one.
    """
    return _two_player_points(state, BoardType.SQUARE8) and ai_type in (AIType.MINIMAX, AIType.DESCENT, AIType.MCTS)


def points_level(tier: LadderTierConfig, state: GameState) -> LadderTierConfig:
    """The tier as it plays this game: another one only in two-player games
    with points on square8 and hex8.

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
    if new_ladder_enabled() and _new_ladder_covers(state):
        tier = replace(tier, **NEW_LADDERS[state.board.type][1].get(tier.difficulty, {}))
    return tier


def _two_player_points(state: GameState, *boards: BoardType) -> bool:
    return uses_multiplier_scoring(state) and state.board.type in boards and len(state.players) == 2
