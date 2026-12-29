"""Which judgement the levels use in games with points."""

from __future__ import annotations

from dataclasses import replace

from ..config.ladder_config import LadderTierConfig
from ..models import AIType, BoardType, GameState
from ..rules.multiplier_scoring import uses_multiplier_scoring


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
    if tier.difficulty < 4 or not _two_player_points(state, BoardType.SQUARE8, BoardType.HEX8):
        return tier
    return replace(tier, ai_type=AIType.MINIMAX, use_neural_net=False, turn_tactics=False, race_scoring=True)


def _two_player_points(state: GameState, *boards: BoardType) -> bool:
    return uses_multiplier_scoring(state) and state.board.type in boards and len(state.players) == 2
