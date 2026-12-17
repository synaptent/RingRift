"""Every live (board, players, level) resolves to an explicit ladder tier.

Before 15 Dec 2026 hex8 3-4p had no ladder entries, so /ai/move fell back
to the generic (square8 2p) difficulty profiles and level 4 ran minimax
with the 3-4p NNUE, an evaluation the square8 3-4p ladder had dropped
because it lost to the hand-written evaluation.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.config.ladder_config import get_ladder_tier_config, list_ladder_tiers
from app.models import AIType, BoardType

BOARDS = (BoardType.SQUARE8, BoardType.HEX8, BoardType.SQUARE19, BoardType.HEXAGONAL)
PLAYER_COUNTS = (2, 3, 4)
LEVELS = range(1, 11)

# Level 1 is intentionally generic on every board except square8 2p and
# hex8 2p: /ai/move falls back to the canonical level-1 profile, which is
# the random AI (no model, no search), the same as the explicit D1 tiers.
INTENTIONALLY_GENERIC = {
    (1, board, players)
    for board in BOARDS
    for players in PLAYER_COUNTS
    if (board, players) not in {(BoardType.SQUARE8, 2), (BoardType.HEX8, 2)}
}


@pytest.mark.parametrize("board", BOARDS, ids=lambda b: b.value)
@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_every_level_resolves_to_a_ladder_tier(board: BoardType, players: int) -> None:
    for level in LEVELS:
        key = (level, board, players)
        if key in INTENTIONALLY_GENERIC:
            with pytest.raises(KeyError):
                get_ladder_tier_config(level, board, players)
            continue
        tier = get_ladder_tier_config(level, board, players)
        assert (tier.difficulty, tier.board_type, tier.num_players) == key


def test_generic_level_one_is_the_random_ai() -> None:
    from app.main import _get_difficulty_profile

    profile = _get_difficulty_profile(1)
    assert profile["ai_type"] == AIType.RANDOM
    assert not profile.get("use_neural_net", False)


def test_no_multiplayer_tier_uses_nnue_minimax() -> None:
    offenders = [
        (t.difficulty, t.board_type.value, t.num_players, t.model_id)
        for t in list_ladder_tiers()
        if t.num_players >= 3 and t.ai_type == AIType.MINIMAX and t.use_neural_net
    ]
    assert offenders == []


@pytest.mark.parametrize("players", (3, 4))
def test_hex8_multiplayer_ladder_mirrors_square8(players: int) -> None:
    for level in range(2, 11):
        hex8 = get_ladder_tier_config(level, BoardType.HEX8, players)
        sq8 = get_ladder_tier_config(level, BoardType.SQUARE8, players)
        assert hex8.ai_type == sq8.ai_type, level
        assert hex8.use_neural_net == sq8.use_neural_net, level
        assert hex8.think_time_ms == sq8.think_time_ms, level
        assert hex8.heuristic_profile_id == f"heuristic_v1_hex8_{players}p"
        if hex8.use_neural_net:
            assert hex8.model_id == f"canonical_hex8_{players}p"


def test_generic_fallback_never_runs_multiplayer_nnue_minimax() -> None:
    """A request with no ladder tier must not load the 3-4p NNUE."""
    from app.main import _generic_profile_use_neural_net, _get_difficulty_profile

    profile = _get_difficulty_profile(4)
    assert profile["ai_type"] == AIType.MINIMAX and profile["use_neural_net"]
    assert _generic_profile_use_neural_net(profile, AIType.MINIMAX, 2) is True
    assert _generic_profile_use_neural_net(profile, AIType.MINIMAX, 3) is False
    assert _generic_profile_use_neural_net(profile, AIType.MINIMAX, 4) is False
    # Network-backed search AIs keep their network.
    p5 = _get_difficulty_profile(5)
    assert _generic_profile_use_neural_net(p5, AIType.DESCENT, 4) is True
