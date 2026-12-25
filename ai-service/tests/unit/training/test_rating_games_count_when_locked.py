"""A rating game counts even if the database it should be stored in is locked."""

from __future__ import annotations

import asyncio
import sqlite3

import pytest

from app.models import AIConfig, BoardType


class _LockedRecorder:
    def __init__(self, *args, **details):
        self.asked = []
        _LockedRecorder.last = self

    def __enter__(self):
        return self

    def _fail(self, *args, **details):
        self.asked.append(1)
        raise sqlite3.OperationalError("database is locked")

    add_move = finalize = __exit__ = _fail


class _ThreeMoves:
    """Chooses three random moves, then none."""

    def __init__(self, seat):
        from app.ai.random_ai import RandomAI

        self._moves = 3
        self._ai = RandomAI(seat, AIConfig(difficulty=1, rng_seed=1))

    def select_move(self, state):
        self._moves -= 1
        return self._ai.select_move(state) if self._moves >= 0 else None


@pytest.fixture(autouse=True)
def locked(monkeypatch):
    monkeypatch.setattr("app.db.unified_recording.UnifiedGameRecorder", _LockedRecorder)
    monkeypatch.setattr("app.db.unified_recording.is_recording_enabled", lambda: True)


def test_in_the_tier_evaluation(monkeypatch):
    from app.training import tier_eval_runner
    from app.training.tier_eval_config import TierEvaluationConfig, TierOpponentConfig

    monkeypatch.setattr(
        tier_eval_runner, "_create_ladder_ai_instance", lambda **details: _ThreeMoves(details["player_number"]))
    opponent = TierOpponentConfig(id="random", description="", difficulty=1)
    tier = TierEvaluationConfig(
        tier_name="made up", display_name="made up", board_type=BoardType.SQUARE8, num_players=2, num_games=1,
        candidate_difficulty=1, time_budget_ms=None, opponents=[opponent])

    stats = tier_eval_runner._play_matchup(tier, opponent, base_seed=1, max_moves_override=3, recording_config=object())

    assert (stats.games, stats.wins + stats.losses + stats.draws) == (1, 1)
    assert len(_LockedRecorder.last.asked) >= 4


def test_in_the_composite_gauntlet(monkeypatch):
    from app.tournament import composite_gauntlet

    monkeypatch.setattr(composite_gauntlet, "get_elo_service", lambda: None)
    gauntlet = composite_gauntlet.CompositeGauntlet(board_type="square8")
    monkeypatch.setattr(gauntlet, "_create_composite_ai", lambda **details: _ThreeMoves(1))
    monkeypatch.setattr(gauntlet, "_create_baseline_ai", lambda **details: _ThreeMoves(2))

    result = asyncio.run(gauntlet._play_single_game("made up", "random", None, "policy_only", recording_config=object()))

    assert result is not None
    assert result["game_length"] >= 3
    assert len(_LockedRecorder.last.asked) == result["game_length"] + 2
