"""A rating game counts even if the database it should be stored in is locked."""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import replace
from itertools import groupby

import pytest

from app.models import AIConfig, BoardType


class _LockedRecorder:
    """Notes what it is asked. The step named in locked meets a lock the second time, or at once if there is only one."""

    locked = "add_move"

    def __init__(self, *args, **details):
        self.asked = []
        _LockedRecorder.last = self

    def _step(self, name):
        self.asked.append(name)
        if name == self.locked and (name != "add_move" or self.asked.count(name) == 2):
            raise sqlite3.OperationalError("database is locked")

    def __enter__(self):
        self._step("__enter__")
        return self

    def add_move(self, *args, **details):
        self._step("add_move")

    def finalize(self, *args, **details):
        self._step("finalize")

    def __exit__(self, *args):
        self._step("__exit__")


class _ThreeMoves:
    """Chooses three random moves, then none."""

    def __init__(self, seat):
        from app.ai.random_ai import RandomAI

        self._moves = 3
        self._ai = RandomAI(seat, AIConfig(difficulty=1, rng_seed=1))

    def select_move(self, state):
        self._moves -= 1
        return self._ai.select_move(state) if self._moves >= 0 else None


# The step that meets the lock, and what is still asked: after it only __exit__(), which removes the game
ASKED = {
    "__enter__": ["__enter__", "__exit__"],
    "add_move": ["__enter__", "add_move", "__exit__"],
    "finalize": ["__enter__", "add_move", "finalize", "__exit__"],
    "__exit__": ["__enter__", "add_move", "finalize", "__exit__"],
}


@pytest.fixture(autouse=True, params=ASKED)
def asked(request, monkeypatch):
    monkeypatch.setattr(_LockedRecorder, "locked", request.param)
    monkeypatch.setattr("app.db.unified_recording.UnifiedGameRecorder", _LockedRecorder)
    monkeypatch.setattr("app.db.unified_recording.is_recording_enabled", lambda: True)
    return ASKED[request.param]


def _check(recorder, asked, caplog):
    assert [step for step, _ in groupby(recorder.asked)] == asked
    left = [r.levelname for r in caplog.records if "An unfinished game may be left in the database" in r.getMessage()]
    assert left == (["WARNING"] if recorder.locked == "__exit__" else [])
    if recorder.locked == "add_move":
        assert recorder.asked.count("add_move") == 2


def test_in_the_tier_evaluation(monkeypatch, caplog, asked):
    from app.training import tier_eval_runner
    from app.training.tier_eval_config import TierEvaluationConfig, TierOpponentConfig

    monkeypatch.setattr(
        tier_eval_runner, "_create_ladder_ai_instance", lambda **details: _ThreeMoves(details["player_number"]))
    make_env = tier_eval_runner.make_env
    monkeypatch.setattr(tier_eval_runner, "make_env", lambda config: make_env(replace(config, allow_early_cutoff=True)))
    opponent = TierOpponentConfig(id="random", description="", difficulty=1)
    tier = TierEvaluationConfig(
        tier_name="made up", display_name="made up", board_type=BoardType.SQUARE8, num_players=2, num_games=1,
        candidate_difficulty=1, time_budget_ms=None, opponents=[opponent])

    stats = tier_eval_runner._play_matchup(tier, opponent, base_seed=1, max_moves_override=3, recording_config=object())

    assert (stats.games, stats.wins + stats.losses + stats.draws) == (1, 1)
    _check(_LockedRecorder.last, asked, caplog)


def test_in_the_composite_gauntlet(monkeypatch, caplog, asked):
    from app.tournament import composite_gauntlet

    monkeypatch.setattr(composite_gauntlet, "get_elo_service", lambda: None)
    monkeypatch.setattr("app.training.env.get_theoretical_max_moves", lambda *args: 3)
    gauntlet = composite_gauntlet.CompositeGauntlet(board_type="square8")
    monkeypatch.setattr(gauntlet, "_create_composite_ai", lambda **details: _ThreeMoves(1))
    monkeypatch.setattr(gauntlet, "_create_baseline_ai", lambda **details: _ThreeMoves(2))

    result = asyncio.run(gauntlet._play_single_game("made up", "random", None, "policy_only", recording_config=object()))

    assert result is not None
    assert result["game_length"] == 3
    _check(_LockedRecorder.last, asked, caplog)
