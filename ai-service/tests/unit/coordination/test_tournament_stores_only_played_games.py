"""The tournaments store and report only games that were really played."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.coordination import tournament_execution_mixin
from app.coordination.tournament_daemon import (
    TournamentDaemon,
    TournamentDaemonConfig,
    reset_tournament_daemon,
)
from app.training import elo_service, game_gauntlet
from app.training.elo_service import EloService

GAMES = 4
FAILED = RuntimeError("made-up game failure")
# The tournaments count seats from 0 and swap them after each game, so A sits at 0, 1, 0, 1.
A_WINS = [{"winner": 0}, {"winner": 1}, {"winner": 0}, {"winner": 1}]
B_WINS = [{"winner": 1}, {"winner": 0}, {"winner": 1}, {"winner": 0}]
DRAW = {"winner": None}


@pytest.fixture
def daemon():
    reset_tournament_daemon()
    yield TournamentDaemon(
        config=TournamentDaemonConfig(
            topn_roundrobin_configs=["square8_2p"],
            topn_roundrobin_games_per_matchup=GAMES,
            topn_roundrobin_min_elo_games=0,
            cross_config_families=[["square8_2p", "square8_3p"]],
            cross_config_games_per_matchup=GAMES,
        )
    )
    reset_tournament_daemon()


@pytest.fixture
def ratings(tmp_path, monkeypatch):
    """A temporary rating database with two networks that have no game yet."""
    service = EloService(db_path=tmp_path / "elo.db")
    for name in ("net_a", "net_b"):
        service.get_rating(name, "square8", 2)
    monkeypatch.setattr(elo_service, "get_elo_service", lambda *args, **kwargs: service)
    return service


@pytest.fixture
def events(monkeypatch):
    sent: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        tournament_execution_mixin,
        "safe_emit_event",
        lambda event_type, payload, **kwargs: sent.append((event_type, payload)),
    )
    return sent


@pytest.fixture(autouse=True)
def networks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    found = {("square8", 2): Path("models/two.pth"), ("square8", 3): Path("models/three.pth")}
    monkeypatch.setattr("app.models.discovery.find_tournament_models", lambda *args, **kwargs: found)


def _games(monkeypatch, outcomes) -> None:
    monkeypatch.setattr(game_gauntlet, "create_neural_ai", MagicMock())
    monkeypatch.setattr(game_gauntlet, "play_single_game", MagicMock(side_effect=list(outcomes)))


def _stored(service: EloService) -> list[str | None]:
    """The winner of each stored result."""
    return [row["winner_id"] for row in service._get_connection().execute("SELECT winner_id FROM match_history")]


def _numbers(service: EloService, name: str) -> tuple[float, int]:
    rating = service.get_rating(name, "square8", 2)
    return rating.rating, rating.games_played


@pytest.mark.asyncio
async def test_top_networks_store_nothing_when_every_game_fails(daemon, ratings, events, monkeypatch, caplog):
    _games(monkeypatch, [FAILED] * GAMES)
    before = [_numbers(ratings, name) for name in ("net_a", "net_b")]

    with caplog.at_level(logging.INFO):
        result = await daemon._run_topn_roundrobin_tournament()

    assert _stored(ratings) == []
    assert [_numbers(ratings, name) for name in ("net_a", "net_b")] == before
    assert result["success"] is False
    assert "4 games failed" in result["error"]
    assert result["total_games"] == 0
    (matchup,) = result["config_results"]["square8_2p"]["matchups"].values()
    assert (matchup["games"], matchup["wins_a"], matchup["win_rate_a"]) == (0, 0, None)
    assert "4 of 4 games failed, nothing stored for them" in caplog.text
    assert events == []


@pytest.mark.asyncio
async def test_top_networks_store_as_many_results_as_games_played(daemon, ratings, events):
    """With the real game function, and network files that don't exist."""
    result = await daemon._run_topn_roundrobin_tournament()

    assert len(_stored(ratings)) == result["total_games"]
    assert result["success"] is (result["total_games"] > 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcomes", "winners", "wins_a", "win_rate_a"),
    [
        (A_WINS, ["net_a"] * 4, 4, 1.0),
        (B_WINS, ["net_b"] * 4, 0, 0.0),
        ([A_WINS[0], FAILED, FAILED, FAILED], ["net_a"], 1, 1.0),
        ([FAILED, B_WINS[1], FAILED, FAILED], ["net_b"], 0, 0.0),
        ([A_WINS[0], B_WINS[1], FAILED, DRAW], ["net_a", "net_b", None], 1, 1 / 3),
        ([DRAW] * 4, [None] * 4, 0, 0.0),
    ],
    ids=["a-wins-all", "b-wins-all", "one-win", "one-loss", "one-of-each", "all-draws"],
)
async def test_top_networks_store_each_finished_game_once(
    daemon, ratings, events, monkeypatch, outcomes, winners, wins_a, win_rate_a
):
    _games(monkeypatch, outcomes)

    result = await daemon._run_topn_roundrobin_tournament()

    (matchup,) = result["config_results"]["square8_2p"]["matchups"].values()
    first, second = matchup["model_a"], matchup["model_b"]
    expected = [{"net_a": first, "net_b": second, None: None}[winner] for winner in winners]
    assert sorted(_stored(ratings), key=str) == sorted(expected, key=str)
    assert _numbers(ratings, first)[1] == _numbers(ratings, second)[1] == len(winners)
    assert (matchup["games"], matchup["wins_a"]) == (len(winners), wins_a)
    assert matchup["win_rate_a"] == pytest.approx(win_rate_a)
    assert result["total_games"] == len(winners)
    assert result["success"] is True
    ((event_type, payload),) = events
    assert event_type == "topn_roundrobin_completed"
    assert payload["total_games"] == len(winners)
    json.dumps(payload)


@pytest.mark.asyncio
async def test_configurations_report_no_success_when_every_game_fails(daemon, ratings, events, monkeypatch, caplog):
    _games(monkeypatch, [FAILED] * GAMES)

    with caplog.at_level(logging.INFO):
        result = await daemon._run_cross_config_tournament()

    assert _stored(ratings) == []
    assert result["success"] is False
    assert "4 games failed" in result["error"]
    assert "4 of 4 games failed" in caplog.text
    assert events == []


@pytest.mark.asyncio
async def test_failed_games_never_raise_a_configuration_win_rate(daemon, ratings, events, monkeypatch):
    """The self-play scheduler raises a weight above 60%: one win and three failures aren't 100%."""
    _games(monkeypatch, [A_WINS[0], FAILED, FAILED, FAILED])

    result = await daemon._run_cross_config_tournament()

    assert _stored(ratings) == []
    assert result["success"] is True
    assert result["total_games"] == 1
    ((_, payload),) = events
    (family,) = payload["family_results"].values()
    (matchup,) = family["matchups"].values()
    assert matchup["games"] == 1
    assert matchup["win_rate_a"] == 0.25


@pytest.mark.asyncio
async def test_versions_report_no_success_without_a_game(daemon, ratings):
    """An empty models folder gives no pairing, so there is nothing to call a success."""
    result = await daemon._run_cross_nn_tournament()

    assert _stored(ratings) == []
    assert result["games_played"] == 0
    assert result["success"] is False
    assert result["error"]
