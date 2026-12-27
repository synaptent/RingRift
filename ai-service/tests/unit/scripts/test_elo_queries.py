"""The Elo leaderboard, its alerts and the cluster status page rank the same models."""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from app.monitoring.unified_cluster_monitor import EloStatus, UnifiedClusterMonitor
from app.training.elo_service import EloService
from scripts import check_production_candidates, elo_alerts, elo_dashboard, elo_leaderboard
from scripts.lib.elo_queries import get_top_models

MODELS = ["model_a:gumbel_mcts:b200", "model_b"]
NOT_RANKED = [
    ("model_a:heuristic:d2", 200), ("none:heuristic:d4", 200), ("heuristic", 200), ("random", 200),
    ("baseline_mcts", 200), ("model_without_games", 0),
]


@pytest.fixture
def ratings_db(tmp_path):
    """A ratings database, laid out by the service that keeps the ratings."""
    path = tmp_path / "elo.db"
    EloService(db_path=path, enforce_single_writer=False, use_raft=False)
    with closing(sqlite3.connect(path)) as conn:
        for rating, (participant, games) in enumerate([(name, 200) for name in MODELS] + NOT_RANKED):
            conn.execute(
                "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played)"
                " VALUES (?, 'hex8', 2, ?, ?)",
                (participant, 1900.0 - rating if participant in MODELS else 1950.0 + rating, games),
            )
        conn.commit()
    return path


def add_matches(path, *moments):
    with closing(sqlite3.connect(path)) as conn:
        conn.executemany(
            "INSERT INTO match_history (id, participant_ids, board_type, num_players, timestamp)"
            " VALUES (?, '[]', 'hex8', 2, ?)",
            [(str(moment), moment) for moment in moments],
        )
        conn.commit()


def names(rows):
    return [row["model_id"] for row in rows]


def test_leaderboard_ranks_only_models(ratings_db):
    assert names(elo_leaderboard.get_leaderboard(ratings_db)) == MODELS
    assert len(elo_leaderboard.get_leaderboard(ratings_db, include_baselines=True)) == len(MODELS + NOT_RANKED)

    summary = elo_leaderboard.get_summary(ratings_db)
    assert (summary["best_model"], summary["total_models"], summary["production_ready"]) == (MODELS[0], 2, 2)
    assert summary["total_games"] == 400
    assert summary["tier_counts"]["Beginner"] == 2


def test_leaderboard_and_status_page_name_the_same_best_model(ratings_db):
    with closing(sqlite3.connect(ratings_db)) as conn:
        conn.execute("ALTER TABLE elo_ratings ADD COLUMN archived_at REAL")
        conn.execute("UPDATE elo_ratings SET archived_at = 1.0 WHERE participant_id = ?", (MODELS[0],))
        conn.commit()
        page = EloStatus()
        UnifiedClusterMonitor()._read_best_rating(conn, page)

    assert page.best_model == MODELS[1]
    assert [model.participant_id for model in get_top_models(ratings_db)] == [MODELS[1]]


def test_alerts_are_about_models_only(ratings_db, tmp_path, monkeypatch):
    monkeypatch.setattr(elo_alerts, "STATE_FILE", tmp_path / "state.json")

    alerts, state = elo_alerts.run_checks(ratings_db)

    assert state["production_models"] == MODELS
    assert list(state["top_models"]) == MODELS
    assert len([alert for alert in alerts if "New Production Model" in alert]) == len(MODELS)


def test_production_report_is_about_models_only(ratings_db):
    assert names(check_production_candidates.check_candidates(ratings_db)) == MODELS

    with closing(sqlite3.connect(ratings_db)) as conn:
        conn.execute("UPDATE elo_ratings SET rating = rating - 350")
        conn.commit()
    assert names(check_production_candidates.get_near_candidates(ratings_db)) == MODELS


@pytest.mark.parametrize("hours, stale", [(0.5, False), (5, True)])
@pytest.mark.parametrize("form", [datetime.isoformat, datetime.timestamp], ids=["text", "number"])
def test_match_times_are_read_in_both_forms(ratings_db, tmp_path, monkeypatch, form, hours, stale):
    """EloService writes ISO text, the older EloDatabase wrote seconds."""
    monkeypatch.setattr(elo_alerts, "STATE_FILE", tmp_path / "state.json")
    now = datetime.now(timezone.utc)
    add_matches(ratings_db, form(now - timedelta(hours=hours)), form(now - timedelta(days=3)))

    alerts, _state = elo_alerts.run_checks(ratings_db)

    stale_alerts = [alert for alert in alerts if "Stale Tournaments" in alert]
    assert len(stale_alerts) == (1 if stale else 0)
    assert all("No games recorded in 5.0 hours" in alert for alert in stale_alerts)
    assert elo_dashboard.get_dashboard_data(ratings_db)["games_last_hour"] == (0 if stale else 1)
