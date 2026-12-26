"""The exporter publishes real figures: ratings, their change in 24 hours, and the load of the computer."""

import sqlite3
import time

import pytest

pytest.importorskip("prometheus_client")

from app.utils import resource_guard
from scripts import elo_metrics_exporter

MODEL = "ringrift_v9_made_up"


@pytest.fixture
def ratings(monkeypatch, tmp_path):
    """A made-up rating database without a tournament and without dates so far."""
    path = tmp_path / "ratings.db"
    monkeypatch.setattr(elo_metrics_exporter, "ELO_DB_PATH", path)
    monkeypatch.setattr(elo_metrics_exporter, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(resource_guard, "get_disk_usage", lambda path=None: (97.0, 30.0, 1000.0))
    monkeypatch.setattr(resource_guard, "get_memory_usage", lambda: (93.0, 4.0, 64.0))
    monkeypatch.setattr(resource_guard, "get_cpu_usage", lambda: (41.0, 0.5, 8))
    monkeypatch.setattr(resource_guard, "get_gpu_memory_usage", lambda: (0.0, 0.0, 0.0))

    db = sqlite3.connect(path)
    db.execute("CREATE TABLE participants (participant_id, participant_type, model_version)")
    db.execute(
        "CREATE TABLE elo_ratings (participant_id, board_type, num_players, rating, games_played,"
        " wins, losses, draws, last_update)"
    )
    db.execute("INSERT INTO elo_ratings VALUES (?, 'hex8', 2, 1620.0, 50, 30, 20, 0, NULL)", (MODEL,))
    db.commit()
    yield db
    db.close()


def _figures() -> dict[str, float]:
    lines = elo_metrics_exporter.generate_latest().decode().splitlines()
    return {name: float(value) for name, value in (line.rsplit(" ", 1) for line in lines if not line.startswith("#"))}


def test_the_load_is_reported(ratings):
    elo_metrics_exporter.update_metrics()

    figures = _figures()
    assert figures["ringrift_resource_disk_percent"] == 97.0
    assert figures["ringrift_resource_memory_percent"] == 93.0
    assert figures["ringrift_resource_cpu_percent"] == 41.0
    assert figures['ringrift_resource_available{resource_type="disk"}'] == 0.0
    assert figures['ringrift_resource_available{resource_type="cpu"}'] == 1.0


def test_ratings_are_reported_before_the_first_tournament(ratings):
    elo_metrics_exporter.update_metrics()

    figures = _figures()
    assert figures['ringrift_model_elo_best{config="hex8_2p"}'] == 1620.0
    # The list of the leading models has every board, hex8 too
    leaders = {name: value for name, value in figures.items() if name.startswith("ringrift_model_elo_leader{")}
    assert [value for name, value in leaders.items() if 'config="hex8_2p"' in name] == [1620.0]


def test_the_history_of_24_hours_leaves_out_older_ratings(ratings):
    ratings.execute(
        "CREATE TABLE rating_history (participant_id, board_type, num_players, rating, games_played, timestamp)"
    )
    now = time.time()
    for hours_ago, rating in ((200, 1200.0), (5, 1600.0), (1, 1620.0)):
        ratings.execute(
            "INSERT INTO rating_history VALUES (?, 'hex8', 2, ?, 50, ?)", (MODEL, rating, now - hours_ago * 3600)
        )
    ratings.commit()

    history = elo_metrics_exporter.get_elo_history(hours=24)

    assert [row[3] for row in history["hex8_2p"]] == [1600.0, 1620.0]
