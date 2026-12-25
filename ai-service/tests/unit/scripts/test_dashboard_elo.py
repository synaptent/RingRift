"""The Elo list of scripts/dashboard.py on a made-up rating database."""

from __future__ import annotations

import argparse
import json
import sqlite3

import pytest

from app.training.elo_service import EloService
from scripts import dashboard


def test_elo_list_shows_the_ratings(tmp_path, monkeypatch, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "data" / "unified_elo.db"
    db_path.parent.mkdir()
    EloService(db_path)
    conn = sqlite3.connect(db_path)
    conn.executemany("INSERT INTO participants (participant_id) VALUES (?)", [("alpha",), ("beta",)])
    conn.executemany(
        "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played, "
        "wins, losses, draws, last_update) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("alpha", "square8", 2, 1510.0, 9, 5, 4, 0, 100.0),
            ("alpha", "hex8", 3, 1620.5, 8, 6, 1, 1, 200.0),
            ("beta", "square8", 2, 1580.0, 7, 4, 3, 0, 300.0),
        ],
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(dashboard, "AI_SERVICE_ROOT", tmp_path)

    dashboard.render_elo(argparse.Namespace(json=True))
    models = json.loads(capsys.readouterr().out)["top_models"]
    assert [(m["id"], m["config"], m["elo"]) for m in models] == [
        ("alpha", "hex8_3p", 1620.5),
        ("beta", "square8_2p", 1580.0),
        ("alpha", "square8_2p", 1510.0),
    ]
    assert models[0] == {
        "id": "alpha", "config": "hex8_3p", "elo": 1620.5, "games": 8,
        "wins": 6, "losses": 1, "draws": 1, "last_played": 200.0,
    }

    dashboard.render_elo(argparse.Namespace(json=False))
    first = next(line for line in capsys.readouterr().out.splitlines() if "alpha" in line)
    assert first.split() == ["1", "alpha", "hex8_3p", "1620.5", "6", "1", "1", "8"]
