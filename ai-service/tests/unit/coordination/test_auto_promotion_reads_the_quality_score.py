"""The auto-promotion daemon looks at the quality of the training games before it promotes."""

from __future__ import annotations

import sqlite3

import pytest

from app.coordination.auto_promotion_daemon import AutoPromotionConfig, AutoPromotionDaemon
from app.db.game_replay import GameReplayDB
from app.training.data_quality import DatabaseQualityChecker


@pytest.fixture
def check(tmp_path, monkeypatch):
    """Run the daemon's check on made-up games, or on games that lost their moves and winners."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        DatabaseQualityChecker, "_emit_quality_events", lambda *_: pytest.fail("other programs were told")
    )
    path = tmp_path / "data" / "games" / "canonical_hex8_2p.db"
    path.parent.mkdir(parents=True)
    GameReplayDB(str(path))

    async def run(*, spoiled: bool = False) -> tuple[bool, str]:
        games = [(f"g{i}", 1 + i % 2) for i in range(20)]
        with sqlite3.connect(path) as db:
            db.executemany(
                "INSERT INTO game_moves (game_id, move_number, turn_number, player, phase, move_type, move_json)"
                " VALUES (?, ?, 0, 1, 'movement', 'move_stack', '{}')",
                [(game, move) for game, _ in games for move in range(6)],
            )
            db.executemany(
                "INSERT INTO games (game_id, board_type, num_players, created_at, game_status, winner,"
                " total_moves, total_turns, schema_version)"
                " VALUES (?, 'hex8', 2, '2026-01-01', 'completed', ?, 6, 6, 1)",
                games,
            )
            if spoiled:
                db.execute("DELETE FROM game_moves")
                db.execute("UPDATE games SET winner = NULL")
        daemon = AutoPromotionDaemon(config=AutoPromotionConfig(min_training_games=10))
        return await daemon._check_data_quality("hex8", 2)

    return run


@pytest.mark.asyncio
async def test_good_games_pass(check):
    assert await check() == (True, "quality_ok: 20 games")


@pytest.mark.asyncio
async def test_spoiled_games_do_not_pass(check):
    passed, reason = await check(spoiled=True)

    assert not passed
    assert reason.startswith("low_quality_score")


@pytest.mark.asyncio
async def test_a_score_that_cannot_be_read_does_not_pass(check, monkeypatch):
    monkeypatch.setattr(DatabaseQualityChecker, "get_quality_score", lambda *_, **__: 1 / 0)

    passed, reason = await check()

    assert not passed
    assert reason.startswith("quality_check_error")
