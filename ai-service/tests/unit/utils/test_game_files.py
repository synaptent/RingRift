"""Tests for app.utils.game_files.may_hold_games."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.utils.game_files import may_hold_games
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "rel_path",
    [
        "gauntlet_x.2026-03-06.bak",
        "gauntlet_x.2026-03-06.bak-wal",
        "gauntlet_x.2026-03-06.bak-shm",
        "GAUNTLET_X.2026-03-06.BAK",
        "GAUNTLET_X.2026-03-06.BAK-WAL",
        "games.db",
        "games.db-wal",
        "games.db.tmp",
        "selfplay.jsonl",
        "selfplay.jsonl.gz",
        "replay.sqlite",
        "quarantine/anything.tmp",
    ],
)
def test_may_hold_games_recognizes_game_files_and_rotated_backups(
    tmp_path: Path,
    rel_path: str,
) -> None:
    assert may_hold_games(tmp_path / rel_path) is True


@pytest.mark.parametrize(
    "rel_path",
    [
        "worker.log",
        "scratch.tmp",
        "model_epoch_10.pth",
        "dataset.npz",
    ],
)
def test_may_hold_games_allows_non_game_files(
    tmp_path: Path,
    rel_path: str,
) -> None:
    assert may_hold_games(tmp_path / rel_path) is False
