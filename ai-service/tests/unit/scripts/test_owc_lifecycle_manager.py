"""owc_lifecycle_manager only reports, and a full disk no longer starts it."""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import owc_lifecycle_manager
from scripts.p2p.loops.queue_populator_loop import QueuePopulatorLoop
from tests.fixtures.only_inside import only_inside

FILES = {
    "canonical_models/canonical_sq8_2p_20260301_120000.pth": "Old model snapshots",
    "selfplay_repository/lambda-gh200-1/selfplay.db": "Data of nodes that are not active",
    "selfplay_repository/lambda-gh200-1/selfplay.db-wal": "Data of nodes that are not active",
    "games/canonical_sq8_2p.db.bak": "Backup files (.bak)",
    "ai-service-live/data/games/live.db-wal": "Database journals",
    "selfplay_local/cut.partial": "Partial copies older than 30 days",
    "selfplay_local/batch.jsonl": "Self-play files older than 30 days",
}
NOT_REPORTED = [
    "canonical_models/canonical_sq8_2p.pth",
    "selfplay_repository/mac-studio/selfplay.db",
    "games/canonical_sq8_2p.db",
]


@pytest.fixture(autouse=True)
def drive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    only_inside(tmp_path, monkeypatch)
    drive = tmp_path / "drive"
    monkeypatch.setattr(owc_lifecycle_manager, "OWC_BASE", drive)
    month_and_a_half_ago = time.time() - 45 * 86400
    for name in (*FILES, *NOT_REPORTED):
        path = drive / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
        os.utime(path, (month_and_a_half_ago, month_and_a_half_ago))
    return drive


def set_free_space(monkeypatch: pytest.MonkeyPatch, free_gb: int) -> None:
    usage = SimpleNamespace(free=free_gb * 1024**3, total=1000 * 1024**3)
    monkeypatch.setattr(owc_lifecycle_manager.shutil, "disk_usage", lambda path: usage)


def test_each_file_is_reported_once_under_its_kind(drive: Path) -> None:
    reported = owc_lifecycle_manager.find_reported()

    expected: dict[str, set[Path]] = {}
    for name, kind in FILES.items():
        path = drive / name
        expected.setdefault(kind, set()).add(path.parent if "not active" in kind else path)
    assert {kind: {path for _, path in entries} for kind, entries in reported.items()} == expected
    node = drive / "selfplay_repository" / "lambda-gh200-1"
    assert reported["Data of nodes that are not active"] == [(sum(f.stat().st_size for f in node.iterdir()), node)]


@pytest.mark.parametrize(
    ("args", "free_gb", "has_report"),
    [
        (["--target-free-gb", "500"], 10, True),
        (["--target-free-gb", "500"], 600, False),
        (["--status"], 600, True),
    ],
)
def test_the_report_keeps_every_file(
    drive: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    free_gb: int,
    has_report: bool,
) -> None:
    set_free_space(monkeypatch, free_gb)
    monkeypatch.setattr("sys.argv", ["owc_lifecycle_manager.py", *args])

    owc_lifecycle_manager.main()

    out = capsys.readouterr().out
    assert f"{free_gb}.0 GB of 1000.0 GB free" in out
    assert (str(drive / "games" / "canonical_sq8_2p.db.bak") in out) is has_report
    for name in (*FILES, *NOT_REPORTED):
        assert (drive / name).read_text() == name


@pytest.mark.asyncio
async def test_a_full_disk_is_logged_once_per_outage_and_starts_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """only_inside() refuses every other program, so a start would fail this test."""
    loop = QueuePopulatorLoop(get_role=lambda: None, get_selfplay_scheduler=lambda: None)
    full = sqlite3.OperationalError("database or disk is full")
    other = ValueError("something else")

    async def outage(*errors: Exception) -> int:
        caplog.clear()
        for number, error in enumerate(errors, start=1):
            loop._stats.consecutive_errors = number
            await loop._on_error(error)
        return caplog.text.count("owc_lifecycle_manager.py --status")

    with caplog.at_level(logging.ERROR):
        assert await outage(full, full) == 0
        assert await outage(full, full, other, full, other, full) == 1
        assert await outage(other, other, other) == 0
        assert await outage(OSError("No space left on device"), full, full, full) == 1
