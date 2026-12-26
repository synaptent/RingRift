"""The tool for failed events purges, retries and shows real numbers. It uses a temporary database."""

import sqlite3
import sys

import pytest

from app.coordination.dead_letter_queue import DeadLetterQueue
from scripts import dlq_dashboard


@pytest.fixture
def queue(tmp_path):
    queue = DeadLetterQueue(db_path=tmp_path / "dlq.db")
    for number in range(3):
        queue.capture("MADE_UP_EVENT", {"number": number}, "made_up_handler", "made-up error")
    with sqlite3.connect(queue.db_path) as db:
        first, second = (row[0] for row in db.execute("SELECT event_id FROM dead_letter LIMIT 2"))
        old = "2020-01-01T00:00:00"
        db.execute("UPDATE dead_letter SET created_at = ?, status = 'recovered' WHERE event_id = ?", (old, first))
        db.execute("UPDATE dead_letter SET created_at = ? WHERE event_id = ?", (old, second))
    return queue


def run(monkeypatch, queue, *options: str) -> None:
    monkeypatch.setattr(sys, "argv", ["dlq_dashboard.py", "--db-path", str(queue.db_path), *options])
    dlq_dashboard.main()


def test_purge_removes_old_events_that_are_done_and_keeps_pending_ones(monkeypatch, capsys, queue):
    run(monkeypatch, queue, "--purge", "--older-than-days", "7")

    assert "Purged 1 old events" in capsys.readouterr().out
    assert queue.get_stats()["total"] == 2
    assert queue.get_stats()["pending"] == 2


def test_retry_shows_how_many_events_were_recovered(monkeypatch, capsys, queue):
    async def works(self, event_id):
        return True

    monkeypatch.setattr(DeadLetterQueue, "retry_event", works)
    run(monkeypatch, queue, "--retry")

    assert "Recovered:  2" in capsys.readouterr().out


def test_overview_shows_the_pending_events(monkeypatch, capsys, queue):
    run(monkeypatch, queue, "--pending", "--health")

    shown = capsys.readouterr().out
    assert "Pending Events (2 events)" in shown
    assert "made_up_handler" in shown
