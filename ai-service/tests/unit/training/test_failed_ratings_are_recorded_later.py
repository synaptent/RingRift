"""A rating result that could not be saved is kept in the queue, and counted once when it is retried."""

from __future__ import annotations

import sqlite3
from unittest.mock import patch

import pytest

import app.coordination.dead_letter_queue as dead_letter_queue
import app.training.elo_service as elo_service
from app.coordination.dead_letter_queue import DeadLetterQueue
from app.training.elo_recording import EloMatchSpec, HarnessType, safe_record_elo
from app.training.elo_service import EloService

MODEL, OTHER = "model_new", "model_old"


@pytest.fixture
def queue(tmp_path, monkeypatch):
    queue = DeadLetterQueue(tmp_path / "queue.db", base_backoff_seconds=0.0)
    monkeypatch.setattr(dead_letter_queue, "_dead_letter_queue", queue)
    return queue


@pytest.fixture
def ratings(tmp_path, monkeypatch):
    service = EloService(tmp_path / "elo.db", enforce_single_writer=False, use_raft=False)
    monkeypatch.setattr(elo_service, "_elo_service_instance", service)
    with patch("app.training.elo_recording._emit_elo_event"), patch.object(service, "_emit_elo_events"):
        yield service
    service._get_connection().close()


def match(**changes) -> EloMatchSpec:
    fields = {
        "participant_a": MODEL, "participant_b": OTHER, "winner": MODEL, "board_type": "hex8",
        "num_players": 2, "harness_type": HarnessType.GUMBEL_MCTS, "game_length": 41,
        "duration_sec": 2.5, "tournament_id": "t1", "metadata": {"source": "tournament"},
    }
    return EloMatchSpec(**{**fields, **changes})


def saved_matches(service: EloService) -> list[tuple]:
    return [tuple(row) for row in service._get_connection().execute(
        "SELECT id, winner_id, game_length, duration_sec, tournament_id, harness_type FROM match_history"
    )]


def games(service: EloService) -> int:
    return service.get_rating(MODEL, "hex8", 2).games_played


def database_is_locked(*_args, **_kwargs):
    raise sqlite3.OperationalError("database is locked")


@pytest.mark.asyncio
@pytest.mark.parametrize("winner", [MODEL, OTHER, None])
async def test_a_failed_result_is_recorded_at_the_retry(queue, ratings, winner):
    with patch.object(ratings, "record_match", database_is_locked):
        result = safe_record_elo(match(winner=winner))
        assert not result.success
        assert result.queued_to_dlq

        # Still locked: the result has to stay in the queue
        assert (await queue.retry_failed_events())["failed"] == 1
    assert saved_matches(ratings) == []
    [event] = queue.get_pending_events()

    assert (await queue.retry_failed_events())["recovered"] == 1
    assert saved_matches(ratings) == [(event.payload["match_id"], winner, 41, 2.5, "t1", "gumbel_mcts")]
    assert games(ratings) == 1
    assert queue.get_pending_events() == []


@pytest.mark.asyncio
async def test_a_result_that_was_saved_before_the_failure_counts_once(queue, ratings):
    with patch.object(ratings, "_record_elo_snapshot", database_is_locked):
        assert safe_record_elo(match()).queued_to_dlq
    rating = ratings.get_rating(MODEL, "hex8", 2).rating

    assert (await queue.retry_failed_events())["recovered"] == 1
    assert len(saved_matches(ratings)) == games(ratings) == 1
    assert ratings.get_rating(MODEL, "hex8", 2).rating == rating


@pytest.mark.asyncio
async def test_metadata_that_json_cannot_hold_does_not_lose_the_result(queue, ratings, tmp_path):
    result = safe_record_elo(match(metadata={"model_file": tmp_path}))
    assert not result.success

    assert (await queue.retry_failed_events())["recovered"] == 1
    assert games(ratings) == 1


def test_a_missing_rating_service_also_queues_the_result(queue):
    with patch("app.training.elo_recording._emit_elo_event"), patch.object(
        elo_service, "get_elo_service", side_effect=ImportError("no module")
    ):
        assert safe_record_elo(match()).queued_to_dlq
    assert len(queue.get_pending_events()) == 1


def test_a_result_that_cannot_be_queued_is_an_error_in_the_log(queue, ratings, caplog):
    with patch.object(ratings, "record_match", database_is_locked), patch.object(
        queue, "capture", database_is_locked
    ):
        assert not safe_record_elo(match()).queued_to_dlq
    assert any("is lost" in record.message and record.levelname == "ERROR" for record in caplog.records)


def test_the_same_match_cannot_be_saved_twice(ratings):
    ratings.record_match(MODEL, OTHER, MODEL, "hex8", 2, match_id="m1")
    rating = ratings.get_rating(MODEL, "hex8", 2).rating
    assert ratings.has_match("m1")
    assert not ratings.has_match("m2")

    with pytest.raises(sqlite3.IntegrityError):
        ratings.record_match(MODEL, OTHER, MODEL, "hex8", 2, match_id="m1")
    assert ratings.get_rating(MODEL, "hex8", 2).rating == rating
