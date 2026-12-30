"""Batch and single registrations describe the same evaluation records."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from app.training.evaluation_status import EvaluationStatus, EvaluationStatusTracker, ModelSource


@pytest.fixture
def tracker(tmp_path):
    with closing(EvaluationStatusTracker(tmp_path / "experimental_registration.db")) as instance:
        yield instance


def _model(key="model", **changes):
    return {
        "model_sha256": key,
        "model_path": f"/owc/{key}.pth",
        "board_type": "hex8",
        "num_players": 2,
        "source": "owc",
        **changes,
    }


def test_batch_prefers_local_copy_without_erasing_scores_or_counting_duplicates(tracker):
    original = _model()
    original_id = tracker.register_model(**original)
    assert tracker.record_evaluation_result("model", "hex8", 2, "default", 1432, 16)
    local = _model(source="local", model_path="/local/canonical_hex8_2p.pth")
    assert tracker.register_models_batch([local, original, local]) == 0
    saved = tracker.get_model_status("model", "hex8", 2)
    assert saved.source == ModelSource.LOCAL
    assert saved.model_path == local["model_path"]
    assert saved.id == original_id
    assert saved.status == EvaluationStatus.EVALUATED
    assert (saved.elo_rating, saved.games_evaluated) == (1432, 16)
    assert tracker.register_model(**local) is None
    assert tracker.get_model_status("model", "hex8", 2) == saved


def test_batch_preserves_separate_configurations_and_the_best_priority(tracker):
    original = _model()
    variants = [
        _model(harness_type="other"),
        _model(num_players=3),
        _model(board_type="square8"),
    ]
    assert tracker.register_models_batch([original, *variants, original]) == 4

    def variants_by_status():
        return [
            tracker.get_model_status(
                "model", entry["board_type"], entry["num_players"], entry.get("harness_type", "default")
            )
            for entry in variants
        ]

    other_records = variants_by_status()
    before = tracker.get_model_status("model", "hex8", 2)
    assert tracker.register_models_batch([_model(model_path="/owc/canonical_hex8_2p.pth")]) == 0
    after = tracker.get_model_status("model", "hex8", 2)
    assert after.priority < before.priority
    assert after.first_seen_at == before.first_seen_at
    assert after.model_path == before.model_path
    assert variants_by_status() == other_records


@pytest.mark.parametrize(
    "invalid", [{"board_type": " "}, {"model_path": ""}, {"num_players": True}, {"num_players": 1}]
)
def test_bad_batch_entry_rolls_back_inserts_and_upgrades(tracker, invalid):
    assert tracker.register_model(**_model()) is not None
    original = tracker.get_model_status("model", "hex8", 2)
    with pytest.raises(ValueError):
        tracker.register_models_batch([_model(source="local"), _model("valid"), _model("invalid", **invalid)])
    assert tracker.get_model_status("model", "hex8", 2) == original
    assert tracker.get_coverage_summary().total_models == 1
    assert tracker.register_models_batch([_model("valid")]) == 1


def test_failed_single_insert_does_not_break_the_next_batch(tracker):
    conn = tracker._get_connection()
    conn.execute(
        """CREATE TRIGGER fail_one BEFORE INSERT ON model_evaluation_status
           WHEN NEW.model_sha256 = 'rejected'
           BEGIN SELECT RAISE(ABORT, 'test failed insert'); END"""
    )
    assert tracker.register_model(**_model("rejected")) is None
    assert tracker.register_models_batch([_model("next")]) == 1
    assert tracker.get_model_status("rejected", "hex8", 2) is None


def test_only_the_inserting_connection_gets_a_new_id(tracker):
    # Finish another registration just before the first connection's INSERT.
    conn = tracker._get_connection()
    inserted = []
    with closing(EvaluationStatusTracker(tracker.db_path)) as other:

        def register_elsewhere(sql):
            if "INSERT INTO model_evaluation_status" in sql:
                inserted.append(other.register_model(**_model()))

        conn.set_trace_callback(register_elsewhere)
        try:
            duplicate = tracker.register_model(**_model(source="local"))
        finally:
            conn.set_trace_callback(None)
    saved = tracker.get_model_status("model", "hex8", 2)
    assert inserted == [saved.id]
    assert duplicate is None
    assert saved.source == ModelSource.LOCAL


def test_backfill_round_trips_real_elo_writer_harness_keys(tracker):
    from app.training.elo_service import EloService

    service = EloService(db_path=tracker.db_path, enforce_single_writer=False, use_raft=False)
    results = {
        "minimax": {"elo": 1430, "games_played": 6},
        "gumbel_mcts": {"elo": 1680, "games_played": 9},
    }
    with closing(service._get_connection()):
        ids = service.record_multi_harness_evaluation("models/synthetic.pth", "hex8", 2, results)
    assert ids.keys() == results.keys()
    assert tracker.backfill_from_elo_ratings() == 2
    for harness, participant in ids.items():
        saved = tracker.get_model_status(participant, "hex8", 2, harness)
        assert saved is not None
        assert saved.model_path == "models/synthetic.pth"
        assert saved.status == EvaluationStatus.EVALUATED
        assert saved.elo_rating == results[harness]["elo"]
        assert saved.games_evaluated == results[harness]["games_played"]
        assert tracker.get_model_status(participant, "hex8", 2) is None
    assert tracker.backfill_from_elo_ratings() == 0


@pytest.mark.parametrize("participants", ["absent", "id_only", "with_path"])
@pytest.mark.parametrize("harness", ["minimax", "legacy", None, ""])
def test_backfill_adds_only_the_missing_harness_and_preserves_existing_results(tracker, participants, harness):
    conn = tracker._get_connection()
    if participants == "with_path":
        conn.execute("CREATE TABLE participants (participant_id TEXT PRIMARY KEY, model_path TEXT)")
        conn.execute("INSERT INTO participants VALUES ('model', 'selected.pth')")
    elif participants == "id_only":
        conn.execute("CREATE TABLE participants (participant_id TEXT PRIMARY KEY)")
    conn.execute(
        """CREATE TABLE elo_ratings (
            participant_id TEXT, board_type TEXT, num_players INTEGER,
            rating REAL, games_played INTEGER, last_update REAL
        )"""
    )
    conn.execute("INSERT INTO elo_ratings VALUES ('model', 'hex8', 2, 1530, 7, 1700000000)")
    conn.execute("INSERT INTO elo_ratings VALUES ('unplayed', 'hex8', 2, 1500, 0, NULL)")
    if harness != "legacy":
        conn.execute("ALTER TABLE elo_ratings ADD COLUMN harness_type TEXT")
        conn.execute("UPDATE elo_ratings SET harness_type = ?", (harness,))
    conn.commit()

    expected = "minimax" if harness == "minimax" else "default"
    other = "default" if expected == "minimax" else "minimax"
    tracker.register_model(**_model(harness_type=other))
    assert tracker.record_evaluation_result("model", "hex8", 2, other, 1740, 11)
    original = tracker.get_model_status("model", "hex8", 2, other)
    assert tracker.backfill_from_elo_ratings() == 1
    restored = tracker.get_model_status("model", "hex8", 2, expected)
    assert restored.elo_rating == 1530
    assert restored.games_evaluated == 7
    assert restored.last_evaluated_at == 1700000000
    assert restored.model_path == ("selected.pth" if participants == "with_path" else "model")
    conn.execute("UPDATE elo_ratings SET rating = 1111, games_played = 12 WHERE participant_id = 'model'")
    conn.commit()
    assert tracker.backfill_from_elo_ratings() == 0
    assert tracker.get_model_status("model", "hex8", 2, expected) == restored
    assert tracker.get_model_status("model", "hex8", 2, other) == original
    assert tracker.get_coverage_summary().total_models == 2


@pytest.mark.parametrize(
    ("path", "source", "priority"),
    [("canonical_hex8.pth", "local", 40), ("best_hex8.pth", "owc", 70), ("model.pth", "s3", 100)],
)
def test_registration_keeps_filename_and_source_priority(tracker, path, source, priority):
    tracker.register_model(**_model(model_path=path, source=source))
    assert tracker.get_model_status("model", "hex8", 2).priority == priority


def test_failed_backfill_releases_the_writer_and_can_retry(tracker):
    assert tracker.backfill_from_elo_ratings() == 0
    conn = tracker._get_connection()
    conn.executescript(
        """
        CREATE TABLE elo_ratings AS SELECT 'new' AS participant_id, 'square8' AS board_type,
            3 AS num_players, 1490.0 AS rating, 3 AS games_played, NULL AS last_update;
        CREATE TRIGGER reject_import AFTER INSERT ON model_evaluation_status
        BEGIN SELECT RAISE(FAIL, 'interrupted import'); END;
        """
    )
    with pytest.raises(sqlite3.IntegrityError, match="interrupted import"):
        tracker.backfill_from_elo_ratings()
    assert not conn.in_transaction
    assert tracker.get_model_status("new", "square8", 3) is None
    with closing(sqlite3.connect(tracker.db_path, timeout=0)) as writer:
        writer.execute("DROP TRIGGER reject_import")
    assert tracker.backfill_from_elo_ratings() == 1
    saved = tracker.get_model_status("new", "square8", 3)
    assert saved.model_path == "new"
    assert saved.last_evaluated_at == saved.first_seen_at > 0
