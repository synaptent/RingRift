"""Batch and single registrations describe the same evaluation records."""

from __future__ import annotations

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
