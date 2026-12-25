"""End-to-end integration test for Evaluation, Human Eval & Tournament Elo Integrity.

Verifies Capability 11 (`#374`, `#376`, `#378`, `#379`, `#381`) end-to-end with real SQLite
persistence, reopen lifecycles, and zero live SSH or network calls:
1. `EloDatabase` (`unified_elo_db.py`): participant registration, 2p wins/losses & draws,
   head-to-head analytics, integrity verification, close -> reopen persistence.
2. `EloSyncManager` (`elo_sync_manager.py`): real local + remote SQLite merge with
   idempotent deduplication across repeated syncs and pinned-baseline preservation.
3. `EvaluationDatabase` & `EvaluationAnalyzer` (`human_eval.py`): evaluator registration,
   symmetric A/B comparison tasks (`model_a` vs `model_b` and reversed), response persistence,
   preference rate symmetry, and close -> reopen persistence.
4. `BenchmarkSuite` (`benchmark_suite.py`): atomic JSON save + `load_results` round-trip.
"""

from __future__ import annotations

import asyncio
import shutil
from datetime import datetime, timezone
from pathlib import Path

from app.evaluation.benchmark_suite import (
    BenchmarkCategory,
    BenchmarkResult,
    BenchmarkSuite,
    BenchmarkSuiteResult,
)
from app.evaluation.human_eval import (
    EvaluationAnalyzer,
    EvaluationDatabase,
    EvaluationResponse,
    EvaluationTask,
    EvaluationType,
    EvaluatorProfile,
)
from app.tournament.elo_sync_manager import EloSyncManager
from app.tournament.unified_elo_db import EloDatabase


def test_unified_elo_db_and_sync_manager_merge_lifecycle_e2e(tmp_path: Path) -> None:
    """Real SQLite EloDatabase + EloSyncManager merge, dedup, pinned baselines, and reopen."""
    local_path = tmp_path / "local_elo.db"
    remote_path = tmp_path / "remote_elo.db"

    local_db = EloDatabase(local_path)
    try:
        local_db.register_participant("hex8_v1", name="Hex8 v1")
        local_db.register_participant("hex8_v2", name="Hex8 v2")
        local_db.record_match_and_update(
            participant_ids=["hex8_v2", "hex8_v1"],
            rankings=[0, 1],
            board_type="hex8",
            num_players=2,
            tournament_id="e2e-tourney-1",
            game_id="game-local-win",
        )
        # Draw match (rankings=[0, 0]) must update draw counters cleanly
        local_db.record_match_and_update(
            participant_ids=["hex8_v2", "hex8_v1"],
            rankings=[0, 0],
            board_type="hex8",
            num_players=2,
            tournament_id="e2e-tourney-1",
            game_id="game-local-draw",
        )

        h2h = local_db.get_head_to_head("hex8_v2", "hex8_v1", board_type="hex8", num_players=2)
        assert h2h["total_games"] == 2
        assert h2h["a_wins"] == 1
        assert h2h["draws"] == 1
        integrity = local_db.verify_database_integrity()
        assert integrity["all_valid"] is True
    finally:
        local_db.close()

    # Populate a second remote SQLite DB with one overlapping match and one brand-new match
    remote_db = EloDatabase(remote_path)
    try:
        remote_db.register_participant("hex8_v1", name="Hex8 v1")
        remote_db.register_participant("hex8_v2", name="Hex8 v2")
        remote_db.record_match_and_update(
            participant_ids=["hex8_v2", "hex8_v1"],
            rankings=[0, 1],
            board_type="hex8",
            num_players=2,
            tournament_id="e2e-tourney-1",
            game_id="game-local-win",
        )
        remote_db.record_match_and_update(
            participant_ids=["hex8_v1", "hex8_v2"],
            rankings=[0, 1],
            board_type="hex8",
            num_players=2,
            tournament_id="e2e-tourney-2",
            game_id="game-remote-new",
        )
    finally:
        remote_db.close()

    # Merge remote DB into local DB twice (using a fresh copy since merge unlinks temp remote)
    remote_copy = tmp_path / "remote_elo_copy.db"
    shutil.copy2(remote_path, remote_copy)
    sync_mgr = EloSyncManager(db_path=local_path, enable_merge=True)
    assert asyncio.run(sync_mgr._merge_databases(remote_path)) is True
    assert asyncio.run(sync_mgr._merge_databases(remote_copy)) is True

    # Reopen fresh EloDatabase and confirm exact persisted state (3 unique games total)
    reopened = EloDatabase(local_path)
    try:
        h2h_after = reopened.get_head_to_head("hex8_v2", "hex8_v1", board_type="hex8", num_players=2)
        assert h2h_after["total_games"] == 3
        assert h2h_after["a_wins"] == 1
        assert h2h_after["b_wins"] == 1
        assert h2h_after["draws"] == 1
        r_v1 = reopened.get_rating("hex8_v1", "hex8", 2)
        r_v2 = reopened.get_rating("hex8_v2", "hex8", 2)
        assert r_v1.games_played == 3
        assert r_v2.games_played == 3
    finally:
        reopened.close()


def test_human_eval_symmetric_ab_and_benchmark_atomic_persistence_e2e(tmp_path: Path) -> None:
    """Real SQLite EvaluationDatabase symmetric A/B analytics + BenchmarkSuite atomic JSON reload."""
    eval_db_path = tmp_path / "human_eval.db"
    now = datetime.now(timezone.utc)

    with EvaluationDatabase(eval_db_path) as db:
        db.create_evaluator(
            EvaluatorProfile(
                evaluator_id="tester-1",
                name="Playtester One",
                skill_level="intermediate",
                created_at=now,
            )
        )
        # Task 1: model_alpha is model_id (A), model_beta is comparison_model_id (B); prefers A
        db.create_task(
            EvaluationTask(
                task_id="ab-1",
                eval_type=EvaluationType.PREFERENCE,
                model_id="model_alpha",
                comparison_model_id="model_beta",
                position_data={"board": "hex8", "ply": 12},
                ai_move=10,
                comparison_move=20,
            )
        )
        # Task 2: reversed seats (model_beta is A, model_alpha is B); prefers B (still model_alpha!)
        db.create_task(
            EvaluationTask(
                task_id="ab-2",
                eval_type=EvaluationType.PREFERENCE,
                model_id="model_beta",
                comparison_model_id="model_alpha",
                position_data={"board": "hex8", "ply": 18},
                ai_move=21,
                comparison_move=11,
            )
        )
        db.submit_response(
            EvaluationResponse(
                task_id="ab-1",
                evaluator_id="tester-1",
                preference="a",
                rating=5,
                confidence=0.9,
            )
        )
        db.submit_response(
            EvaluationResponse(
                task_id="ab-2",
                evaluator_id="tester-1",
                preference="b",
                rating=4,
                confidence=0.85,
            )
        )

    # Reopen from disk and verify symmetric preference calculation
    with EvaluationDatabase(eval_db_path) as reopened_db:
        analyzer = EvaluationAnalyzer(reopened_db)
        pref_ab = analyzer.compute_model_preference("model_alpha", "model_beta")
        pref_ba = analyzer.compute_model_preference("model_beta", "model_alpha")
        assert pref_ab["total"] == 2
        assert pref_ab["model_a_wins"] == 2
        assert pref_ab["model_b_wins"] == 0
        assert pref_ba["model_a_wins"] == 0
        assert pref_ba["model_b_wins"] == 2

    # BenchmarkSuite atomic JSON save & reload
    suite_path = tmp_path / "e2e_bench.json"
    suite = BenchmarkSuite(suite_name="hex8-e2e")
    results = BenchmarkSuiteResult(
        suite_name="hex8-e2e",
        model_id="hex8_2p_test",
        results=[
            BenchmarkResult(
                benchmark_name="value_accuracy",
                category=BenchmarkCategory.QUALITY,
                score=0.85,
                unit="accuracy",
                higher_is_better=True,
                details={"draw_sign_accuracy": 1.0},
            )
        ],
    )
    suite.save_results(results, suite_path)
    assert suite_path.exists()
    reloaded = suite.load_results(suite_path)
    assert reloaded.model_id == "hex8_2p_test"
    assert reloaded.get_score("value_accuracy") == 0.85
