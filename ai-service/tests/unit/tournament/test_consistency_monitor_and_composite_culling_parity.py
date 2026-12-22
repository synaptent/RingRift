"""Regression tests for app.tournament.consistency_monitor and app.tournament.composite_culling.

Covers:
- CullingConfig and HierarchicalCullingController bounds validation
- Accurate total_culled participant count when Level 1 culls multi-variant NNs
- Level-2/Level-3 participant culling NOT archiving/deleting surviving NN .pth files
- Path-traversal protection when archiving Level-1 culled NN checkpoints
- Level-1 honoring config.nn_cull_threshold instead of hardcoded median
- Level-1 and Level-2 respecting config.min_participants_keep floor
- NaN/None rating handling in _identify_protected and all culling levels
- ConsistencyMonitor input validation
- NaN/Inf detection in check_rating_distribution, check_nn_ranking_consistency,
  check_elo_transitivity, and check_baseline_anchoring
- Case-insensitive algorithm name matching in check_algorithm_ranking_stability
- None coercion and negative games_played detection in check_games_played_distribution
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.tournament.composite_culling import (
    CullingConfig,
    HierarchicalCullingController,
)
from app.tournament.consistency_monitor import ConsistencyMonitor


def _make_participant(
    pid: str,
    nn_id: str | None,
    algo: str,
    rating: float | None,
    games_played: int | None = 50,
) -> dict[str, object]:
    return {
        "participant_id": pid,
        "nn_model_id": nn_id,
        "ai_algorithm": algo,
        "rating": rating,
        "games_played": games_played,
    }


def _make_mock_elo_service(db_path: Path, participants: list[dict[str, object]]) -> MagicMock:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE elo_ratings (
            participant_id TEXT,
            board_type TEXT,
            num_players INTEGER,
            rating REAL,
            games_played INTEGER,
            archived_at REAL,
            archive_reason TEXT
        )
        """
    )
    for p in participants:
        conn.execute(
            """
            INSERT INTO elo_ratings
            (participant_id, board_type, num_players, rating, games_played, archived_at, archive_reason)
            VALUES (?, 'square8', 2, ?, ?, NULL, NULL)
            """,
            (p["participant_id"], p["rating"], p["games_played"]),
        )
    conn.commit()

    svc = MagicMock()
    svc.get_composite_leaderboard.return_value = participants
    svc._get_connection.return_value = conn
    svc.get_rating.return_value = SimpleNamespace(rating=1400.0, games_played=50)
    return svc


# =============================================================================
# app.tournament.composite_culling Regression Tests
# =============================================================================


class TestCompositeCullingParity:
    """Parity and correctness regressions for app.tournament.composite_culling."""

    def test_culling_config_and_controller_validate_bounds(self) -> None:
        """CullingConfig and HierarchicalCullingController must reject invalid parameters."""
        with pytest.raises(ValueError, match="min_games_for_cull"):
            CullingConfig(min_games_for_cull=-1)
        with pytest.raises(ValueError, match="min_participants_keep"):
            CullingConfig(min_participants_keep=-1)
        with pytest.raises(ValueError, match="nn_cull_threshold"):
            CullingConfig(nn_cull_threshold=float("nan"))
        with pytest.raises(ValueError, match="nn_cull_threshold"):
            CullingConfig(nn_cull_threshold=1.5)
        with pytest.raises(ValueError, match="algo_keep_per_nn"):
            CullingConfig(algo_keep_per_nn=0)
        with pytest.raises(ValueError, match="standard_keep_fraction"):
            CullingConfig(standard_keep_fraction=0.0)

        with patch("app.tournament.composite_culling.get_elo_service"):
            with pytest.raises(ValueError, match="board_type"):
                HierarchicalCullingController(board_type="", num_players=2)
            with pytest.raises(ValueError, match="num_players"):
                HierarchicalCullingController(board_type="square8", num_players=1)

    def test_run_culling_total_culled_matches_removed_participants_and_uses_nn_model_id(
        self, tmp_path: Path
    ) -> None:
        """total_culled must count all Level-1 removed participants and archive by nn_model_id."""
        participants = [
            _make_participant("strong_a:gumbel_mcts:c1", "strong_a", "gumbel_mcts", 1900.0, 50),
            _make_participant("strong_b:gumbel_mcts:c1", "strong_b", "gumbel_mcts", 1850.0, 50),
            _make_participant("strong_c:mcts:c1", "strong_c", "mcts", 1800.0, 50),
            _make_participant("strong_d:descent:c1", "strong_d", "descent", 1750.0, 50),
            # Weak NN with 3 variants (including one whose participant_id doesn't encode nn_id)
            _make_participant("weak_nn:gumbel_mcts:c1", "weak_nn", "gumbel_mcts", 1100.0, 50),
            _make_participant("weak_nn:mcts:c1", "weak_nn", "mcts", 1050.0, 50),
            _make_participant("legacy_weak_alias", "weak_nn", "descent", 1000.0, 50),
        ]
        svc = _make_mock_elo_service(tmp_path / "elo.db", participants)
        cfg = CullingConfig(
            min_games_for_cull=10,
            min_participants_keep=3,
            protect_baselines=False,
            protect_best_per_algo=True,
            diversity_min_algos=1,
            nn_cull_threshold=0.5,
            algo_keep_per_nn=5,
            standard_keep_fraction=1.0,
        )
        with patch("app.tournament.composite_culling.get_elo_service", return_value=svc):
            controller = HierarchicalCullingController(
                board_type="square8", num_players=2, config=cfg, model_dir=tmp_path / "models"
            )
            report = controller.run_culling(dry_run=True)

        assert report.level1_nns_culled == 1
        assert report.level1_culled_nn_ids == ["weak_nn"]
        assert report.total_participants_before == 7
        assert report.total_participants_after == 4
        assert report.total_culled == 3

    def test_execute_culling_only_archives_pth_for_level1_culled_nns_not_level2_survivors(
        self, tmp_path: Path
    ) -> None:
        """Level-2 culling of one algorithm variant must NOT archive the surviving NN's .pth file."""
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        champ_pth = model_dir / "champ_nn.pth"
        champ_pth.write_bytes(b"CHAMPION_WEIGHTS")

        participants = [
            _make_participant("champ_nn:gumbel_mcts:c1", "champ_nn", "gumbel_mcts", 2100.0, 50),
            _make_participant("champ_nn:mcts:c1", "champ_nn", "mcts", 1950.0, 50),
            _make_participant("champ_nn:policy_only:c1", "champ_nn", "policy_only", 1400.0, 50),
            _make_participant("other_nn:policy_only:c1", "other_nn", "policy_only", 1600.0, 50),
        ]
        svc = _make_mock_elo_service(tmp_path / "elo.db", participants)
        cfg = CullingConfig(
            min_games_for_cull=10,
            min_participants_keep=2,
            protect_baselines=False,
            protect_best_per_algo=False,
            diversity_min_algos=1,
            nn_cull_threshold=0.25,
            algo_keep_per_nn=2,
            standard_keep_fraction=1.0,
        )
        with (
            patch("app.tournament.composite_culling.get_elo_service", return_value=svc),
            patch("app.tournament.composite_culling.HAS_EVENTS", False),
        ):
            controller = HierarchicalCullingController(
                board_type="square8", num_players=2, config=cfg, model_dir=model_dir
            )
            report = controller.run_culling(dry_run=False)

        assert report.level1_nns_culled == 0
        assert "champ_nn:policy_only:c1" in report.level2_culled_participant_ids
        # champ_nn still has 2 surviving variants -> its .pth file MUST remain untouched!
        assert champ_pth.exists()
        assert champ_pth.read_bytes() == b"CHAMPION_WEIGHTS"

    def test_execute_culling_blocks_path_traversal_on_nn_id(self, tmp_path: Path) -> None:
        """Level-1 archival must never move checkpoint files outside model_dir."""
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        outside_pth = tmp_path / "outside.pth"
        outside_pth.write_bytes(b"SECRET")

        participants = [
            _make_participant("good_1:gumbel_mcts:c1", "good_1", "gumbel_mcts", 1900.0, 50),
            _make_participant("good_2:gumbel_mcts:c1", "good_2", "gumbel_mcts", 1800.0, 50),
            _make_participant("../outside:gumbel_mcts:c1", "../outside", "gumbel_mcts", 1000.0, 50),
        ]
        svc = _make_mock_elo_service(tmp_path / "elo.db", participants)
        cfg = CullingConfig(
            min_games_for_cull=10,
            min_participants_keep=2,
            protect_baselines=False,
            protect_best_per_algo=True,
            diversity_min_algos=1,
            nn_cull_threshold=0.5,
            algo_keep_per_nn=2,
            standard_keep_fraction=1.0,
        )
        with (
            patch("app.tournament.composite_culling.get_elo_service", return_value=svc),
            patch("app.tournament.composite_culling.HAS_EVENTS", False),
        ):
            controller = HierarchicalCullingController(
                board_type="square8", num_players=2, config=cfg, model_dir=model_dir
            )
            controller.run_culling(dry_run=False)

        assert outside_pth.exists()
        assert outside_pth.read_bytes() == b"SECRET"

    def test_level1_honors_custom_nn_cull_threshold(self) -> None:
        """Level 1 must compute its cutoff from config.nn_cull_threshold rather than hardcoded 50%."""
        participants = [
            _make_participant(f"nn_{i}:gumbel_mcts:c1", f"nn_{i}", "gumbel_mcts", 1100.0 + i * 100.0, 50)
            for i in range(8)
        ]
        # Ratings: 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800
        # At threshold 0.25 -> cutoff rating 1300 (bottom 2 NNs: 1100, 1200 culled)
        cfg = CullingConfig(
            min_games_for_cull=10,
            min_participants_keep=2,
            protect_baselines=False,
            protect_best_per_algo=False,
            nn_cull_threshold=0.25,
        )
        with patch("app.tournament.composite_culling.get_elo_service"):
            controller = HierarchicalCullingController(config=cfg)
            _, culled = controller._level1_nn_culling(participants, set())

        assert set(culled) == {"nn_0", "nn_1"}

    def test_level1_and_level2_respect_min_participants_keep_floor(self) -> None:
        """Neither Level 1 nor Level 2 may reduce surviving participants below min_participants_keep."""
        # Level 1 floor check: 8 participants, min_participants_keep=6, 4 weak NNs below median
        l1_participants = [
            _make_participant(f"nn_{i}:gumbel_mcts:c1", f"nn_{i}", "gumbel_mcts", 1000.0 + i * 100.0, 50)
            for i in range(8)
        ]
        cfg1 = CullingConfig(
            min_games_for_cull=10,
            min_participants_keep=6,
            protect_baselines=False,
            protect_best_per_algo=False,
            nn_cull_threshold=0.5,
        )
        with patch("app.tournament.composite_culling.get_elo_service"):
            ctrl1 = HierarchicalCullingController(config=cfg1)
            surviving_l1, culled_l1 = ctrl1._level1_nn_culling(l1_participants, set())

        assert len(surviving_l1) >= 6
        assert len(culled_l1) == 2

        # Level 2 floor check: 5 variants of one NN, algo_keep_per_nn=1, min_participants_keep=4
        l2_participants = [
            _make_participant(f"nn_a:algo_{i}:c1", "nn_a", f"algo_{i}", 1800.0 - i * 50.0, 50)
            for i in range(5)
        ]
        cfg2 = CullingConfig(
            min_games_for_cull=10,
            min_participants_keep=4,
            protect_baselines=False,
            protect_best_per_algo=False,
            algo_keep_per_nn=1,
        )
        with patch("app.tournament.composite_culling.get_elo_service"):
            ctrl2 = HierarchicalCullingController(config=cfg2)
            surviving_l2, culled_l2 = ctrl2._level2_algo_culling(l2_participants, set())

        assert len(surviving_l2) == 4
        assert len(culled_l2) == 1

    def test_composite_culling_handles_nan_and_none_ratings_without_stealing_protection(
        self,
    ) -> None:
        """NaN/None ratings must not crash or steal best_per_algo protection from real champions."""
        participants = [
            _make_participant("nan_nn:gumbel_mcts:c1", "nan_nn", "gumbel_mcts", float("nan"), 50),
            _make_participant("none_nn:gumbel_mcts:c1", "none_nn", "gumbel_mcts", None, 50),
            _make_participant("champ_nn:gumbel_mcts:c1", "champ_nn", "gumbel_mcts", 2000.0, 50),
            _make_participant("mid_nn:gumbel_mcts:c1", "mid_nn", "gumbel_mcts", 1500.0, 50),
        ]
        cfg = CullingConfig(
            min_games_for_cull=10,
            min_participants_keep=2,
            protect_baselines=False,
            protect_best_per_algo=True,
            diversity_min_algos=1,
            standard_keep_fraction=0.5,
        )
        with patch("app.tournament.composite_culling.get_elo_service"):
            ctrl = HierarchicalCullingController(config=cfg)
            protected = ctrl._identify_protected(participants)
            surviving, _ = ctrl._level3_elo_culling(participants, set(protected["best_per_algo"]))

        assert protected["best_per_algo"] == ["champ_nn:gumbel_mcts:c1"]
        assert any(p["participant_id"] == "champ_nn:gumbel_mcts:c1" for p in surviving)


# =============================================================================
# app.tournament.consistency_monitor Regression Tests
# =============================================================================


class TestConsistencyMonitorParity:
    """Parity and correctness regressions for app.tournament.consistency_monitor."""

    def test_consistency_monitor_validates_board_type_and_num_players(self) -> None:
        """ConsistencyMonitor must reject empty board_type and invalid num_players."""
        with patch("app.tournament.consistency_monitor.get_elo_service"):
            with pytest.raises(ValueError, match="board_type"):
                ConsistencyMonitor(board_type="   ", num_players=2)
            with pytest.raises(ValueError, match="num_players"):
                ConsistencyMonitor(board_type="square8", num_players=1)
            with pytest.raises(ValueError, match="num_players"):
                ConsistencyMonitor(board_type="square8", num_players=True)

    def test_check_rating_distribution_flags_nan_ratings_as_error_not_healthy(self) -> None:
        """Non-finite ratings in leaderboard must fail with severity='error', not report healthy."""
        svc = MagicMock()
        svc.get_composite_leaderboard.return_value = [
            {"rating": float("nan")},
            {"rating": 1200.0},
            {"rating": 1400.0},
            {"rating": 1600.0},
            {"rating": 1800.0},
        ]
        with patch("app.tournament.consistency_monitor.get_elo_service", return_value=svc):
            monitor = ConsistencyMonitor()
            check = monitor.check_rating_distribution()

        assert check.passed is False
        assert check.severity == "error"

    def test_check_nn_ranking_consistency_flags_nan_correlation_as_error(self) -> None:
        """NaN avg_rank_correlation must fail with severity='error' even if is_consistent=True."""
        fake_result = SimpleNamespace(
            nn_count=5,
            is_consistent=True,
            avg_rank_correlation=float("nan"),
            rank_violations=[],
            algorithms_compared=["gumbel_mcts", "mcts"],
        )
        with (
            patch("app.tournament.consistency_monitor.get_elo_service"),
            patch(
                "app.tournament.gauntlet_aggregation.check_nn_ranking_consistency",
                return_value=fake_result,
            ),
        ):
            monitor = ConsistencyMonitor()
            check = monitor.check_nn_ranking_consistency()

        assert check.passed is False
        assert check.severity == "error"

    def test_check_elo_transitivity_flags_non_finite_ratings_as_error(self) -> None:
        """Non-finite ratings in leaderboard must be flagged as an error in transitivity check."""
        svc = MagicMock()
        svc.get_composite_leaderboard.return_value = [
            {"nn_model_id": "n1", "ai_algorithm": "gumbel_mcts", "rating": 2000.0},
            {"nn_model_id": "n2", "ai_algorithm": "gumbel_mcts", "rating": 1900.0},
            {"nn_model_id": "n3", "ai_algorithm": "gumbel_mcts", "rating": 1800.0},
            {"nn_model_id": "n4", "ai_algorithm": "gumbel_mcts", "rating": 1700.0},
            {"nn_model_id": "n5", "ai_algorithm": "gumbel_mcts", "rating": 1600.0},
            {"nn_model_id": "n6", "ai_algorithm": "gumbel_mcts", "rating": float("nan")},
        ]
        with patch("app.tournament.consistency_monitor.get_elo_service", return_value=svc):
            monitor = ConsistencyMonitor()
            check = monitor.check_elo_transitivity()

        assert check.passed is False
        assert check.severity == "error"

    def test_check_baseline_anchoring_flags_non_finite_or_none_baseline_elo(self) -> None:
        """Non-finite or None baseline_elo must report a clear error check."""
        svc = MagicMock()
        svc.get_algorithm_baseline.return_value = {"baseline_elo": float("nan")}
        with patch("app.tournament.consistency_monitor.get_elo_service", return_value=svc):
            monitor = ConsistencyMonitor()
            check = monitor.check_baseline_anchoring()

        assert check.passed is False
        assert check.severity == "error"
        assert "non-finite" in check.message.lower() or "invalid" in check.message.lower()

    def test_check_algorithm_ranking_stability_normalizes_case(self) -> None:
        """Reversed algorithm order with mixed casing must still detect all 6 order violations."""
        svc = MagicMock()
        svc.get_algorithm_rankings.return_value = [
            {"ai_algorithm": "Policy_Only"},
            {"ai_algorithm": "Descent"},
            {"ai_algorithm": "MCTS"},
            {"ai_algorithm": "Gumbel_MCTS"},
        ]
        with patch("app.tournament.consistency_monitor.get_elo_service", return_value=svc):
            monitor = ConsistencyMonitor()
            check = monitor.check_algorithm_ranking_stability()

        assert check.passed is False
        assert check.severity == "error"
        assert check.details["violations"] == 6

    def test_check_games_played_distribution_handles_none_and_flags_negative(self) -> None:
        """None games_played coerces to 0 cleanly; negative games_played is flagged as error."""
        svc = MagicMock()
        svc.get_composite_leaderboard.return_value = [
            {"games_played": 40},
            {"games_played": None},
        ]
        with patch("app.tournament.consistency_monitor.get_elo_service", return_value=svc):
            monitor = ConsistencyMonitor()
            ok_check = monitor.check_games_played_distribution()

        assert ok_check.passed is True
        assert ok_check.severity == "info"
        assert ok_check.details["total_games"] == 40
        assert ok_check.details["reliable_count"] == 1

        svc.get_composite_leaderboard.return_value = [
            {"games_played": 40},
            {"games_played": -5},
        ]
        with patch("app.tournament.consistency_monitor.get_elo_service", return_value=svc):
            monitor = ConsistencyMonitor()
            bad_check = monitor.check_games_played_distribution()

        assert bad_check.passed is False
        assert bad_check.severity == "error"
