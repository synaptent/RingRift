"""Regression tests for app.tournament.elo and app.tournament.model_culling.

Covers:
- EloCalculator parameter validation, overflow-safe expected_score, NaN/Inf rejection
- Multiplayer Elo duplicate-agent and invalid-rank guards
- EloRating NaN confidence_interval fallback, negative games_played safety,
  timezone-aware and unsorted rating_history velocity computation
- ModelCullingController parameter/config_key validation, path-traversal prevention,
  missing-table and NULL-column SQLite safety, rollback on DB failure + kept accounting,
  NaN-safe protected model selection, atomic manifest export + strict manifest loading,
  and sys.executable usage in cluster sync.
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.tournament.elo import EloCalculator, EloRating
from app.tournament.model_culling import ModelCullingController, ModelInfo


def _create_elo_db(
    db_path: Path,
    rows: list[tuple[str, str, int, float | None, int | None]],
    *,
    with_archived_cols: bool = True,
) -> None:
    """Create a minimal elo_ratings SQLite database for culling tests."""
    conn = sqlite3.connect(str(db_path))
    try:
        extra_cols = ", archived_at REAL, archive_reason TEXT" if with_archived_cols else ""
        conn.execute(
            f"""
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                games_played INTEGER
                {extra_cols}
            )
            """
        )
        for pid, board_type, num_players, rating, games_played in rows:
            if with_archived_cols:
                conn.execute(
                    """
                    INSERT INTO elo_ratings
                    (participant_id, board_type, num_players, rating, games_played, archived_at, archive_reason)
                    VALUES (?, ?, ?, ?, ?, NULL, NULL)
                    """,
                    (pid, board_type, num_players, rating, games_played),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO elo_ratings
                    (participant_id, board_type, num_players, rating, games_played)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (pid, board_type, num_players, rating, games_played),
                )
        conn.commit()
    finally:
        conn.close()


# =============================================================================
# app.tournament.elo Regression Tests
# =============================================================================


class TestTournamentEloParity:
    """Parity and correctness regressions for app.tournament.elo."""

    def test_elo_calculator_rejects_invalid_init_params(self) -> None:
        """EloCalculator must reject non-finite or negative K-factors and invalid thresholds."""
        with pytest.raises(ValueError, match="initial_rating"):
            EloCalculator(initial_rating=float("nan"))

        with pytest.raises(ValueError, match="k_factor"):
            EloCalculator(k_factor=-1.0)

        with pytest.raises(ValueError, match="k_factor_high_rated"):
            EloCalculator(k_factor_high_rated=float("inf"))

        with pytest.raises(ValueError, match="high_rated_threshold"):
            EloCalculator(high_rated_threshold=float("nan"))

        with pytest.raises(ValueError, match="k_factor_provisional"):
            EloCalculator(k_factor_provisional=-10.0)

        with pytest.raises(ValueError, match="provisional_games"):
            EloCalculator(provisional_games=-1)

    def test_expected_score_handles_extreme_rating_gaps_and_rejects_non_finite(self) -> None:
        """expected_score must not OverflowError on huge gaps and must reject NaN/Inf."""
        calc = EloCalculator()
        assert calc.expected_score(0.0, 200_000.0) == 0.0
        assert calc.expected_score(200_000.0, 0.0) == 1.0

        with pytest.raises(ValueError, match="finite"):
            calc.expected_score(float("nan"), 1500.0)

        with pytest.raises(ValueError, match="finite"):
            calc.expected_score(1500.0, float("inf"))

    def test_update_multiplayer_rejects_duplicate_agents_without_mutation(self) -> None:
        """Duplicate agent IDs in multiplayer rankings must raise without mutating state."""
        calc = EloCalculator()
        with pytest.raises(ValueError, match=r"[Dd]uplicate"):
            calc.update_multiplayer_ratings(["a", "a", "b"])
        assert calc.get_all_ratings() == {}

        with pytest.raises(ValueError, match=r"[Dd]uplicate"):
            calc.update_multiplayer_with_ties([("a", 1), ("a", 2), ("b", 3)])
        assert calc.get_all_ratings() == {}

    def test_update_multiplayer_with_ties_rejects_non_finite_or_bool_ranks(self) -> None:
        """update_multiplayer_with_ties must reject bool or non-finite ranks before registration."""
        calc = EloCalculator()
        with pytest.raises(ValueError, match="rank"):
            calc.update_multiplayer_with_ties([("a", True), ("b", 2)])
        assert calc.get_all_ratings() == {}

        with pytest.raises(ValueError, match="rank"):
            calc.update_multiplayer_with_ties([("a", float("nan")), ("b", 2)])  # type: ignore[list-item]
        assert calc.get_all_ratings() == {}

    def test_confidence_interval_nan_falls_back_to_95_and_negative_games_clamped(self) -> None:
        """NaN confidence must fall back to 0.95 CI, and negative games_played must clamp safely."""
        rating = EloRating(agent_id="a", rating=1600.0, games_played=50)
        assert rating.confidence_interval(float("nan")) == rating.ci_95
        assert rating.confidence_interval(float("inf")) == rating.ci_95

        neg = EloRating(agent_id="neg", rating=1500.0, games_played=-10)
        assert neg.rating_deviation == neg.INITIAL_RD
        assert neg.win_rate == 0.0
        assert neg.expected_score == 0.5

    def test_compute_velocity_handles_timezone_aware_and_unsorted_history(self) -> None:
        """compute_velocity must support timezone-aware datetimes and sort unsorted history."""
        now_utc = datetime.now(timezone.utc)
        t_earlier = now_utc - timedelta(hours=2)
        t_later = now_utc - timedelta(hours=1)
        # Intentionally pass history in reverse chronological order with tz-aware timestamps
        rating = EloRating(
            agent_id="tz_agent",
            rating=1550.0,
            games_played=2,
            rating_history=[(t_later, 1550.0), (t_earlier, 1500.0)],
        )

        vel = rating.compute_velocity(lookback_hours=24.0)
        assert vel.elo_start == 1500.0
        assert vel.elo_end == 1550.0
        assert vel.elo_per_hour == pytest.approx(50.0, abs=1e-6)
        assert vel.trend == "improving"

    def test_compute_velocity_rejects_invalid_lookback_and_thresholds(self) -> None:
        """compute_velocity must reject non-positive/non-finite lookback_hours and thresholds."""
        rating = EloRating(agent_id="a", rating=1500.0)
        with pytest.raises(ValueError, match="lookback_hours"):
            rating.compute_velocity(lookback_hours=0.0)
        with pytest.raises(ValueError, match="lookback_hours"):
            rating.compute_velocity(lookback_hours=float("nan"))
        with pytest.raises(ValueError, match="improving_threshold_per_hour"):
            rating.compute_velocity(improving_threshold_per_hour=float("nan"))
        with pytest.raises(ValueError, match="declining_threshold_per_hour"):
            rating.compute_velocity(declining_threshold_per_hour=float("inf"))


# =============================================================================
# app.tournament.model_culling Regression Tests
# =============================================================================


class TestModelCullingParity:
    """Parity and correctness regressions for app.tournament.model_culling."""

    def test_model_culling_controller_validates_init_params_and_config_keys(
        self, tmp_path: Path
    ) -> None:
        """Controller must validate cull_threshold/keep_fraction and config_key syntax."""
        db_path = tmp_path / "elo.db"
        model_dir = tmp_path / "models"

        with pytest.raises(ValueError, match="cull_threshold"):
            ModelCullingController(db_path, model_dir, cull_threshold=-1)
        with pytest.raises(ValueError, match="keep_fraction"):
            ModelCullingController(db_path, model_dir, keep_fraction=0.0)
        with pytest.raises(ValueError, match="keep_fraction"):
            ModelCullingController(db_path, model_dir, keep_fraction=1.5)
        with pytest.raises(ValueError, match="keep_fraction"):
            ModelCullingController(db_path, model_dir, keep_fraction=float("nan"))

        culler = ModelCullingController(db_path, model_dir)
        for bad_key in ("square8", "../evil_2p", "square8_0p", "square8_2p_extra"):
            with pytest.raises(ValueError, match="config_key"):
                culler.get_models_for_config(bad_key)

    def test_get_models_for_config_handles_missing_table_and_null_columns(
        self, tmp_path: Path
    ) -> None:
        """Missing elo_ratings table returns [], and NULL rating/games_played do not crash culling."""
        empty_db = tmp_path / "empty.db"
        sqlite3.connect(str(empty_db)).close()
        culler_empty = ModelCullingController(empty_db, tmp_path / "models")
        assert culler_empty.get_models_for_config("square8_2p") == []

        null_db = tmp_path / "nulls.db"
        rows = [
            ("m_top", "square8", 2, 1700.0, 50),
            ("m_null_games", "square8", 2, 1200.0, None),
            ("m_null_rating", "square8", 2, None, 40),
        ]
        _create_elo_db(null_db, rows)
        culler = ModelCullingController(null_db, tmp_path / "models", cull_threshold=1, keep_fraction=0.5)
        culler.MIN_KEEP = 1
        with patch.object(culler, "_trigger_cluster_sync"):
            result = culler.check_and_cull("square8_2p")

        # m_null_games has NULL games_played -> treated as 0 < MIN_GAMES_FOR_CULL (protected)
        assert "m_null_games" in result.preserved_models
        assert result.culled + result.kept == 3

    def test_archive_model_blocks_path_traversal_outside_model_dir(self, tmp_path: Path) -> None:
        """_archive_model must never move files residing outside model_dir."""
        db_path = tmp_path / "elo.db"
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        outside_file = tmp_path / "secret.pth"
        outside_file.write_bytes(b"SENSITIVE_MODEL")

        _create_elo_db(db_path, [("../secret", "square8", 2, 1200.0, 50)])
        culler = ModelCullingController(db_path, model_dir)
        malicious = ModelInfo(
            model_id="../secret",
            filename="../secret.pth",
            elo=1200.0,
            games_played=50,
            config_key="square8_2p",
        )
        culler._archive_model(malicious, "square8_2p")

        assert outside_file.exists()
        assert outside_file.read_bytes() == b"SENSITIVE_MODEL"

    def test_archive_model_rolls_back_file_move_on_db_error_and_preserves_kept_count(
        self, tmp_path: Path
    ) -> None:
        """DB error during _mark_archived rolls back the moved file and keeps culled+kept accurate."""
        db_path = tmp_path / "elo.db"
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        rows = [
            ("m_high", "square8", 2, 1800.0, 50),
            ("m_low", "square8", 2, 1200.0, 50),
        ]
        _create_elo_db(db_path, rows)
        low_file = model_dir / "m_low.pth"
        low_file.write_bytes(b"MODEL_DATA")

        culler = ModelCullingController(db_path, model_dir, cull_threshold=1, keep_fraction=0.5)
        culler.MIN_KEEP = 1

        with (
            patch.object(culler, "_mark_archived", side_effect=sqlite3.OperationalError("db locked")),
            patch.object(culler, "_trigger_cluster_sync"),
        ):
            result = culler.check_and_cull("square8_2p")

        # File move must be rolled back on DB failure
        assert low_file.exists()
        assert low_file.read_bytes() == b"MODEL_DATA"
        assert not (model_dir / "archived" / "square8_2p" / "m_low.pth").exists()
        # Failed archive must remain accounted for in kept / preserved_models
        assert result.culled == 0
        assert result.kept == 2
        assert set(result.preserved_models) == {"m_high", "m_low"}

    def test_get_protected_model_set_ignores_nan_ratings(self, tmp_path: Path) -> None:
        """A NaN rating must not poison max() or displace top models in get_protected_model_set."""
        culler = ModelCullingController(tmp_path / "elo.db", tmp_path / "models", keep_fraction=0.5)
        models = [
            ModelInfo("nan_model:gumbel:c1", "nan_model.pth", float("nan"), 50, "square8_2p"),
            ModelInfo("nan_model:mcts:c2", "nan_model.pth", 1300.0, 50, "square8_2p"),
            ModelInfo("strong_model:gumbel:c1", "strong_model.pth", 1900.0, 50, "square8_2p"),
        ]
        with patch.object(culler, "get_models_for_config", return_value=models):
            protected = culler.get_protected_model_set("square8_2p")

        assert "strong_model" in protected
        assert "strong_model:gumbel:c1" in protected
        assert "nan_model" not in protected

    def test_export_and_load_cull_manifest_atomic_and_strict(self, tmp_path: Path) -> None:
        """export_cull_manifest creates parent dir, writes atomically with consistent schema; load validates."""
        db_path = tmp_path / "elo.db"
        model_dir = tmp_path / "nested" / "models"
        _create_elo_db(db_path, [("m1", "square8", 2, 1500.0, 30)], with_archived_cols=False)

        culler = ModelCullingController(db_path, model_dir)
        manifest_path = culler.export_cull_manifest()
        assert manifest_path.exists()
        initial_data = json.loads(manifest_path.read_text())
        assert initial_data["archived_ids"] == []
        assert initial_data["total_count"] == 0

        # Simulate mid-write failure: existing manifest must remain intact with no .tmp leftovers
        original_bytes = manifest_path.read_bytes()

        def failing_dump(_obj: object, fp: object, **_kwargs: object) -> None:
            fp.write('{"partial": ')  # type: ignore[union-attr]
            raise OSError("disk full")

        with patch("app.tournament.model_culling.json.dump", side_effect=failing_dump), pytest.raises(
            OSError, match="disk full"
        ):
            culler.export_cull_manifest()

        assert manifest_path.read_bytes() == original_bytes
        assert not list(model_dir.glob("*.tmp*"))

        # Malformed manifest payloads must return empty set instead of splitting a string
        manifest_path.write_text(json.dumps({"archived_ids": "not_a_list"}))
        assert culler.load_cull_manifest() == set()

        manifest_path.write_text(json.dumps(["a_list_not_a_dict"]))
        assert culler.load_cull_manifest() == set()

    def test_trigger_cluster_sync_uses_sys_executable(self, tmp_path: Path) -> None:
        """_trigger_cluster_sync must invoke sys.executable rather than hardcoded 'python'."""
        culler = ModelCullingController(tmp_path / "elo.db", tmp_path / "models")
        fake_proc = MagicMock(returncode=0, stdout="ok", stderr="")
        with (
            patch.object(Path, "exists", return_value=True),
            patch("app.tournament.model_culling.subprocess.run", return_value=fake_proc) as mock_run,
        ):
            culler._trigger_cluster_sync("square8_2p", 3)

        mock_run.assert_called_once()
        cmd = mock_run.call_args[0][0]
        assert cmd[0] == sys.executable
        assert math.isfinite(culler.KEEP_FRACTION)
