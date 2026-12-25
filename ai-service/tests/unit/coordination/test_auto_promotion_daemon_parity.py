"""Parity and regression tests for AutoPromotionDaemon (Wave 91).

Covers:
1. Model-path swap resetting stale per-model evaluation state while keeping config-level tracking.
2. Explicit falsy/zero beats_current_best and elo_improvement updates overriding stale values.
3. Preventing 0-game vs_random_rate/vs_heuristic_rate payloads from fabricating 50 games.
4. Reporting true non-zero elo_change in PROMOTION_COMPLETED before updating previous_elo.
5. Exact float-weighted gauntlet win rate (no int() truncation false rejections) and NaN rejection.
6. Head-to-head gate rejecting 0-game and non-finite win rates (cached and live).
7. NaN/Inf fail-closed guards in velocity, stability, data quality, and Elo improvement gates.
8. require_both_baselines=False still requiring enough games against both baselines.
9. Elo scan honoring config.enabled=False and rejecting NaN ratings / non-dict checkpoints.
10. SQLite LIKE wildcard escaping & prefix isolation in _get_best_elo_for_model and _archive_candidate_elo.
11. S3 candidate fetch rejecting path traversal and using atomic temp-file replacement.
12. Safe handling of None/non-dict payloads, opponent_results=None, and NaN/Inf win_rate.
13. Strict RFC-8259 JSON serialization in _persist_rejection (no bare NaN/Infinity) & bounded promotion history.
14. Resilient config_key parsing in _record_lineage.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.auto_promotion_daemon import (
    AutoPromotionConfig,
    AutoPromotionDaemon,
    PromotionCandidate,
)


def _create_elo_db(db_path: Path, rows: list[tuple[str, float | None, int, float | None]]) -> None:
    """Create a minimal unified_elo.db with elo_ratings and match_history tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT PRIMARY KEY,
                rating REAL,
                games_played INTEGER,
                archived_at REAL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE match_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_a TEXT,
                participant_b TEXT
            )
            """
        )
        conn.executemany(
            "INSERT INTO elo_ratings (participant_id, rating, games_played, archived_at) VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


class TestCandidateStateIsolation:
    """Tests for candidate state hygiene across model replacements and re-evaluations."""

    @pytest.mark.asyncio
    async def test_model_path_change_resets_stale_per_model_results(self) -> None:
        """Replacing model_path for a config_key must clear old model's cached results."""
        daemon = AutoPromotionDaemon()
        daemon._check_promotion = AsyncMock()

        await daemon._process_evaluation({
            "config_key": "hex8_2p",
            "model_path": "/models/candidate_v1.pth",
            "opponent_type": "RANDOM",
            "win_rate": 0.95,
            "games_played": 60,
            "elo_improvement": 45.0,
            "estimated_elo": 1700.0,
            "beats_current_best": True,
        })
        candidate = daemon._candidates["hex8_2p"]
        candidate.evaluation_results["CANONICAL"] = 0.72
        candidate.evaluation_games["CANONICAL"] = 100
        candidate.consecutive_passes = 3
        candidate.last_promotion_time = 12345.0
        candidate.previous_elo = 1655.0

        # New candidate model for the same config_key arrives with only HEURISTIC result
        await daemon._process_evaluation({
            "config_key": "hex8_2p",
            "model_path": "/models/candidate_v2.pth",
            "opponent_type": "HEURISTIC",
            "win_rate": 0.40,
            "games_played": 50,
        })

        updated = daemon._candidates["hex8_2p"]
        assert updated.model_path == "/models/candidate_v2.pth"
        assert "RANDOM" not in updated.evaluation_results
        assert "CANONICAL" not in updated.evaluation_results
        assert "CANONICAL" not in updated.evaluation_games
        assert updated.evaluation_results == {"HEURISTIC": 0.40}
        assert updated.evaluation_games == {"HEURISTIC": 50}
        assert updated.consecutive_passes == 0
        assert updated.beats_current_best is False
        assert updated.elo_improvement == 0.0
        assert updated.estimated_elo == 0.0
        # Config-level history must be preserved across candidates
        assert updated.last_promotion_time == 12345.0
        assert updated.previous_elo == 1655.0

    @pytest.mark.asyncio
    async def test_explicit_false_beats_current_best_and_zero_elo_override_stale_values(self) -> None:
        """Explicit beats_current_best=False and elo_improvement=0.0 must clear sticky truthy state."""
        daemon = AutoPromotionDaemon()
        daemon._check_promotion = AsyncMock()

        await daemon._process_evaluation({
            "config_key": "hex8_2p",
            "model_path": "/models/candidate_v1.pth",
            "opponent_type": "RANDOM",
            "win_rate": 0.90,
            "games_played": 60,
            "elo_improvement": 35.0,
            "beats_current_best": True,
        })
        assert daemon._candidates["hex8_2p"].beats_current_best is True
        assert daemon._candidates["hex8_2p"].elo_improvement == 35.0

        await daemon._process_evaluation({
            "config_key": "hex8_2p",
            "model_path": "/models/candidate_v1.pth",
            "opponent_type": "HEURISTIC",
            "win_rate": 0.65,
            "games_played": 60,
            "elo_improvement": 0.0,
            "beats_current_best": False,
        })
        cand = daemon._candidates["hex8_2p"]
        assert cand.beats_current_best is False
        assert cand.elo_improvement == 0.0

    @pytest.mark.asyncio
    async def test_zero_games_gauntlet_payload_does_not_fabricate_50_games(self) -> None:
        """vs_random_rate/vs_heuristic_rate with games_played=0 must NOT fabricate 50 games."""
        daemon = AutoPromotionDaemon()
        daemon._check_promotion = AsyncMock()

        await daemon._process_evaluation({
            "config_key": "hex8_2p",
            "model_path": "/models/candidate.pth",
            "vs_random_rate": 0.95,
            "vs_heuristic_rate": 0.80,
            "games_played": 0,
        })

        cand = daemon._candidates["hex8_2p"]
        assert cand.evaluation_games.get("RANDOM", 0) == 0
        assert cand.evaluation_games.get("HEURISTIC", 0) == 0


class TestPromotionCompletionAndGates:
    """Tests for promotion completion metrics and gate correctness."""

    @pytest.mark.asyncio
    async def test_promote_model_emits_true_elo_change_before_updating_previous_elo(self) -> None:
        """PROMOTION_COMPLETED must report estimated_elo - old_previous_elo, not 0.0."""
        config = AutoPromotionConfig(
            quality_gate_enabled=False,
            stability_gate_enabled=False,
            gauntlet_verification_enabled=False,
            head_to_head_enabled=False,
            dry_run=False,
        )
        daemon = AutoPromotionDaemon(config=config)
        candidate = PromotionCandidate(
            config_key="hex8_2p",
            model_path="/models/candidate_hex8_2p.pth",
            previous_elo=1500.0,
            estimated_elo=1565.0,
            evaluation_results={"RANDOM": 0.95, "HEURISTIC": 0.75},
            evaluation_games={"RANDOM": 60, "HEURISTIC": 60},
        )

        captured_completed_payloads: list[dict] = []

        async def fake_publish(*, event_type, payload, source):
            if event_type == "PROMOTION_COMPLETED":
                captured_completed_payloads.append(payload)

        mock_controller = MagicMock()
        mock_controller.execute_promotion.return_value = True

        with (
            patch("app.training.promotion_controller.PromotionController", return_value=mock_controller),
            patch("app.coordination.event_router.publish", side_effect=fake_publish),
            patch.object(daemon, "_emit_promotion_event", new=AsyncMock()),
            patch.object(daemon, "_submit_to_hashgraph_consensus", new=AsyncMock()),
            patch.object(daemon, "_record_lineage", new=AsyncMock()),
        ):
            await daemon._promote_model(candidate)

        assert len(captured_completed_payloads) == 1
        assert captured_completed_payloads[0]["elo_change"] == pytest.approx(65.0)
        assert captured_completed_payloads[0]["previous_elo"] == pytest.approx(1500.0)
        assert candidate.previous_elo == pytest.approx(1565.0)

    @pytest.mark.asyncio
    async def test_gauntlet_gate_uses_exact_weighted_rate_and_rejects_nan(self) -> None:
        """55% over 50 games (27.5 weighted wins) must not truncate to 27/50=54%, and NaN must reject."""
        config = AutoPromotionConfig(min_gauntlet_win_rate=0.55)
        daemon = AutoPromotionDaemon(config=config)

        # 0.55 * 50 = 27.5; int(27.5) == 27 -> 27/50 = 0.54 < 0.55 was a false rejection!
        exact_candidate = PromotionCandidate(
            config_key="hex8_2p",
            model_path="/models/c.pth",
            evaluation_results={"HEURISTIC": 0.55},
            evaluation_games={"HEURISTIC": 50},
        )
        passed, reason = await daemon._check_gauntlet_gate(exact_candidate)
        assert passed is True, f"Expected exact 55% over 50 games to pass, got: {reason}"

        # NaN win rate must fail closed cleanly rather than raising ValueError
        nan_candidate = PromotionCandidate(
            config_key="hex8_2p",
            model_path="/models/c.pth",
            evaluation_results={"HEURISTIC": float("nan")},
            evaluation_games={"HEURISTIC": 50},
        )
        passed_nan, reason_nan = await daemon._check_gauntlet_gate(nan_candidate)
        assert passed_nan is False
        assert "invalid" in reason_nan or "nan" in reason_nan.lower() or "gauntlet" in reason_nan

    @pytest.mark.asyncio
    async def test_head_to_head_gate_rejects_zero_games_and_nan(self) -> None:
        """H2H gate must reject 0-game or NaN win_rate results (both cached and live)."""
        config = AutoPromotionConfig(min_win_rate_vs_canonical=0.55)
        daemon = AutoPromotionDaemon(config=config)

        # Cached 0-game result must NOT pass from cache
        cand_zero = PromotionCandidate(
            config_key="hex8_2p",
            model_path="/models/c.pth",
            evaluation_results={"CANONICAL": 1.0},
            evaluation_games={"CANONICAL": 0},
        )
        with (
            patch("os.path.exists", return_value=True),
            patch(
                "app.training.game_gauntlet.run_model_vs_model",
                return_value={"win_rate": 1.0, "games_played": 0},
            ),
        ):
            passed, reason = await daemon._check_head_to_head_gate(cand_zero)
        assert passed is False, f"0-game H2H must fail, got: {reason}"

        # Live NaN win rate must fail closed
        cand_nan = PromotionCandidate(
            config_key="hex8_2p",
            model_path="/models/c.pth",
        )
        with (
            patch("os.path.exists", return_value=True),
            patch(
                "app.training.game_gauntlet.run_model_vs_model",
                return_value={"win_rate": float("nan"), "games_played": 100},
            ),
        ):
            passed_nan, _ = await daemon._check_head_to_head_gate(cand_nan)
        assert passed_nan is False

    @pytest.mark.asyncio
    async def test_nan_metrics_fail_closed_across_velocity_stability_quality_and_elo_gates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """NaN in velocity, volatility, quality_score, or elo_improvement must fail closed."""
        config = AutoPromotionConfig(
            velocity_gate_enabled=True,
            stability_gate_enabled=True,
            quality_gate_enabled=True,
            min_training_games=1,
            min_elo_improvement=25.0,
        )
        daemon = AutoPromotionDaemon(config=config)
        cand = PromotionCandidate(
            config_key="hex8_2p",
            model_path="/models/c.pth",
            evaluation_results={"RANDOM": 0.95, "HEURISTIC": 0.80},
            evaluation_games={"RANDOM": 60, "HEURISTIC": 60},
            elo_improvement=float("nan"),
            training_game_count=10000,
        )

        # 1. Velocity gate with NaN slope
        with (
            patch("app.coordination.auto_promotion_daemon.HAS_ELO_TREND", True),
            patch(
                "app.coordination.auto_promotion_daemon.get_elo_trend_for_config",
                return_value={"slope": float("nan"), "is_declining": False},
            ),
        ):
            v_ok, _ = await daemon._check_velocity_gate(cand)
        assert v_ok is False

        # 2. Stability gate with NaN volatility_score
        fake_level = SimpleNamespace(value="stable")
        fake_assessment = SimpleNamespace(
            level=fake_level,
            volatility_score=float("nan"),
            slope=1.0,
            sample_count=10,
            recommended_actions=[],
            promotion_safe=True,
        )
        with patch(
            "app.coordination.stability_heuristic.assess_model_stability",
            return_value=fake_assessment,
        ):
            s_ok, _ = await daemon._check_stability_gate(cand)
        assert s_ok is False

        # 3. Data quality gate with NaN quality_score
        monkeypatch.chdir(tmp_path)
        db_file = tmp_path / "data" / "games" / "canonical_hex8_2p.db"
        db_file.parent.mkdir(parents=True, exist_ok=True)
        db_file.write_bytes(b"")

        fake_conn = MagicMock()
        fake_conn.execute.return_value.fetchone.return_value = (500,)
        fake_db = MagicMock()
        fake_db.__enter__.return_value = fake_db
        fake_db._get_conn.return_value.__enter__.return_value = fake_conn

        with (
            patch("app.db.game_replay.GameReplayDB", return_value=fake_db),
            patch(
                "app.training.data_quality.get_database_quality_score",
                return_value=float("nan"),
                create=True,
            ),
        ):
            q_ok, _ = await daemon._check_data_quality("hex8", 2)
        assert q_ok is False

        # 4. Elo improvement gate with NaN elo_improvement
        daemon._promote_model = AsyncMock()
        daemon._emit_promotion_rejected = MagicMock()
        with patch(
            "app.config.thresholds.should_promote_model",
            return_value=(True, "ok"),
        ):
            await daemon._check_promotion(cand)
        daemon._promote_model.assert_not_called()

    @pytest.mark.asyncio
    async def test_require_both_baselines_false_still_needs_games_for_both(self) -> None:
        """require_both_baselines=False must not promote a model with 0 RANDOM games."""
        config = AutoPromotionConfig(
            require_both_baselines=False,
            min_elo_improvement=0.0,
            velocity_gate_enabled=False,
        )
        daemon = AutoPromotionDaemon(config=config)
        daemon._promote_model = AsyncMock()
        daemon._emit_promotion_rejected = MagicMock()

        cand = PromotionCandidate(
            config_key="hex8_2p",
            model_path="/models/c.pth",
            evaluation_results={"HEURISTIC": 0.80},
            evaluation_games={"HEURISTIC": 60},
            beats_current_best=True,
        )
        with patch(
            "app.config.thresholds.should_promote_model",
            return_value=(True, "passes"),
        ):
            await daemon._check_promotion(cand)

        daemon._promote_model.assert_not_awaited()


class TestEloScanSqlAndS3Safety:
    """Tests for Elo-scan controls, SQL LIKE safety, and S3 download safety."""

    @pytest.mark.asyncio
    async def test_elo_scan_honors_disabled_flag_and_blocks_nan_elo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_scan_candidates_for_elo_promotion must skip when disabled and block NaN Elo."""
        monkeypatch.chdir(tmp_path)
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        (models_dir / "candidate_hex8_2p.pth").write_bytes(b"model-bytes")

        # 1. Disabled config must not fetch S3 or promote
        disabled_daemon = AutoPromotionDaemon(config=AutoPromotionConfig(enabled=False))
        disabled_daemon._fetch_candidates_from_s3 = AsyncMock(return_value=0)
        await disabled_daemon._scan_candidates_for_elo_promotion()
        disabled_daemon._fetch_candidates_from_s3.assert_not_awaited()

        # 2. NaN candidate_elo must NOT pass gap < MIN_ELO_GAP
        enabled_daemon = AutoPromotionDaemon(config=AutoPromotionConfig(enabled=True))
        enabled_daemon._fetch_candidates_from_s3 = AsyncMock(return_value=0)
        mock_controller = MagicMock()
        with (
            patch.object(
                enabled_daemon,
                "_get_best_elo_for_model",
                side_effect=[(float("nan"), 100), (1500.0, 100)],
            ),
            patch("torch.load", return_value={f"w{i}": i for i in range(6)}),
            patch("app.training.promotion_controller.PromotionController", return_value=mock_controller),
        ):
            await enabled_daemon._scan_candidates_for_elo_promotion()

        mock_controller.execute_promotion.assert_not_called()

    @pytest.mark.asyncio
    async def test_sql_like_escaping_and_prefix_isolation_in_elo_queries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Underscores and prefix siblings must not collide in _get_best_elo_for_model or _archive_candidate_elo."""
        monkeypatch.chdir(tmp_path)
        db_path = tmp_path / "data" / "unified_elo.db"
        _create_elo_db(
            db_path,
            [
                ("candidate_hex8_2p:gumbel_mcts:d2", 1620.0, 60, None),
                ("candidate_hex8_2p_v2:gumbel_mcts:d2", 1999.0, 80, None),
                ("candidateXhex8X2p:gumbel_mcts:d2", 2100.0, 90, None),
            ],
        )

        daemon = AutoPromotionDaemon()
        best_elo, best_games = daemon._get_best_elo_for_model("candidate_hex8_2p")
        assert best_elo == pytest.approx(1620.0)
        assert best_games == 60

        await daemon._archive_candidate_elo("candidate_hex8_2p")

        conn = sqlite3.connect(str(db_path))
        try:
            remaining = {
                row[0] for row in conn.execute("SELECT participant_id FROM elo_ratings").fetchall()
            }
        finally:
            conn.close()

        assert "candidate_hex8_2p:gumbel_mcts:d2" not in remaining
        assert "candidate_hex8_2p_v2:gumbel_mcts:d2" in remaining
        assert "candidateXhex8X2p:gumbel_mcts:d2" in remaining

    @pytest.mark.asyncio
    async def test_s3_fetch_rejects_path_traversal_and_preserves_local_file_on_failed_download(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """S3 fetch must ignore traversal filenames and never corrupt local file on failed cp."""
        monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        existing_local = models_dir / "candidate_hex8_2p.pth"
        existing_local.write_bytes(b"ORIGINAL_VALID_WEIGHTS")

        s3_listing = (
            "2026-12-22 00:00:00 100 candidate_../../escape.pth\n"
            "2026-12-22 00:00:00 999 candidate_hex8_2p.pth\n"
        )
        cp_calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            if cmd[:3] == ["aws", "s3", "ls"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=s3_listing, stderr="")
            cp_calls.append(cmd)
            # Simulate an interrupted/failed download that writes partial garbage to target arg
            target_path = Path(cmd[4])
            target_path.write_bytes(b"TRUNCATED_CORRUPT")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="network reset")

        daemon = AutoPromotionDaemon()
        with patch("subprocess.run", side_effect=fake_run):
            fetched = await daemon._fetch_candidates_from_s3(models_dir)

        assert fetched == 0
        # Path traversal entry must never have triggered an aws s3 cp call
        assert len(cp_calls) == 1
        assert "escape.pth" not in " ".join(cp_calls[0])
        # Existing valid local file must remain completely intact (atomic temp file!)
        assert existing_local.read_bytes() == b"ORIGINAL_VALID_WEIGHTS"

    @pytest.mark.asyncio
    async def test_without_the_switch_nothing_is_fetched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The log says so once, not in every round."""
        monkeypatch.delenv("RINGRIFT_S3_ENABLED", raising=False)
        daemon = AutoPromotionDaemon()
        with patch("subprocess.run") as aws, caplog.at_level("INFO"):
            for _ in range(2):
                assert await daemon._fetch_candidates_from_s3(tmp_path) == 0
        aws.assert_not_called()
        assert caplog.text.count("RINGRIFT_S3_ENABLED is off") == 1


class TestSeveralCandidatesPerConfig:
    """Every training has a file of its own, so a config can have several candidates."""

    @pytest.fixture
    def scan(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """Scan models with these contents and ratings. Returns the names of the promoted ones."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "models").mkdir()

        async def run(models: dict[str, tuple[bytes, float, int]], outcome=None) -> list[tuple[str, str]]:
            for name, (content, _elo, _games) in models.items():
                (tmp_path / "models" / f"{name}.pth").write_bytes(content)
            daemon = AutoPromotionDaemon(config=AutoPromotionConfig(enabled=True))
            daemon._fetch_candidates_from_s3 = AsyncMock(return_value=0)
            controller = MagicMock()
            controller.execute_promotion.side_effect = outcome
            with (
                patch.object(
                    daemon, "_get_best_elo_for_model", side_effect=lambda stem: models.get(stem, (b"", None, 0))[1:]
                ),
                patch("torch.load", return_value={f"w{i}": i for i in range(6)}),
                patch("app.training.promotion_controller.PromotionController", return_value=controller),
                patch("app.coordination.event_emission_helpers.safe_emit_event"),
            ):
                await daemon._scan_candidates_for_elo_promotion()
            decisions = [call.args[0] for call in controller.execute_promotion.call_args_list]
            return [(decision.model_id, Path(decision.model_path).stem) for decision in decisions]

        return run

    @pytest.mark.asyncio
    async def test_only_the_best_one_is_promoted_for_its_config(self, scan) -> None:
        promoted = await scan({
            "canonical_hex8_2p": (b"now", 1500.0, 100),
            "candidate_hex8_2p_job-a": (b"a", 1600.0, 100),
            "candidate_hex8_2p_v4_job-b": (b"b", 1700.0, 100),
            "candidate_hex8_2p_job-c": (b"c", 1900.0, 3),
            "candidate_square8_4p_job-d": (b"d", 1600.0, 100),
        })
        assert sorted(promoted) == [
            ("hex8_2p", "candidate_hex8_2p_v4_job-b"),
            ("square8_4p", "candidate_square8_4p_job-d"),
        ]

    @pytest.mark.asyncio
    async def test_a_weaker_one_does_not_replace_the_one_that_was_promoted(self, scan) -> None:
        """The rating of the canonical model may still be the one of its predecessor."""
        assert await scan({
            "canonical_hex8_2p": (b"b", 1500.0, 100),
            "candidate_hex8_2p_job-a": (b"a", 1600.0, 100),
            "candidate_hex8_2p_job-b": (b"b", 1700.0, 100),
        }) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("outcome", [[False, True], [RuntimeError("no lock"), True]])
    async def test_a_weaker_one_is_not_tried_after_the_best_one_failed(self, scan, outcome) -> None:
        """Another program may have been promoting the best one at that moment."""
        assert await scan({
            "canonical_hex8_2p": (b"now", 1500.0, 100),
            "candidate_hex8_2p_job-a": (b"a", 1600.0, 100),
            "candidate_hex8_2p_job-b": (b"b", 1700.0, 100),
        }, outcome) == [("hex8_2p", "candidate_hex8_2p_job-b")]

    @pytest.mark.asyncio
    async def test_a_fetched_one_is_evaluated_for_its_config(self) -> None:
        queue = MagicMock()
        with patch("app.coordination.evaluation_queue.get_evaluation_queue", return_value=queue):
            await AutoPromotionDaemon()._queue_candidate_evaluation(Path("models/candidate_square8_4p_v4_job-a.pth"))
        request = queue.add_request.call_args.kwargs
        assert (request["board_type"], request["num_players"]) == ("square8", 4)
        assert request["model_path"] == "models/candidate_square8_4p_v4_job-a.pth"


class TestPayloadPersistenceAndLineageHygiene:
    """Tests for malformed payloads, strict JSON persistence, bounded history, and lineage."""

    @pytest.mark.asyncio
    async def test_on_evaluation_completed_handles_none_payload_and_nan_win_rate(self) -> None:
        """None payload, opponent_results=None, and NaN win_rate must not crash or poison candidate."""
        daemon = AutoPromotionDaemon()
        daemon._check_promotion = AsyncMock()

        # None payload event must be ignored cleanly
        await daemon._on_evaluation_completed(SimpleNamespace(payload=None))
        assert daemon._candidates == {}

        # opponent_results=None and NaN win_rate must not raise or store NaN
        await daemon._process_evaluation({
            "config_key": "hex8_2p",
            "model_path": "/models/c.pth",
            "opponent_type": "RANDOM",
            "win_rate": float("nan"),
            "games_played": 50,
            "opponent_results": None,
        })
        cand = daemon._candidates["hex8_2p"]
        assert "RANDOM" not in cand.evaluation_results

    def test_persist_rejection_writes_strict_json_without_nan_tokens(self, tmp_path: Path) -> None:
        """_persist_rejection must sanitize NaN/Inf floats so output is valid RFC-8259 JSON."""
        daemon = AutoPromotionDaemon()
        out_file = tmp_path / "data" / "promotion_rejections.jsonl"
        out_file.parent.mkdir(parents=True, exist_ok=True)

        fake_module_file = tmp_path / "app" / "coordination" / "auto_promotion_daemon.py"
        with patch("app.coordination.auto_promotion_daemon.__file__", str(fake_module_file)):
            daemon._persist_rejection({
                "config_key": "hex8_2p",
                "gate": "velocity",
                "reason": "nan slope",
                "actual": float("nan"),
                "threshold": float("inf"),
                "estimated_elo": float("-inf"),
            })

        raw = out_file.read_text(encoding="utf-8").strip()
        assert "NaN" not in raw
        assert "Infinity" not in raw
        parsed = json.loads(raw)
        assert parsed["actual"] is None
        assert parsed["threshold"] is None
        assert parsed["estimated_elo"] is None

    @pytest.mark.asyncio
    async def test_record_lineage_handles_nonstandard_config_key_without_value_error(self) -> None:
        """_record_lineage must handle non-standard config keys gracefully instead of raising ValueError."""
        daemon = AutoPromotionDaemon()
        cand = PromotionCandidate(
            config_key="custom_model",
            model_path="/models/custom.pth",
            evaluation_results={"RANDOM": 0.9, "HEURISTIC": 0.7},
            estimated_elo=1600.0,
        )

        mock_register = MagicMock(return_value="model_123")
        mock_update = MagicMock()
        with (
            patch("app.model_lineage.register_model", mock_register),
            patch("app.model_lineage.update_performance", mock_update),
        ):
            await daemon._record_lineage(cand)

        mock_register.assert_called_once()
        assert mock_register.call_args.kwargs["num_players"] == 2
