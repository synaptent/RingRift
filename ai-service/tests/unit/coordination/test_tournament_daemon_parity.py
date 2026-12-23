"""Parity and regression tests for TournamentDaemon (Wave 92).

Covers:
1. Calibration tournament calling play_single_game with valid kwargs, alternating stronger_player (1 vs 2), and reading GauntletGameResult.candidate_won.
2. Governor slot released in finally even on asyncio.CancelledError, plus monotonic non-negative duration.
3. Case-insensitive heuristic win-rate extraction for multi-harness/NNUE gates and NaN Elo/win_rate filtering.
4. _on_training_completed and _on_model_promoted accepting raw dict events and config_key payloads.
5. Recording failures via record_tournament_failure (not temporary errors.append) and only incrementing evaluations_completed on ladder success.
6. TournamentTypeSelector deep-copying caller weights, handling partial custom weights without KeyError, all-zero fallback, and rejecting NaN in set_weight.
7. GenerationTournamentScheduler skipping self-referential parent_generation and handling None/NaN/negative priority inputs.
8. _run_cycle calling task_done() and recording failure when _run_evaluation returns success=False.
9. _run_periodic_multi_harness evaluating priority configs before non-priority configs and filtering NaN harness metrics.
10. _on_start not leaking duplicate background tasks when called while tasks are alive.
11. _find_stale_models handling NaN last_match_time and invalid threshold safely.
12. _emit_evaluation_completed sanitizing NaN elo/win_rates and avoiding invalid '_0p' config_key.
13. OpponentDiversityMatrix deduplicating identical (model_type, harness_type, difficulty, model_id) specs and OpponentSpec clamping/sanitizing NaN difficulty.
14. _run_evaluation ImportError fallback preserving trigger/elo keys and _update_elo formatting None estimated_elo safely.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.ai.harness.base_harness import HarnessType, ModelType
from app.coordination.tournament_daemon import (
    GenerationTournamentScheduler,
    OpponentDiversityMatrix,
    OpponentSpec,
    TournamentDaemon,
    TournamentDaemonConfig,
    TournamentTypeSelector,
)


def _minimal_config(**overrides) -> TournamentDaemonConfig:
    defaults = {
        "trigger_on_training_completed": True,
        "trigger_on_model_promoted": False,
        "enable_periodic_ladder": False,
        "enable_calibration_tournaments": False,
        "enable_cross_nn_tournaments": False,
        "enable_periodic_multi_harness": False,
        "enable_stale_evaluation_detection": False,
        "enable_cross_config_tournaments": False,
        "enable_topn_roundrobin": False,
        "enable_game_recording": False,
        "enable_multi_harness_evaluation": False,
        "enable_nnue_baselines": False,
    }
    defaults.update(overrides)
    return TournamentDaemonConfig(**defaults)


class TestCalibrationAndEvaluationIntegrity:
    """Tests for calibration scoring, governor lifecycle, and evaluation metrics."""

    @pytest.mark.asyncio
    async def test_calibration_tournament_passes_valid_kwargs_and_alternates_stronger_player(
        self,
    ) -> None:
        """Calibration must call play_single_game with valid signature and alternate player 1/2."""
        from app.training.game_gauntlet import GauntletGameResult

        daemon = TournamentDaemon(config=_minimal_config(calibration_games=4))
        recorded_calls: list[dict] = []

        def fake_create_baseline(opponent, player_num, board_type, num_players=2):
            return SimpleNamespace(opponent=opponent, player_num=player_num)

        def fake_play_single_game(
            candidate_ai,
            opponent_ai,
            board_type,
            num_players=2,
            candidate_player=1,
            recording_config=None,
        ):
            recorded_calls.append({
                "candidate_player": candidate_player,
                "candidate_ai_player": candidate_ai.player_num,
                "opponent_ai_player": opponent_ai.player_num,
            })
            return GauntletGameResult(
                winner=candidate_player,
                move_count=20,
                victory_reason="territory",
                candidate_player=candidate_player,
                candidate_won=True,
            )

        with (
            patch("app.training.game_gauntlet.create_baseline_ai", side_effect=fake_create_baseline),
            patch("app.training.game_gauntlet.play_single_game", side_effect=fake_play_single_game),
        ):
            results = await daemon._run_calibration_tournament()

        assert results["success"] is True
        assert results["all_valid"] is True
        assert len(recorded_calls) == 16  # 4 pairs * 4 games
        # First pair's 4 games must alternate candidate_player 1, 2, 1, 2 matching AI player_num
        first_pair_players = [c["candidate_player"] for c in recorded_calls[:4]]
        assert first_pair_players == [1, 2, 1, 2]
        assert all(c["candidate_ai_player"] == c["candidate_player"] for c in recorded_calls[:4])
        for matchup in results["matchups"].values():
            assert matchup["wins"] == 4
            assert matchup["win_rate"] == pytest.approx(1.0)
            assert matchup["calibration_valid"] is True

    @pytest.mark.asyncio
    async def test_run_evaluation_releases_governor_slot_on_cancellation(self) -> None:
        """Governor slot must be released in finally even when _run_evaluation is cancelled."""
        daemon = TournamentDaemon(config=_minimal_config())
        fake_slot = object()
        mock_governor = MagicMock()
        mock_governor.try_acquire.return_value = fake_slot

        started = asyncio.Event()

        async def slow_to_thread(*args, **kwargs):
            started.set()
            await asyncio.sleep(10.0)

        with (
            patch("app.utils.coordinator_governor.get_governor", return_value=mock_governor),
            patch("app.coordination.tournament_daemon.asyncio.to_thread", side_effect=slow_to_thread),
        ):
            task = asyncio.create_task(daemon._run_evaluation("/m.pth", "hex8", 2))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        mock_governor.release.assert_called_once_with(fake_slot)

    @pytest.mark.asyncio
    async def test_run_evaluation_normalizes_heuristic_key_and_rejects_nan_elo(self) -> None:
        """Uppercase HEURISTIC key must trigger multi-harness, and NaN Elo must not poison results."""
        daemon = TournamentDaemon(
            config=_minimal_config(
                enable_multi_harness_evaluation=True,
                multi_harness_min_baseline_winrate=0.60,
            )
        )
        fake_gauntlet_result = SimpleNamespace(
            total_games=40,
            estimated_elo=float("nan"),
            opponent_results={
                "BaselineOpponent.RANDOM": {"win_rate": 0.95, "games": 20},
                "BaselineOpponent.HEURISTIC": {"win_rate": 0.75, "games": 20},
            },
        )
        mock_multi_harness = AsyncMock(return_value={"best_harness": "gumbel_mcts", "best_elo": 1650.0})
        mock_update_elo = AsyncMock()
        mock_emit = AsyncMock()

        with (
            # A busy machine must not make the governor refuse this evaluation.
            patch("app.utils.coordinator_governor.get_governor"),
            patch("app.training.game_gauntlet.run_baseline_gauntlet", return_value=fake_gauntlet_result),
            patch.object(daemon, "_run_multi_harness_evaluation", mock_multi_harness),
            patch.object(daemon, "_update_elo", mock_update_elo),
            patch.object(daemon, "_emit_evaluation_completed", mock_emit),
        ):
            results = await daemon._run_evaluation("/models/c.pth", "hex8", 2)

        assert results["success"] is True
        assert results["elo"] is None  # NaN Elo must be dropped
        mock_update_elo.assert_not_awaited()
        mock_multi_harness.assert_awaited_once()  # Uppercase HEURISTIC key must still match!

    @pytest.mark.asyncio
    async def test_run_evaluation_import_error_fallback_and_update_elo_none_safe(self) -> None:
        """ImportError fallback must keep trigger/elo keys, and _update_elo must handle None estimated_elo."""
        daemon = TournamentDaemon(config=_minimal_config())
        with (
            patch.dict("sys.modules", {"app.training.game_gauntlet": None}),
            patch.object(
                daemon,
                "_run_basic_evaluation",
                new=AsyncMock(return_value={"model_path": "/m.pth", "board_type": "hex8", "num_players": 2, "success": True, "win_rates": {}, "games_played": 0}),
            ),
            patch.object(daemon, "_emit_evaluation_completed", new=AsyncMock()),
        ):
            res = await daemon._run_evaluation("/m.pth", "hex8", 2, trigger="training_completed")

        assert res["trigger"] == "training_completed"
        assert "elo" in res

        # _update_elo must not crash with TypeError when estimated_elo is None
        gauntlet_none_elo = SimpleNamespace(
            estimated_elo=None,
            opponent_results={"random": {"games": 10}},
        )
        mock_elo = MagicMock()
        with patch("app.training.elo_service.get_elo_service", return_value=mock_elo):
            await daemon._update_elo("/m.pth", "hex8", 2, gauntlet_none_elo)
        mock_elo.register_model.assert_called_once()


class TestEventHandlingStatsAndQueueHygiene:
    """Tests for event payload parsing, error tracking, queue lifecycle, and task deduplication."""

    def test_on_training_completed_accepts_dict_event_and_config_key(self) -> None:
        """Handler must accept raw dict events and 'config_key' (not just 'config')."""
        daemon = TournamentDaemon(config=_minimal_config())
        daemon._on_training_completed({
            "model_path": "/models/new.pth",
            "config_key": "square8_4p",
            "success": True,
        })

        assert daemon._evaluation_queue.qsize() == 1
        item = daemon._evaluation_queue.get_nowait()
        assert item["model_path"] == "/models/new.pth"
        assert item["board_type"] == "square8"
        assert item["num_players"] == 4

    @pytest.mark.asyncio
    async def test_ladder_tournament_records_failure_without_incrementing_completed(self) -> None:
        """Ladder tournament failures must persist to last_error/evaluations_failed, not discarded list."""
        daemon = TournamentDaemon(config=_minimal_config())
        with patch(
            "app.models.discovery.find_tournament_models",
            side_effect=RuntimeError("disk offline"),
        ):
            res = await daemon._run_ladder_tournament()

        assert res["success"] is False
        assert daemon._tournament_stats.evaluations_completed == 0
        assert daemon._tournament_stats.evaluations_failed == 1
        assert "disk offline" in (daemon._tournament_stats.last_error or "")

    @pytest.mark.asyncio
    async def test_run_cycle_calls_task_done_and_records_error_on_unsuccessful_eval(self) -> None:
        """_run_cycle must call queue.task_done() and not record success when evaluation fails."""
        daemon = TournamentDaemon(config=_minimal_config())
        daemon._evaluation_queue.put_nowait({
            "model_path": "/models/c.pth",
            "board_type": "hex8",
            "num_players": 2,
            "trigger": "test",
        })

        with patch.object(
            daemon,
            "_run_evaluation",
            new=AsyncMock(return_value={"success": False, "error": "timeout"}),
        ):
            await daemon._run_cycle()

        # queue.join() completes immediately only if task_done() was called
        await asyncio.wait_for(daemon._evaluation_queue.join(), timeout=0.5)
        assert daemon._stats.errors_count == 1
        assert daemon._stats.success_count == 0

    @pytest.mark.asyncio
    async def test_on_start_does_not_leak_duplicate_background_tasks(self) -> None:
        """Calling _on_start twice while tasks are alive must reuse existing tasks, not orphan them."""
        daemon = TournamentDaemon(
            config=_minimal_config(enable_periodic_ladder=True, ladder_interval_seconds=60.0)
        )
        daemon._running = True
        try:
            await daemon._on_start()
            first_task = daemon._periodic_task
            assert first_task is not None and not first_task.done()

            await daemon._on_start()
            assert daemon._periodic_task is first_task
        finally:
            daemon._running = False
            await daemon._on_stop()


class TestSelectorsSchedulersAndPrioritization:
    """Tests for TournamentTypeSelector, GenerationTournamentScheduler, OpponentDiversityMatrix, and stale/multi-harness logic."""

    def test_tournament_type_selector_isolation_partial_weights_zero_fallback_and_nan(self) -> None:
        """Selector must copy caller dict, avoid KeyError on partial weights, handle all-zero, and reject NaN."""
        caller_weights = {"baseline_gauntlet": 0.0}
        selector = TournamentTypeSelector(weights=caller_weights)

        # Must not raise KeyError on context keys absent from custom weights, nor ValueError on 0 total
        selected = selector.select_type({
            "untested_generation_pairs": 5,
            "models_lacking_harness_coverage": 3,
            "stale_model_count": 10,
            "calibration_needed": True,
        })
        assert selected == "baseline_gauntlet"

        # set_weight must not mutate caller_weights and must reject NaN
        selector.set_weight("baseline_gauntlet", 0.4)
        assert caller_weights["baseline_gauntlet"] == 0.0
        selector.set_weight("baseline_gauntlet", float("nan"))
        assert selector.get_weights()["baseline_gauntlet"] == pytest.approx(0.4)

    def test_generation_scheduler_skips_self_parent_and_handles_none_nan_negative(
        self, tmp_path: Path
    ) -> None:
        """Scheduler must ignore self-referential generations and compute finite non-negative priority."""
        model_file = tmp_path / "m.pth"
        model_file.write_bytes(b"weights")

        self_loop_gen = SimpleNamespace(
            generation_id=1,
            parent_generation=1,
            model_path=str(model_file),
            training_samples=1000,
            version=1,
        )
        tracker = MagicMock()
        tracker.get_all_generations.return_value = [self_loop_gen]
        tracker.get_tournaments_for_generation.return_value = []

        scheduler = GenerationTournamentScheduler(tracker)
        assert scheduler.get_untested_pairs() == []

        # Priority with None/NaN/negative fields must not crash or return NaN
        parent = SimpleNamespace(generation_id=None, version=None, training_samples=None)
        child_neg = SimpleNamespace(generation_id=None, version=None, training_samples=-50000)
        child_nan = SimpleNamespace(generation_id=2, version=None, training_samples=float("nan"))

        p_neg = scheduler.get_tournament_priority(parent, child_neg)
        p_nan = scheduler.get_tournament_priority(parent, child_nan)
        assert p_neg == pytest.approx(0.0)
        assert p_nan == pytest.approx(0.2)

    @pytest.mark.asyncio
    async def test_periodic_multi_harness_prioritizes_priority_configs_first(self) -> None:
        """Priority configs must be evaluated before non-priority configs even when >12 non-priority exist."""
        daemon = TournamentDaemon(
            config=_minimal_config(multi_harness_priority_configs=["hex8_2p"])
        )
        # Put 13 non-priority configs BEFORE the priority config in dict insertion order
        discovered = {(f"custom{i}", 2): Path(f"/m/custom{i}.pth") for i in range(13)}
        discovered[("hex8", 2)] = Path("/m/hex8_2p.pth")

        evaluated_order: list[str] = []

        async def fake_eval(model_path, board_type, num_players):
            evaluated_order.append(f"{board_type}_{num_players}p")
            return {"best_harness": "gumbel_mcts", "best_elo": 1600.0, "total_games": 10, "harness_results": {}}

        with (
            patch("app.models.discovery.find_tournament_models", return_value=discovered),
            patch.object(daemon, "_run_multi_harness_evaluation", side_effect=fake_eval),
            patch("app.coordination.tournament_daemon.safe_emit_event"),
        ):
            res = await daemon._run_periodic_multi_harness()

        assert res["success"] is True
        assert evaluated_order[0] == "hex8_2p"

    @pytest.mark.asyncio
    async def test_find_stale_models_handles_non_finite_timestamps_and_threshold(self) -> None:
        """Non-finite last_match_time (+inf/NaN) or NaN threshold must not hide genuinely stale models."""
        daemon = TournamentDaemon(config=_minimal_config(stale_evaluation_threshold_days=float("nan")))
        discovered = {("hex8", 2): Path("/models/canonical_hex8_2p.pth")}
        mock_elo_service = MagicMock()
        mock_elo_service.get_rating.return_value = SimpleNamespace(last_match_time=float("inf"))

        with (
            patch("app.models.discovery.find_tournament_models", return_value=discovered),
            patch("app.training.elo_service.get_elo_service", return_value=mock_elo_service),
        ):
            stale = await daemon._find_stale_models()

        assert len(stale) == 1
        assert stale[0]["config_key"] == "hex8_2p"
        assert stale[0]["days_stale"] >= 0.0

    @pytest.mark.asyncio
    async def test_emit_evaluation_completed_sanitizes_nan_and_invalid_config_key(self) -> None:
        """_emit_evaluation_completed must filter NaN elo/win_rates and not emit '_0p' config_key."""
        daemon = TournamentDaemon(config=_minimal_config())
        captured: dict = {}

        async def fake_publish(*, event_type, payload, source):
            captured.update(payload)

        with patch("app.coordination.event_router.publish", side_effect=fake_publish):
            await daemon._emit_evaluation_completed({
                "model_path": "/m.pth",
                "board_type": "",
                "num_players": 0,
                "success": True,
                "win_rates": {"random": 0.9, "heuristic": float("nan")},
                "elo": float("inf"),
                "games_played": 20,
            })

        assert captured["config_key"] != "_0p"
        assert captured["elo"] is None
        assert captured["win_rates"] == {"random": 0.9}

    def test_opponent_diversity_matrix_deduplicates_and_sanitizes_nan_difficulty(self) -> None:
        """Matrix must not emit duplicate (HEURISTIC, HEURISTIC, d=0.5/1.0) specs, and NaN difficulty must sanitize."""
        spec = OpponentSpec(
            model_type=ModelType.HEURISTIC,
            harness_type=HarnessType.HEURISTIC,
            difficulty=float("nan"),
        )
        assert "nan" not in spec.name.lower()
        assert 0.0 <= spec.difficulty <= 1.0

        matrix = OpponentDiversityMatrix()
        opponents = matrix.get_opponents_for_config("hex8", 2, diversity_level="comprehensive")
        keys = [
            (o.model_type, o.harness_type, o.difficulty, o.model_id)
            for o in opponents
        ]
        assert len(keys) == len(set(keys)), f"Duplicate opponent specs found: {keys}"
