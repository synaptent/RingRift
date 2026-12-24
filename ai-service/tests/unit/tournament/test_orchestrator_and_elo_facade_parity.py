"""Regression tests for app.tournament.orchestrator and app.tournament.elo_facade.

Covers:
- TournamentOrchestrator init/method input validation and no vacuous empty-baseline pass
- _compute_confidence clamping on negative games and NaN elo_delta
- get_leaderboard top_n validation, NaN elo ordering, and None games_played safety
- run_evaluation handling of None/NaN ratings and coroutine cleanup on event failure
- EloServiceFacade.record_match_and_update length/duplicate/NaN validation and None rating safety
- LegacyEloRating negative games_played win_rate safety
- compute_training_allocation temperature validation and NaN avg_elo filtering
- get_architecture_rankings and get_harness_rankings NaN/None safety
- register_nnue_participant / register_nnue_mp_participant canonical board_type normalization
- Thread-safe get_elo_facade singleton initialization
"""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from app.tournament.elo_facade import (
    ArchitecturePerformance,
    EloServiceFacade,
    LegacyEloRating,
    compute_training_allocation,
    get_architecture_rankings,
    get_elo_facade,
    get_harness_rankings,
    register_nnue_mp_participant,
    register_nnue_participant,
    reset_elo_facade,
)
from app.tournament.orchestrator import (
    EvaluationResult,
    TournamentOrchestrator,
    TournamentSummary,
    run_quick_evaluation,
)

# =============================================================================
# app.tournament.orchestrator Regression Tests
# =============================================================================


class TestTournamentOrchestratorParity:
    """Parity and correctness regressions for app.tournament.orchestrator."""

    def test_orchestrator_validates_init_params(self) -> None:
        """TournamentOrchestrator must reject invalid board_type, num_players, max_workers."""
        with pytest.raises(ValueError, match="board_type"):
            TournamentOrchestrator(board_type="   ")
        with pytest.raises(ValueError, match="num_players"):
            TournamentOrchestrator(num_players=1)
        with pytest.raises(ValueError, match="num_players"):
            TournamentOrchestrator(num_players=True)
        with pytest.raises(ValueError, match="max_workers"):
            TournamentOrchestrator(max_workers=0)

    def test_run_round_robin_and_evaluation_validate_inputs_and_no_vacuous_pass(self) -> None:
        """Round-robin/evaluation must validate inputs and never vacuously pass empty baselines."""
        orch = TournamentOrchestrator(record_metrics=False)
        orch._runner = MagicMock()

        with pytest.raises(ValueError, match="2"):
            orch.run_round_robin(["only_one"])
        with pytest.raises(ValueError, match="uplicate"):
            orch.run_round_robin(["a", "a"])
        with pytest.raises(ValueError, match="games_per_pairing"):
            orch.run_round_robin(["a", "b"], games_per_pairing=0)

        with pytest.raises(ValueError, match="baseline_models"):
            orch.run_evaluation("cand", [])
        with pytest.raises(ValueError, match="candidate"):
            orch.run_evaluation("cand", ["cand"])
        with pytest.raises(ValueError, match="elo_threshold"):
            orch.run_evaluation("cand", ["base"], elo_threshold=float("nan"))

        with patch("app.tournament.orchestrator.TournamentOrchestrator") as mock_cls:
            mock_cls.return_value.run_evaluation.return_value = (MagicMock(), [])
            passed, avg_delta = run_quick_evaluation("cand", baselines=["base"])
            assert passed is False
            assert avg_delta == 0.0

    def test_compute_confidence_clamps_negative_games_and_handles_nan_delta(self) -> None:
        """_compute_confidence must clamp negative games to 0 and never return >0 for NaN delta."""
        orch = TournamentOrchestrator()
        assert orch._compute_confidence(-50, 0.0) == 0.0
        assert orch._compute_confidence(50, float("nan")) == 0.0
        assert orch._compute_confidence(50, float("inf")) == 0.0

    def test_get_leaderboard_validates_top_n_and_handles_nan_elo_and_none_games(self) -> None:
        """get_leaderboard validates top_n, ranks NaN elo last, and coerces None games_played."""
        orch = TournamentOrchestrator()
        mock_db = MagicMock()
        mock_db.get_ratings_for_config.return_value = [
            SimpleNamespace(agent_id="nan_agent", elo=float("nan"), uncertainty=50.0, games_played=10),
            SimpleNamespace(agent_id="top_agent", elo=1700.0, uncertainty=40.0, games_played=100),
            SimpleNamespace(agent_id="mid_agent", elo=1500.0, uncertainty=45.0, games_played=50),
        ]
        orch._elo_db = mock_db
        with patch.object(TournamentOrchestrator, "elo_service", new_callable=PropertyMock, return_value=None):
            with pytest.raises(ValueError, match="top_n"):
                orch.get_leaderboard(top_n=-1)
            lb = orch.get_leaderboard(top_n=2)
            assert [row["agent_id"] for row in lb] == ["top_agent", "mid_agent"]

        mock_svc = MagicMock()
        mock_svc.CONFIDENCE_GAMES = 30
        mock_svc.get_leaderboard.return_value = [
            SimpleNamespace(participant_id="p1", rating=1600.0, games_played=None),
        ]
        with patch.object(TournamentOrchestrator, "elo_service", new_callable=PropertyMock, return_value=mock_svc):
            lb_svc = orch.get_leaderboard(top_n=5)
            assert len(lb_svc) == 1
            assert lb_svc[0]["games_played"] == 0
            assert lb_svc[0]["uncertainty"] == 1.0

    def test_run_evaluation_handles_none_or_nan_ratings_safely(self) -> None:
        """None or NaN ratings in tournament results must not crash run_evaluation."""
        orch = TournamentOrchestrator(record_metrics=False)
        mock_runner = MagicMock()
        mock_runner.run_tournament.return_value = MagicMock(
            match_results=[MagicMock() for _ in range(10)],
            final_ratings={"cand": None, "base": 1500.0},
            agent_stats={"cand": {"win_rate": None}, "base": {"win_rate": 0.5}},
            compute_stats=MagicMock(),
        )
        orch._runner = mock_runner

        _, eval_results = orch.run_evaluation("cand", ["base"], games_per_pairing=10)
        assert len(eval_results) == 1
        assert eval_results[0].passed is False
        assert math.isfinite(eval_results[0].confidence)

    def test_emit_evaluation_events_closes_coroutine_when_create_task_fails(self) -> None:
        """If loop.create_task fails, the created emit_elo_updated coroutine must be closed."""
        orch = TournamentOrchestrator(record_metrics=False)
        coro_closed = False

        async def _fake_emit(**_kwargs: object) -> None:
            return None

        def _make_tracked_coro(**kwargs: object) -> object:
            coro = _fake_emit(**kwargs)

            class _TrackedCoro:
                def close(self) -> None:
                    nonlocal coro_closed
                    coro_closed = True
                    coro.close()

            return _TrackedCoro()

        fake_loop = MagicMock()
        fake_loop.create_task.side_effect = RuntimeError("loop closing")
        summary = MagicMock(spec=TournamentSummary)
        summary.final_ratings = {"cand": 1600.0}
        results = [
            EvaluationResult(
                candidate_id="cand",
                baseline_id="base",
                elo_delta=50.0,
                win_rate=0.6,
                games_played=20,
                passed=True,
            )
        ]

        with (
            patch("app.tournament.orchestrator.HAS_EVENT_BUS", True),
            patch("app.tournament.orchestrator.emit_elo_updated", side_effect=_make_tracked_coro),
            patch("app.tournament.orchestrator.asyncio.get_running_loop", return_value=fake_loop),
        ):
            orch._emit_evaluation_events("cand", results, summary)

        assert coro_closed is True


# =============================================================================
# app.tournament.elo_facade Regression Tests
# =============================================================================


class TestEloFacadeParity:
    """Parity and correctness regressions for app.tournament.elo_facade."""

    def test_record_match_and_update_validates_lengths_duplicates_and_nan_rankings(self) -> None:
        """record_match_and_update must reject mismatched lengths, duplicate IDs, and NaN/bool ranks."""
        mock_svc = MagicMock()
        with patch("app.tournament.elo_facade.get_elo_service", return_value=mock_svc):
            facade = EloServiceFacade()

        with pytest.raises(ValueError, match="length"):
            facade.record_match_and_update(
                participant_ids=["a", "b", "c"],
                rankings=[0, 1],
                board_type="square8",
                num_players=3,
                tournament_id="t1",
            )
        with pytest.raises(ValueError, match="uplicate"):
            facade.record_match_and_update(
                participant_ids=["a", "a"],
                rankings=[0, 1],
                board_type="square8",
                num_players=2,
                tournament_id="t1",
            )
        with pytest.raises(ValueError, match="rank"):
            facade.record_match_and_update(
                participant_ids=["a", "b"],
                rankings=[float("nan"), 1],  # type: ignore[list-item]
                board_type="square8",
                num_players=2,
                tournament_id="t1",
            )
        mock_svc.record_match.assert_not_called()

    def test_get_rating_and_record_match_handle_none_service_rating(self) -> None:
        """None returned by service.get_rating must degrade to default rating instead of crashing."""
        mock_svc = MagicMock()
        mock_svc.get_rating.return_value = None
        mock_svc.record_match.return_value = SimpleNamespace(match_id=42)
        with patch("app.tournament.elo_facade.get_elo_service", return_value=mock_svc):
            facade = EloServiceFacade()

        rating = facade.get_rating("missing", "square8", 2)
        assert rating.rating == 1500.0
        assert rating.games_played == 0

        match_id, new_ratings = facade.record_match_and_update(
            participant_ids=["a", "b"],
            rankings=[0, 1],
            board_type="square8",
            num_players=2,
            tournament_id="t1",
        )
        assert match_id == 42
        assert new_ratings == {"a": 1500.0, "b": 1500.0}

    def test_legacy_elo_rating_win_rate_handles_negative_games_played(self) -> None:
        """LegacyEloRating.win_rate must return 0.0 when games_played <= 0."""
        r = LegacyEloRating(
            participant_id="a",
            board_type="square8",
            num_players=2,
            games_played=-5,
            wins=2,
        )
        assert r.win_rate == 0.0

    def test_compute_training_allocation_validates_temperature_and_ignores_nan_elo(self) -> None:
        """compute_training_allocation must reject non-positive/NaN temp and filter NaN avg_elo."""
        sample_rankings = [
            ArchitecturePerformance("nn_nan", float("nan"), float("nan"), float("nan"), 100, 1, 2, "gumbel", 0.0),
            ArchitecturePerformance("nn_v5", 1800.0, 1850.0, 1750.0, 100, 2, 2, "gumbel", 10.0),
            ArchitecturePerformance("nn_v4", 1600.0, 1650.0, 1550.0, 100, 2, 2, "mcts", 10.0),
        ]
        with patch("app.tournament.elo_facade.get_architecture_rankings", return_value=sample_rankings):
            with pytest.raises(ValueError, match="temperature"):
                compute_training_allocation(temperature=0.0)
            with pytest.raises(ValueError, match="temperature"):
                compute_training_allocation(temperature=-0.5)
            with pytest.raises(ValueError, match="temperature"):
                compute_training_allocation(temperature=float("nan"))

            alloc = compute_training_allocation(temperature=0.5)

        assert set(alloc.keys()) == {"nn_v5", "nn_v4"}
        assert alloc["nn_v5"] > alloc["nn_v4"] > 0.0
        assert sum(alloc.values()) == pytest.approx(1.0, abs=1e-9)

    def test_get_architecture_rankings_skips_nan_ratings_and_none_games(self) -> None:
        """NaN rating or None games_played in leaderboard must not crash get_architecture_rankings."""
        mock_svc = MagicMock()
        mock_svc.get_leaderboard.return_value = [
            SimpleNamespace(participant_id="ringrift_v5_sq8_2p:gumbel_mcts:c1", rating=float("nan"), games_played=50),
            SimpleNamespace(participant_id="ringrift_v5_sq8_2p:mcts:c1", rating=1700.0, games_played=None),
            SimpleNamespace(participant_id="ringrift_v5_sq8_2p:descent:c1", rating=1800.0, games_played=40),
        ]
        with (
            patch("app.tournament.elo_facade.HAS_ELO_SERVICE", True),
            patch("app.tournament.elo_facade.get_elo_service", return_value=mock_svc),
            patch(
                "app.training.composite_participant.extract_model_type",
                return_value=SimpleNamespace(value="nn_v5"),
            ),
        ):
            rankings = get_architecture_rankings(board_type="square8", num_players=2, min_games=10)

        assert len(rankings) == 1
        assert rankings[0].model_type == "nn_v5"
        assert rankings[0].avg_elo == pytest.approx(1800.0)
        assert rankings[0].best_harness == "descent"

    def test_get_harness_rankings_skips_none_or_nan_ratings(self) -> None:
        """get_harness_rankings must skip None or NaN ratings and sort finite entries descending."""
        mock_svc = MagicMock()

        def _fake_get_rating(pid: str, _bt: str, _np: int) -> object:
            if ":gumbel_mcts:" in pid:
                return SimpleNamespace(rating=float("nan"), games_played=20)
            if ":mcts:" in pid:
                return None
            return SimpleNamespace(rating=1650.0, games_played=30)

        mock_svc.get_rating.side_effect = _fake_get_rating
        variants = [
            "model_v5:gumbel_mcts:c1",
            "model_v5:mcts:c1",
            "model_v5:descent:c1",
        ]
        with (
            patch("app.tournament.elo_facade.HAS_ELO_SERVICE", True),
            patch("app.tournament.elo_facade.get_elo_service", return_value=mock_svc),
            patch(
                "app.training.composite_participant.get_all_harness_variants",
                return_value=variants,
            ),
            patch(
                "app.training.composite_participant.parse_composite_participant_id",
                side_effect=lambda p: tuple(p.split(":")),
            ),
        ):
            rankings = get_harness_rankings("model_v5", "square8", 2)

        assert rankings == [("descent", 1650.0, 30)]

    def test_register_nnue_participants_canonicalize_short_board_names(self) -> None:
        """Short board aliases like sq8_2p / sq19_2p / hex_4p must map to canonical board types."""
        mock_svc = MagicMock()
        with (
            patch("app.tournament.elo_facade.HAS_ELO_SERVICE", True),
            patch("app.tournament.elo_facade.get_elo_service", return_value=mock_svc),
        ):
            register_nnue_participant("v1", "sq8_2p", ai_type="minimax")
            register_nnue_participant("v1", "sq19_2p", ai_type="minimax")
            register_nnue_mp_participant("v1", "hex_4p", ai_type="maxn")

        calls = [c.kwargs for c in mock_svc.register_model.call_args_list]
        assert calls[0]["board_type"] == "square8"
        assert calls[0]["num_players"] == 2
        assert calls[1]["board_type"] == "square19"
        assert calls[1]["num_players"] == 2
        assert calls[2]["board_type"] == "hexagonal"
        assert calls[2]["num_players"] == 4

    def test_get_elo_facade_singleton_is_thread_safe(self) -> None:
        """Concurrent get_elo_facade calls must construct only a single facade instance."""
        reset_elo_facade()
        init_count = 0
        barrier = threading.Barrier(4)

        def _slow_get_service() -> MagicMock:
            nonlocal init_count
            init_count += 1
            time.sleep(0.02)
            return MagicMock()

        results: list[EloServiceFacade] = []
        with patch("app.tournament.elo_facade.get_elo_service", side_effect=_slow_get_service):
            def _worker() -> None:
                barrier.wait()
                results.append(get_elo_facade())

            threads = [threading.Thread(target=_worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        reset_elo_facade()
        assert init_count == 1
        assert len({id(r) for r in results}) == 1
