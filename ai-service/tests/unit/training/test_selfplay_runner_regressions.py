"""Regression tests for SelfplayRunner and concrete selfplay runners."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.errors import NetworkRequiredError
from app.models import GameStatus
from app.training.pfsp_opponent_selector import PFSPOpponentSelector
from app.training.selfplay_config import EngineMode, SelfplayConfig
from app.training.selfplay_runner import (
    GameResult,
    GNNSelfplayRunner,
    GumbelMCTSSelfplayRunner,
    HeuristicSelfplayRunner,
    SelfplayRunner,
    run_selfplay,
)
from app.utils.program_version import program_version


class _StubRunner(SelfplayRunner):
    def __init__(self, config: SelfplayConfig, outcomes: list[int | None] | None = None):
        super().__init__(config)
        self._outcomes = outcomes or []
        self.run_indices: list[int] = []

    def setup(self) -> None:
        pass

    def run_game(self, game_idx: int) -> GameResult:
        self.run_indices.append(game_idx)
        winner = self._outcomes[game_idx] if game_idx < len(self._outcomes) else 1
        return GameResult(
            game_id=f"g-{game_idx}",
            winner=winner,
            num_moves=5,
            duration_ms=10.0,
        )


class TestSelfplayRunnerRegressions:
    def test_extra_games_requested_not_double_counted(self):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=2, record_db=None)
        runner = _StubRunner(cfg)
        runner._extra_games_requested = 3
        runner._emit_orchestrator_event = MagicMock()

        stats = runner.run()
        # 2 base + 3 extra = 5 total (NOT 2 + 3 + 3 = 8!)
        assert stats.games_completed == 5
        assert len(runner.run_indices) == 5

    def test_run_guards_non_positive_log_interval(self):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=2, record_db=None)
        cfg.log_interval = 0
        runner = _StubRunner(cfg)
        runner._emit_orchestrator_event = MagicMock()

        stats = runner.run()
        assert stats.games_completed == 2

    @pytest.mark.parametrize("num_players", [2, 4])
    @pytest.mark.parametrize("engine_mode", [EngineMode.HEURISTIC, EngineMode.GUMBEL_MCTS])
    def test_games_against_itself_are_not_rated(self, engine_mode, num_players):
        cfg = SelfplayConfig(
            board_type="square8", num_players=num_players, num_games=2, record_db=None, engine_mode=engine_mode
        )
        runner = _StubRunner(cfg, outcomes=[1, 2])
        runner._emit_orchestrator_event = MagicMock()
        elo_service = MagicMock()

        with patch("app.training.elo_service.get_elo_service", return_value=elo_service):
            stats = runner.run()

        assert stats.games_completed == 2
        elo_service.record_match.assert_not_called()

    def test_teardown_unsubscribes_all_quality_and_feedback_events(self):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=1, record_db=None)
        runner = _StubRunner(cfg)

        subscribed: list[tuple[object, object]] = []
        unsubscribed: list[tuple[object, object]] = []

        fake_router = MagicMock()
        fake_router.subscribe.side_effect = lambda et, fn: subscribed.append((et, fn))
        fake_router.unsubscribe.side_effect = lambda et, fn: unsubscribed.append((et, fn))

        def fake_subscribe(et, fn):
            subscribed.append((et, fn))

        def fake_unsubscribe(et, fn):
            unsubscribed.append((et, fn))

        with (
            patch("app.coordination.event_router.get_router", return_value=fake_router),
            patch("app.coordination.event_router.subscribe", side_effect=fake_subscribe),
            patch("app.coordination.event_router.unsubscribe", side_effect=fake_unsubscribe),
        ):
            runner._subscribe_to_quality_events()
            runner._subscribe_to_feedback_events()
            assert len(subscribed) >= 12
            runner.teardown()

        assert len(unsubscribed) == len(subscribed)

    def test_pfsp_records_player1_as_current_model_win_not_player0(self):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=1, record_db=None)
        runner = HeuristicSelfplayRunner(cfg)
        runner._get_pfsp_context = MagicMock(return_value=("cur_model", "opp_model"))
        runner.record_pfsp_result = MagicMock()

        fake_state = SimpleNamespace(
            game_status=GameStatus.COMPLETED,
            current_player=1,
            winner=1,
        )
        with patch("app.training.initial_state.create_initial_state", return_value=fake_state):
            runner.run_game(0)

        runner.record_pfsp_result.assert_called_once_with("cur_model", "opp_model", True, False)

    def test_only_a_loaded_opponent_is_named_and_counted(self):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=1, record_db=None)
        runner = HeuristicSelfplayRunner(cfg)
        runner._pfsp_enabled = True
        runner._pfsp_selector = PFSPOpponentSelector()
        runner._pfsp_selector.register_model("earlier", "square8_2p")

        fake_state = SimpleNamespace(
            game_status=GameStatus.COMPLETED,
            current_player=1,
            winner=1,
        )
        with patch("app.training.initial_state.create_initial_state", return_value=fake_state):
            result = runner.run_game(0)
            assert result.metadata["pfsp_opponent"] is None
            assert result.metadata["engine"] == "heuristic"
            assert not runner._pfsp_selector._matchups

            runner._loaded_opponents.add("earlier")
            result = runner.run_game(1)
            assert result.metadata["pfsp_opponent"] == "earlier"
            assert [r.total_games for r in runner._pfsp_selector._matchups.values()] == [1]

    def test_start_says_that_no_opponent_is_loaded(self, caplog):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=1, record_db=None)
        runner = _StubRunner(cfg)
        with (
            caplog.at_level("INFO", logger="app.training.selfplay_runner"),
            patch("app.training.pfsp_opponent_selector.wire_pfsp_events"),
            patch("app.training.pfsp_opponent_selector.bootstrap_pfsp_opponents"),
        ):
            runner._init_pfsp()
        assert caplog.text.count("No opponent network is loaded") == 1

    def test_gumbel_pfsp_records_player1_win_and_preserves_gpu_tree_on_reinit(self):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=1, record_db=None)
        runner = GumbelMCTSSelfplayRunner(cfg)
        runner._device = "cuda:0"
        runner._base_budget = 100
        runner._current_budget = 100
        runner._curriculum_difficulty = 2.0  # Triggers reinit to budget=200
        runner._get_pfsp_context = MagicMock(return_value=("cur_model", "opp_model"))
        runner.record_pfsp_result = MagicMock()

        created_mcts = []

        def fake_create_mcts(**kwargs):
            m = SimpleNamespace(_use_gpu_tree=False, budget=kwargs["simulation_budget"])
            created_mcts.append(m)
            return m

        fake_state = SimpleNamespace(
            game_status=GameStatus.COMPLETED,
            current_player=1,
            winner=1,
        )
        with (
            patch("app.ai.factory.create_mcts", side_effect=fake_create_mcts),
            patch("app.training.initial_state.create_initial_state", return_value=fake_state),
        ):
            runner.run_game(0)

        assert len(created_mcts) == 2
        assert all(m._use_gpu_tree is True for m in created_mcts)
        runner.record_pfsp_result.assert_called_once_with("cur_model", "opp_model", True, False)

    def test_heuristic_run_game_synthesizes_bookkeeping_move_when_ai_returns_none(self):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=1, record_db=None)
        runner = HeuristicSelfplayRunner(cfg)
        runner._get_pfsp_context = MagicMock(return_value=("cur", None))

        state0 = SimpleNamespace(game_status=GameStatus.ACTIVE, current_player=1, winner=None)
        state1 = SimpleNamespace(game_status=GameStatus.COMPLETED, current_player=2, winner=1)
        bookkeeping = SimpleNamespace(type="no_line_action")

        fake_engine = MagicMock()
        fake_engine.get_phase_requirement.return_value = SimpleNamespace(kind="no_line_action")
        fake_engine.synthesize_bookkeeping_move.return_value = bookkeeping
        fake_engine.apply_move.return_value = state1
        runner._engine = fake_engine

        ai1 = MagicMock()
        ai1.select_move.return_value = None
        runner._ais = {1: ai1, 2: MagicMock()}

        with patch("app.training.initial_state.create_initial_state", return_value=state0):
            res = runner.run_game(0)

        fake_engine.synthesize_bookkeeping_move.assert_called_once()
        fake_engine.apply_move.assert_called_once_with(state0, bookkeeping)
        assert res.winner == 1
        assert res.num_moves == 1

    def test_subclasses_abort_setup_when_process_limit_exceeded(self):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=1, record_db=None)
        h_runner = HeuristicSelfplayRunner(cfg)
        h_runner._check_process_limit = MagicMock(return_value=False)

        with patch("app.ai.factory.AIFactory.create") as mock_create:
            h_runner.setup()

        assert h_runner.running is False
        mock_create.assert_not_called()

        g_runner = GumbelMCTSSelfplayRunner(
            SelfplayConfig(board_type="square8", num_players=2, num_games=1, record_db=None)
        )
        g_runner._check_process_limit = MagicMock(return_value=False)
        with patch("app.ai.factory.create_mcts") as mock_mcts:
            g_runner.setup()

        assert g_runner.running is False
        mock_mcts.assert_not_called()

    def test_a_game_without_its_network_is_skipped(self):
        """It counts as failed, nobody plays in its place, and the next game starts."""
        runner = _StubRunner(SelfplayConfig(board_type="square8", num_players=3, num_games=3, record_db=None))
        play = runner.run_game

        def run_game(game_idx):
            result = play(game_idx)
            if game_idx == 0:
                raise NetworkRequiredError("no network")
            return result

        runner.run_game = run_game
        stats = runner.run()
        assert runner.run_indices == [0, 1, 2]
        assert (stats.games_completed, stats.games_failed) == (2, 1)

    def test_no_game_is_played_when_the_database_cannot_be_opened(self, tmp_path):
        """Otherwise the whole run is played and nothing of it is saved."""
        path = tmp_path / "games.db"
        path.write_bytes(b"not a database, but long enough to be read as a broken one" * 20)
        runner = _StubRunner(SelfplayConfig(board_type="square8", num_players=2, num_games=2, record_db=str(path)))
        runner.setup = runner._open_database
        runner._register_database_immediately = MagicMock()

        with pytest.raises((OSError, sqlite3.Error)):
            runner.run()

        assert runner.run_indices == []
        runner._register_database_immediately.assert_not_called()

    def test_a_game_that_is_not_saved_counts_as_failed(self, tmp_path):
        """It is reported as lost, not as completed, and the next game starts."""
        runner = _StubRunner(
            SelfplayConfig(board_type="square8", num_players=2, num_games=2, record_db=str(tmp_path / "games.db"))
        )
        runner._db = MagicMock()
        runner._db.store_game.side_effect = [sqlite3.OperationalError("disk is full"), None]
        runner._register_game_location = MagicMock()
        runner._emit_game_complete = MagicMock()
        runner._emit_orchestrator_event = MagicMock()
        play = runner.run_game

        def run_game(game_idx):
            result = play(game_idx)
            result.initial_state = result.final_state = SimpleNamespace()
            result.move_objects = [SimpleNamespace()]
            return result

        runner.run_game = run_game
        with patch("app.coordination.event_router.safe_emit_event") as emit:
            stats = runner.run()

        assert (stats.games_completed, stats.games_failed) == (1, 1)
        assert [c.args[0].game_id for c in runner._emit_game_complete.call_args_list] == ["g-1"]
        emit.assert_called_once()
        assert emit.call_args.args[0] == "GAME_SAVE_FAILED"
        assert emit.call_args.args[1]["game_id"] == "g-0"

    def test_register_game_location_passes_engine_mode_value(self):
        cfg = SelfplayConfig(
            board_type="square8",
            num_players=2,
            num_games=1,
            engine_mode=EngineMode.HEURISTIC,
            record_db="/tmp/test.db",
        )
        runner = _StubRunner(cfg)
        fake_manifest = MagicMock()
        fake_manifest.node_id = "node-1"

        with patch(
            "app.distributed.cluster_manifest.get_cluster_manifest",
            return_value=fake_manifest,
        ):
            runner._register_game_location("game-42", Path("/tmp/test.db"))

        fake_manifest.register_game.assert_called_once()
        assert fake_manifest.register_game.call_args.kwargs["engine_mode"] == EngineMode.HEURISTIC.value

    def test_a_stored_game_names_the_version_that_made_it(self, tmp_path):
        runner = _StubRunner(SelfplayConfig(board_type="square8", num_players=2, record_db=str(tmp_path / "games.db")))
        runner._db = MagicMock()
        runner._register_game_location = MagicMock()
        result = runner.run_game(0)
        result.metadata = {"engine": "made-up"}
        result.initial_state = result.final_state = SimpleNamespace()
        result.move_objects = [SimpleNamespace()]
        runner._save_game_to_db(result)
        stored = runner._db.store_game.call_args.kwargs["metadata"]
        assert stored == {"engine": "made-up", **program_version()}

    def test_nan_and_negative_feedback_events_do_not_corrupt_rate_or_temperature(self):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=10, record_db=None)
        runner = _StubRunner(cfg)

        handlers: dict[object, object] = {}
        fake_router = MagicMock()
        fake_router.subscribe.side_effect = lambda et, fn: handlers.__setitem__(et, fn)

        with (
            patch("app.coordination.event_router.get_router", return_value=fake_router),
            patch(
                "app.coordination.event_router.subscribe",
                side_effect=lambda et, fn: handlers.__setitem__(et, fn),
            ),
        ):
            runner._subscribe_to_quality_events()
            runner._subscribe_to_feedback_events()

        from app.coordination.event_router import DataEventType

        # Send NaN/negative values via feedback events
        handlers[DataEventType.HYPERPARAMETER_UPDATED]({
            "config_key": "square8_2p",
            "parameter": "temperature_scale",
            "new_value": float("nan"),
        })
        handlers[DataEventType.SELFPLAY_RATE_CHANGED]({
            "config": "square8_2p",
            "new_rate": float("nan"),
        })
        handlers[DataEventType.QUALITY_PENALTY_APPLIED]({
            "config_key": "square8_2p",
            "rate_multiplier": -5.0,
        })
        handlers[DataEventType.ADAPTIVE_PARAMS_CHANGED]({
            "config_key": "square8_2p",
            "temperature_multiplier": -1.0,
            "search_budget_multiplier": float("inf"),
        })
        # Also verify quality warning matches config_key format
        handlers[DataEventType.LOW_QUALITY_DATA_WARNING]({
            "config_key": "square8_2p",
            "quality_score": 0.3,
            "severity": "critical",
        })

        temp = runner.get_temperature(0)
        assert math.isfinite(temp) and temp >= 0.0
        assert math.isfinite(runner._gauntlet_rate_multiplier) and runner._gauntlet_rate_multiplier > 0
        assert math.isfinite(runner._quality_penalty_rate) and runner._quality_penalty_rate >= 0
        assert runner._quality_paused is True

    def test_apply_selfplay_rate_adjustment_guards_nan_and_min_one_game(self):
        cfg = SelfplayConfig(board_type="square8", num_players=2, num_games=10, record_db=None)
        runner = _StubRunner(cfg)

        fake_acc = MagicMock()
        fake_acc.get_selfplay_rate_recommendation.return_value = float("nan")
        with patch("app.training.feedback_accelerator.get_feedback_accelerator", return_value=fake_acc):
            runner._apply_selfplay_rate_adjustment()
        assert runner.config.num_games == 10

        fake_acc.get_selfplay_rate_recommendation.return_value = 0.01
        with patch("app.training.feedback_accelerator.get_feedback_accelerator", return_value=fake_acc):
            runner._apply_selfplay_rate_adjustment()
        assert runner.config.num_games == 1

    def test_gnn_runner_uses_config_max_moves_and_player1_pfsp(self):
        cfg = SelfplayConfig(
            board_type="square8",
            num_players=2,
            num_games=1,
            max_moves=2,
            allow_early_cutoff=True,
            record_db=None,
        )
        runner = GNNSelfplayRunner(cfg, model_tier="gnn")
        runner._temperature = 0.0  # Previously caused division by zero
        runner._get_pfsp_context = MagicMock(return_value=("cur", "opp"))
        runner.record_pfsp_result = MagicMock()

        import torch

        dummy_param = torch.nn.Parameter(torch.zeros(1))
        fake_model = MagicMock()
        fake_model.parameters.return_value = iter([dummy_param])
        fake_model.return_value = (torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0]]))
        runner._model = fake_model

        state_active = SimpleNamespace(
            game_status=GameStatus.ACTIVE,
            current_phase=SimpleNamespace(),
            current_player=1,
            winner=1,
            board=SimpleNamespace(grid_size=8),
        )
        fake_move = SimpleNamespace(id="m1")
        with (
            patch("app.training.initial_state.create_initial_state", return_value=state_active),
            patch("app.game_engine.GameEngine.get_valid_moves", return_value=[fake_move]),
            patch("app.game_engine.GameEngine.apply_move", return_value=state_active),
            patch(
                "app.ai.neural_net.graph_encoding.board_to_graph",
                return_value=(torch.zeros(4, 2), torch.zeros(2, 0, dtype=torch.long), None),
            ),
        ):
            res = runner.run_game(0)

        assert res.num_moves == 2
        runner.record_pfsp_result.assert_called_once_with("cur", "opp", True, False)

    def test_run_selfplay_resolves_case_and_canonical_engine_aliases(self):
        with patch.object(HeuristicSelfplayRunner, "run", return_value=MagicMock(games_completed=1)) as mock_run:
            stats = run_selfplay(board_type="square8", num_players=2, num_games=1, engine=" HEURISTIC-ONLY ")
        assert stats.games_completed == 1
        mock_run.assert_called_once()
