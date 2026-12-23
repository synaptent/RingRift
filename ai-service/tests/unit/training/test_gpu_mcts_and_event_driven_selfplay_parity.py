"""Regression tests for gpu_mcts_selfplay.py and event_driven_selfplay.py parity/correctness."""

from __future__ import annotations

import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.models import BoardType, GameStatus
from app.training.event_driven_selfplay import EventDrivenSelfplay, SelfplayStats
from app.training.gpu_mcts_selfplay import (
    GameRecord,
    GPUMCTSSelfplayConfig,
    GPUMCTSSelfplayRunner,
    SelfplaySample,
)

# =============================================================================
# gpu_mcts_selfplay.py Regression Tests
# =============================================================================


class TestGPUMCTSSelfplayParity:
    """Parity and correctness regressions for app.training.gpu_mcts_selfplay."""

    def test_gpu_mcts_runner_init_handles_none_device_on_cuda(self) -> None:
        """GPUMCTSSelfplayRunner must not crash with AttributeError when device=None on CUDA."""
        none_device: Any = None
        cfg = GPUMCTSSelfplayConfig(device=none_device)
        with patch("torch.cuda.is_available", return_value=True):
            runner = GPUMCTSSelfplayRunner(cfg)
        assert str(runner.device) == "cuda:0"

    def test_gpu_mcts_run_constructs_valid_game_result_with_game_id_and_no_infinite_loop(
        self,
    ) -> None:
        """run() must pass game_id to GameResult and exit cleanly on empty batch."""
        cfg: Any = GPUMCTSSelfplayConfig(board_type="hex8", num_players=2, batch_size=2, device="cpu")
        cfg.num_games = 2
        runner = GPUMCTSSelfplayRunner(cfg)

        sample = SelfplaySample(
            features=np.zeros((2, 3, 3), dtype=np.float32),
            globals_vec=np.zeros((4,), dtype=np.float32),
            policy_indices=np.array([0], dtype=np.int64),
            policy_values=np.array([1.0], dtype=np.float32),
            value=1.0,
            player=1,
            move_number=0,
            game_id="g_001",
        )
        completed_record = GameRecord(
            game_id="g_001",
            samples=[sample],
            winner=1,
            total_moves=5,
            termination_reason="normal",
        )

        with patch.object(runner, "run_batch", side_effect=[[completed_record], []]):
            stats = runner.run()

        assert stats.games_completed == 1
        assert stats.total_moves == 5
        assert stats.total_samples == 1

    def test_gpu_mcts_run_batch_zero_games_move_limit_not_overwriting_normal_and_none_move(
        self,
    ) -> None:
        """num_games=0 returns []; COMPLETED on final move stays 'normal'; move=None exits cleanly."""
        cfg = GPUMCTSSelfplayConfig(
            board_type="hex8",
            num_players=2,
            batch_size=4,
            max_moves_per_game=1,
            device="cpu",
        )
        runner = GPUMCTSSelfplayRunner(cfg)
        runner._mcts = MagicMock()
        runner._encoder = None
        runner._engine = MagicMock()
        runner._board_type = BoardType.HEX8
        runner._board_size = 9
        runner._sample_every = 1
        runner._history_length = 1
        runner._max_moves_per_game = 1

        # 1. num_games=0 must return [] (not batch_size=4), negative must raise ValueError
        assert runner.run_batch(num_games=0) == []
        with pytest.raises(ValueError, match="num_games"):
            runner.run_batch(num_games=-1)

        # 2. Game 0 completes on move 1 (== max_moves_per_game) -> must stay "normal"
        #    Game 1 receives move=None -> must terminate with "no_valid_moves" (no apply_move!)
        active_state = SimpleNamespace(game_status=GameStatus.ACTIVE, current_player=1, winner=None)
        p1 = SimpleNamespace(player_number=1, territory_spaces=5, eliminated_rings=0)
        p2 = SimpleNamespace(player_number=2, territory_spaces=2, eliminated_rings=1)
        done_state = SimpleNamespace(
            game_status=GameStatus.COMPLETED,
            current_player=2,
            winner=1,
            players=[p1, p2],
        )

        runner._mcts.search_batch.return_value = (["move_1", None], [{}, {}])
        runner._engine.apply_move.return_value = done_state

        with patch(
            "app.training.initial_state.create_initial_state",
            side_effect=[active_state, active_state],
        ):
            games = runner.run_batch(num_games=2)

        assert len(games) == 2
        assert games[0].termination_reason == "normal"
        assert games[0].winner == 1
        assert games[1].termination_reason == "no_valid_moves"
        runner._engine.apply_move.assert_called_once_with(active_state, "move_1")

    def test_gpu_mcts_assign_values_completed_draw_assigns_zero_not_out_of_range(self) -> None:
        """COMPLETED game with winner=None (draw) must assign value 0.0, not -1.0 / -3.0."""
        runner = GPUMCTSSelfplayRunner(GPUMCTSSelfplayConfig(device="cpu"))
        s1 = SelfplaySample(
            features=np.zeros((1,), dtype=np.float32),
            globals_vec=np.zeros((1,), dtype=np.float32),
            policy_indices=np.array([0], dtype=np.int64),
            policy_values=np.array([1.0], dtype=np.float32),
            value=0.5,
            player=1,
            move_number=0,
            game_id="draw_1",
        )
        s2 = SelfplaySample(
            features=np.zeros((1,), dtype=np.float32),
            globals_vec=np.zeros((1,), dtype=np.float32),
            policy_indices=np.array([0], dtype=np.int64),
            policy_values=np.array([1.0], dtype=np.float32),
            value=0.5,
            player=2,
            move_number=1,
            game_id="draw_1",
        )
        game = GameRecord(game_id="draw_1", samples=[s1, s2])
        p1 = SimpleNamespace(player_number=1, territory_spaces=5, eliminated_rings=0)
        p2 = SimpleNamespace(player_number=2, territory_spaces=3, eliminated_rings=1)
        final_state = SimpleNamespace(
            game_status=GameStatus.COMPLETED,
            winner=None,
            players=[p1, p2],
        )

        runner._assign_values(game, final_state)
        assert s1.value == 0.0
        assert s2.value == 0.0

    def test_gpu_mcts_create_sample_filters_non_finite_policy_and_normalizes(self) -> None:
        """_create_sample must drop NaN/Inf probs and normalize remaining policy_values to 1.0."""
        runner = GPUMCTSSelfplayRunner(GPUMCTSSelfplayConfig(device="cpu", history_length=1))
        runner._history_length = 1
        runner._encoder = MagicMock()
        runner._encoder.encode_state.return_value = (
            np.zeros((2, 3, 3), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
        )
        runner._engine = MagicMock()
        m1, m2, m3 = MagicMock(), MagicMock(), MagicMock()
        runner._engine.get_valid_moves.return_value = [m1, m2, m3]

        state = SimpleNamespace(current_player=1, board=MagicMock())
        move_ids = {m1: 10, m2: 20, m3: 30}
        with (
            patch.object(runner, "_move_to_key", side_effect=["k1", "k2", "k3"]),
            patch(
                "app.ai.neural_net.encode_move_for_board",
                side_effect=lambda move, _board: move_ids[move],
            ),
        ):
            sample = runner._create_sample(
                state=state,
                policy_dict={"k1": 0.2, "k2": float("nan"), "k3": 0.3, "k_inf": float("inf")},
                state_history=[],
                game_id="g1",
                move_number=0,
            )

        assert sample is not None
        assert np.all(np.isfinite(sample.policy_values))
        assert sample.policy_indices.tolist() == [10, 30]
        assert float(sample.policy_values.sum()) == pytest.approx(1.0)
        assert sample.policy_values.tolist() == pytest.approx([0.4, 0.6])

    def test_gpu_mcts_export_to_npz_without_init_components_and_atomic_write(
        self, tmp_path: Path
    ) -> None:
        """export_to_npz must work before _init_components() and write atomically."""
        cfg = GPUMCTSSelfplayConfig(board_type="hex8", num_players=2, device="cpu")
        runner = GPUMCTSSelfplayRunner(cfg)  # Intentionally do NOT call _init_components()!

        sample = SelfplaySample(
            features=np.zeros((4, 9, 9), dtype=np.float32),
            globals_vec=np.zeros((8,), dtype=np.float32),
            policy_indices=np.array([1, 2], dtype=np.int64),
            policy_values=np.array([0.7, 0.3], dtype=np.float32),
            value=1.0,
            player=1,
            move_number=0,
            game_id="g1",
        )
        games = [GameRecord(game_id="g1", samples=[sample], winner=1, total_moves=1)]

        out_path = tmp_path / "export.npz"
        count = runner.export_to_npz(str(out_path), games)
        assert count == 1
        assert out_path.exists()
        assert not list(tmp_path.glob("*.tmp*"))

        # Verify mid-save failure preserves existing NPZ atomically
        with (
            patch("numpy.savez_compressed", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            runner.export_to_npz(str(out_path), games)
        assert out_path.exists()
        assert not list(tmp_path.glob("*.tmp*"))

    def test_gpu_mcts_run_batch_zero_elapsed_does_not_zero_divide(self) -> None:
        """run_batch must not raise ZeroDivisionError when elapsed wall time is 0.0."""
        cfg = GPUMCTSSelfplayConfig(board_type="hex8", num_players=2, batch_size=1, device="cpu")
        runner = GPUMCTSSelfplayRunner(cfg)
        runner._mcts = MagicMock()
        runner._mcts.search_batch.side_effect = RuntimeError("fail immediately")
        runner._encoder = None
        runner._engine = MagicMock()
        runner._board_type = BoardType.HEX8
        runner._board_size = 9
        runner._sample_every = 1
        runner._history_length = 1
        runner._max_moves_per_game = 5

        active_state = SimpleNamespace(game_status=GameStatus.ACTIVE, current_player=1, winner=None)
        with (
            patch("app.training.gpu_mcts_selfplay.time.time", return_value=1000.0),
            patch("app.training.initial_state.create_initial_state", return_value=active_state),
        ):
            games = runner.run_batch(num_games=1)

        assert len(games) == 1


# =============================================================================
# event_driven_selfplay.py Regression Tests
# =============================================================================


class TestEventDrivenSelfplayParity:
    """Parity and correctness regressions for app.training.event_driven_selfplay."""

    @pytest.mark.asyncio
    async def test_event_driven_apply_model_update_works_in_gpu_mcts_mode(
        self, tmp_path: Path
    ) -> None:
        """Hot-reload in use_gpu_mcts=True mode must update _neural_net without crashing."""
        manager = EventDrivenSelfplay(
            board_type="square8",
            num_players=2,
            output_dir=tmp_path,
            use_gpu_mcts=True,
        )
        manager._multi_tree_mcts = MagicMock()
        assert manager._batched_mcts is None

        model_path = tmp_path / "gpu_model_v2.pth"
        model_path.touch()
        manager._pending_model_path = model_path
        manager._model_update_pending = True

        cb = MagicMock()
        manager.on_model_update(cb)
        new_nn = MagicMock()

        with patch.object(
            manager, "_load_neural_net", new_callable=AsyncMock, return_value=new_nn
        ):
            await manager._apply_model_update()

        assert manager._neural_net is new_nn
        assert manager._current_model_path == model_path
        assert manager._stats.model_reloads == 1
        cb.assert_called_once_with(model_path)

    @pytest.mark.asyncio
    async def test_event_driven_apply_model_update_preserves_concurrent_promotion(
        self, tmp_path: Path
    ) -> None:
        """A promotion event arriving during await _load_neural_net must not be dropped."""
        manager = EventDrivenSelfplay(
            board_type="square8",
            num_players=2,
            output_dir=tmp_path,
        )
        manager._batched_mcts = MagicMock()
        model_a = tmp_path / "model_a.pth"
        model_b = tmp_path / "model_b.pth"
        manager._pending_model_path = model_a
        manager._model_update_pending = True

        async def slow_load(path: Path) -> MagicMock:
            # While loading model_a, a newer promotion for model_b arrives!
            manager._on_model_promoted_sync(
                {"config_key": "square8_2p", "model_path": str(model_b)}
            )
            return MagicMock(name=f"nn_{path.name}")

        with patch.object(manager, "_load_neural_net", side_effect=slow_load):
            await manager._apply_model_update()

        assert manager._current_model_path == model_a
        assert manager._model_update_pending is True
        assert manager._pending_model_path == model_b

    def test_event_driven_on_model_promoted_normalizes_case_and_rejects_blank_path(
        self, tmp_path: Path
    ) -> None:
        """_on_model_promoted_sync matches config_key case-insensitively and ignores blank paths."""
        manager = EventDrivenSelfplay(
            board_type="square8",
            num_players=2,
            output_dir=tmp_path,
        )

        # Whitespace-only model_path must be ignored
        manager._on_model_promoted_sync({"config_key": "square8_2p", "model_path": "   "})
        assert manager._model_update_pending is False

        # Uppercase config_key must match self._config_key ("square8_2p")
        manager._on_model_promoted_sync(
            {"config_key": "SQUARE8_2P", "model_path": "/models/best.pth"}
        )
        assert manager._model_update_pending is True
        assert manager._pending_model_path == Path("/models/best.pth")

    def test_event_driven_init_validates_bounds_and_stats_clamp_clock_skew(
        self, tmp_path: Path
    ) -> None:
        """Invalid numeric parameters raise ValueError; SelfplayStats clamps future start_time."""
        with pytest.raises(ValueError, match="num_players"):
            EventDrivenSelfplay(board_type="hex8", num_players=1, output_dir=tmp_path)

        with pytest.raises(ValueError, match="batch_size"):
            EventDrivenSelfplay(board_type="hex8", batch_size=0, output_dir=tmp_path)

        with pytest.raises(ValueError, match="mcts_sims"):
            EventDrivenSelfplay(board_type="hex8", mcts_sims=0, output_dir=tmp_path)

        with pytest.raises(ValueError, match="max_moves"):
            EventDrivenSelfplay(board_type="hex8", max_moves=0, output_dir=tmp_path)

        skewed = SelfplayStats(games_completed=5, start_time=time.time() + 120.0)
        assert skewed.elapsed_time == 0.0
        assert math.isfinite(skewed.games_per_second)

    @pytest.mark.asyncio
    async def test_event_driven_run_games_zero_negative_and_empty_batch_no_infinite_loop(
        self, tmp_path: Path
    ) -> None:
        """run_games validates num_games >= 0, returns [] for 0, and breaks on empty batch."""
        manager = EventDrivenSelfplay(board_type="hex8", num_players=2, output_dir=tmp_path)

        with pytest.raises(ValueError, match="num_games"):
            await manager.run_games(-1)

        with patch.object(manager, "start", new_callable=AsyncMock) as mock_start:
            assert await manager.run_games(0) == []
            mock_start.assert_not_called()

        manager._running = True
        with patch.object(manager, "_run_batch", new_callable=AsyncMock, return_value=[]):
            games = await manager.run_games(5)
        assert games == []

    @pytest.mark.asyncio
    async def test_event_driven_run_batch_gpu_isolates_per_game_apply_move_errors(
        self, tmp_path: Path
    ) -> None:
        """An apply_move error on one GPU batch game must not abort sibling games in the batch."""
        manager = EventDrivenSelfplay(
            board_type="hex8",
            num_players=2,
            batch_size=2,
            max_moves=5,
            output_dir=tmp_path,
            use_gpu_mcts=True,
        )
        manager._multi_tree_mcts = MagicMock()
        manager._multi_tree_mcts.search_batch.return_value = (["bad_move", "good_move"], [{}, {}])

        s_active = SimpleNamespace(game_status=GameStatus.ACTIVE, winner=None)
        s_done = SimpleNamespace(game_status=GameStatus.COMPLETED, winner=1)

        def fake_apply(_state: object, move: object) -> object:
            if move == "bad_move":
                raise RuntimeError("illegal move")
            return s_done

        with (
            patch(
                "app.training.initial_state.create_initial_state",
                side_effect=[s_active, s_active],
            ),
            patch("app.game_engine.GameEngine.apply_move", side_effect=fake_apply),
        ):
            games = await manager._run_batch_gpu(batch_size=2)

        assert len(games) == 2
        assert games[1]["winner"] == 1
        assert games[1]["move_count"] == 1

    def test_event_driven_unsubscribe_clears_subscription_even_on_router_error(
        self, tmp_path: Path
    ) -> None:
        """_unsubscribe_from_events must clear _event_subscription even if router raises."""
        manager = EventDrivenSelfplay(board_type="square8", num_players=2, output_dir=tmp_path)
        manager._event_subscription = "sub_123"

        mock_router = MagicMock()
        mock_router.unsubscribe.side_effect = RuntimeError("router down")
        mock_mod = MagicMock()
        mock_mod.get_event_router.return_value = mock_router

        with patch.dict("sys.modules", {"app.coordination.event_router": mock_mod}):
            manager._unsubscribe_from_events()

        assert manager._event_subscription is None
