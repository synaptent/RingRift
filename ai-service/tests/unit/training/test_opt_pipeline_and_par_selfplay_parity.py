"""RED->GREEN regression tests for optimized_pipeline.py and parallel_selfplay.py (Wave 51)."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.models import BoardType, Move, MoveType, Position
from app.training import (
    optimized_pipeline as opt_mod,
    parallel_selfplay as par_mod,
)
from app.training.optimized_pipeline import OptimizedTrainingPipeline
from app.training.parallel_selfplay import (
    GameResult,
    ParallelSelfplayConfig,
    _apply_opening_to_state,
    _generate_single_game,
    _get_opening_book,
    _worker_init,
    generate_dataset_parallel,
)

# =============================================================================
# optimized_pipeline.py RED->GREEN tests
# =============================================================================


class TestOptimizedPipelineParity:
    def test_run_export_parallel_omits_invalid_parallel_flag_and_passes_workers(self, tmp_path):
        """export_replay_dataset.py rejects --parallel; run_export must use --workers / --single-threaded."""
        pipeline = OptimizedTrainingPipeline()
        pipeline._export_cache = None

        captured_cmds: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            captured_cmds.append(list(cmd))
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        with (
            patch("app.training.optimized_pipeline.subprocess.run", side_effect=fake_run),
            patch.object(
                pipeline,
                "get_export_settings",
                return_value={"max_games": 100, "sample_every": 2, "epochs": 10, "batch_size": 64},
            ),
        ):
            ok_par, _ = pipeline.run_export(
                "square8_2p",
                [str(tmp_path / "a.db")],
                str(tmp_path / "out.npz"),
                parallel=True,
                workers=4,
            )
            ok_seq, _ = pipeline.run_export(
                "square8_2p",
                [str(tmp_path / "a.db")],
                str(tmp_path / "out2.npz"),
                parallel=False,
                workers=4,
            )

        assert ok_par is True
        assert ok_seq is True
        assert "--parallel" not in captured_cmds[0]
        assert "--workers" in captured_cmds[0]
        assert "--single-threaded" not in captured_cmds[0]
        assert "--single-threaded" in captured_cmds[1]
        assert "--workers" not in captured_cmds[1]

    def test_run_export_rejects_empty_db_paths_and_invalid_workers(self, tmp_path):
        pipeline = OptimizedTrainingPipeline()
        pipeline._export_cache = None

        with patch("app.training.optimized_pipeline.subprocess.run") as mock_run:
            ok, elapsed = pipeline.run_export("square8_2p", [], str(tmp_path / "out.npz"))
            assert ok is False
            assert elapsed == 0.0
            mock_run.assert_not_called()

        with pytest.raises(ValueError, match="workers"):
            pipeline.run_export(
                "square8_2p",
                [str(tmp_path / "a.db")],
                str(tmp_path / "out.npz"),
                parallel=True,
                workers=0,
            )

    def test_run_training_records_failure_once_not_twice(self, tmp_path):
        """Export failure and missing NPZ must append exactly one PipelineResult, not duplicate."""
        pipeline = OptimizedTrainingPipeline()
        pipeline._health = MagicMock()

        with (
            patch.object(pipeline, "acquire_lock", return_value=True),
            patch.object(pipeline, "release_lock"),
            patch.object(pipeline, "run_export", return_value=(False, 1.5)),
        ):
            res1 = pipeline.run_training(
                "square8_2p",
                db_paths=[str(tmp_path / "a.db")],
                npz_path=str(tmp_path / "missing.npz"),
            )
        assert res1.success is False
        assert len(pipeline._recent_results) == 1

        with (
            patch.object(pipeline, "acquire_lock", return_value=True),
            patch.object(pipeline, "release_lock"),
        ):
            res2 = pipeline.run_training(
                "square8_2p",
                npz_path=str(tmp_path / "still_missing.npz"),
                skip_export=True,
            )
        assert res2.success is False
        assert len(pipeline._recent_results) == 2

    def test_run_training_handles_subprocess_oserror_and_notifies_health(self, tmp_path):
        pipeline = OptimizedTrainingPipeline()
        health = MagicMock()
        pipeline._health = health
        npz = tmp_path / "train.npz"
        npz.write_bytes(b"placeholder")

        with (
            patch.object(pipeline, "acquire_lock", return_value=True),
            patch.object(pipeline, "release_lock"),
            patch(
                "app.training.optimized_pipeline.subprocess.run",
                side_effect=OSError("exec failed"),
            ),
        ):
            res = pipeline.run_training("square8_2p", npz_path=str(npz), skip_export=True)

        assert res.success is False
        assert "exec failed" in res.message
        health.record_training_complete.assert_called_once()
        assert len(pipeline._recent_results) == 1

    def test_release_lock_clears_active_locks_even_when_release_raises(self):
        pipeline = OptimizedTrainingPipeline()
        broken_lock = MagicMock()
        broken_lock.release.side_effect = RuntimeError("backend down")
        pipeline._active_locks["hex8_2p"] = broken_lock

        pipeline.release_lock("hex8_2p")

        assert "hex8_2p" not in pipeline._active_locks

    def test_get_auto_tuner_caches_per_board_and_player_config(self):
        pipeline = OptimizedTrainingPipeline()
        created: list[tuple[str, int, int]] = []

        def fake_tuner(board_type, num_players, plateau_config):
            key = (board_type, num_players, plateau_config.patience)
            created.append(key)
            return SimpleNamespace(board_type=board_type, num_players=num_players, patience=plateau_config.patience)

        with (
            patch.object(opt_mod, "HAS_ADVANCED_TRAINING", True),
            patch.object(opt_mod, "CMAESAutoTuner", side_effect=fake_tuner),
            patch.object(opt_mod, "PlateauConfig", side_effect=lambda patience: SimpleNamespace(patience=patience)),
        ):
            t1 = pipeline.get_auto_tuner("hex8", 2, plateau_patience=10)
            t2 = pipeline.get_auto_tuner("square19", 4, plateau_patience=15)
            t1_again = pipeline.get_auto_tuner("hex8", 2, plateau_patience=10)

        assert t1 is t1_again
        assert t2 is not t1
        assert t2.board_type == "square19"
        assert t2.num_players == 4
        assert len(created) == 2

    @pytest.mark.parametrize("bad_key", ["", "square8", "square8_0p", "square8_5p", "_2p", "square8_xp"])
    def test_invalid_config_key_raises_value_error(self, bad_key):
        pipeline = OptimizedTrainingPipeline()
        with pytest.raises(ValueError, match="config_key"):
            pipeline.get_export_settings(bad_key, [])

    def test_get_curriculum_weight_sanitizes_non_finite_and_non_positive(self):
        pipeline = OptimizedTrainingPipeline()
        mock_curr = MagicMock()
        mock_curr.get_curriculum_weights.return_value = {
            "hex8_2p": float("nan"),
            "square8_2p": float("inf"),
            "hex8_4p": -2.0,
            "square8_4p": 1.4,
        }
        pipeline._curriculum = mock_curr

        assert pipeline.get_curriculum_weight("hex8_2p") == 1.0
        assert pipeline.get_curriculum_weight("square8_2p") == 1.0
        assert pipeline.get_curriculum_weight("hex8_4p") == 1.0
        assert pipeline.get_curriculum_weight("square8_4p") == pytest.approx(1.4)


# =============================================================================
# parallel_selfplay.py RED->GREEN tests
# =============================================================================


class TestParallelSelfplayParity:
    def test_values_mp_populates_all_active_players_and_forwards_gumbel_budget(self):
        """values_mp must contain outcomes for EVERY active player, and GumbelMCTSAI must receive budget/top_k."""
        captured_configs: list[tuple[int, int]] = []

        class FakeEnv:
            def __init__(self, board_type, num_players):
                self.board_type = board_type
                self.num_players = num_players
                self._step = 0
                self.state = self._make_state(current_player=1, winner=None)

            def _make_state(self, current_player: int, winner: int | None):
                return SimpleNamespace(
                    current_player=current_player,
                    winner=winner,
                    turn_number=self._step,
                    board=SimpleNamespace(stacks={}),
                )

            def reset(self, seed=None):
                self._step = 0
                self.state = self._make_state(current_player=1, winner=None)
                return self.state

            def step(self, move):
                self._step += 1
                if self._step == 1:
                    self.state = self._make_state(current_player=2, winner=None)
                    return self.state, 0.0, False, {}
                self.state = self._make_state(current_player=1, winner=1)
                return self.state, 1.0, True, {}

        class FakeGumbelAI:
            def __init__(self, player_number, config, board_type):
                captured_configs.append(
                    (config.gumbel_simulation_budget, config.gumbel_num_sampled_actions)
                )
                self.player_number = player_number
                self.config = config
                self.temperature = 1.0
                self.last_root_value = 0.2

            def seed(self, s):
                pass

            def select_move(self, state):
                return SimpleNamespace(tag="m0")

            def get_visit_distribution(self):
                # One valid move (prob 0.3), one invalid move (-1, prob 0.5), one NaN move
                return [
                    SimpleNamespace(tag="m0"),
                    SimpleNamespace(tag="bad"),
                    SimpleNamespace(tag="nan"),
                ], [0.3, 0.5, float("nan")]

        def fake_extract(_state, _player):
            return np.zeros(12 * 8 * 8 + 20, dtype=np.float32)

        def fake_encode(mv, _board):
            if mv.tag == "bad":
                return -1
            if mv.tag == "nan":
                return 7
            return 5

        par_mod._worker_config.clear()
        par_mod._worker_config.update(
            {
                "board_type": BoardType.SQUARE8,
                "num_players": 3,
                "max_moves": 10,
                "engine": "gumbel",
                "multi_player_values": True,
                "max_players": 4,
                "history_length": 0,
                "gumbel_simulations": 42,
                "gumbel_top_k": 9,
            }
        )

        with (
            patch("app.training.env.RingRiftEnv", FakeEnv),
            patch("app.ai.gumbel_mcts_ai.GumbelMCTSAI", FakeGumbelAI),
            patch("app.ai.neural_net.encode_move_for_board", side_effect=fake_encode),
            patch("app.ai.nnue.extract_features_from_gamestate", side_effect=fake_extract),
            patch("app.ai.nnue.get_board_size", return_value=8),
            patch("app.ai.nnue.FEATURE_PLANES", 12),
        ):
            res = _generate_single_game((0, 123))

        assert res is not None
        assert res.num_samples == 2
        # Gumbel budget & top_k forwarded to all 3 player AIs
        assert captured_configs == [(42, 9), (42, 9), (42, 9)]
        # values_mp must mark P1=+1.0, P2=-1.0, P3=-1.0, inactive P4=0.0 on BOTH samples
        expected_row = np.array([1.0, -1.0, -1.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(res.values_mp[0], expected_row)
        np.testing.assert_allclose(res.values_mp[1], expected_row)
        # Filtered/NaN policy values must be renormalized to sum to 1.0
        for pvals in res.policy_values:
            assert np.all(np.isfinite(pvals))
            assert float(np.sum(pvals)) == pytest.approx(1.0)
        # history_length=0 => exactly 12 channels
        assert res.features.shape == (2, 12, 8, 8)

    def test_generate_single_game_breaks_cleanly_when_select_move_returns_none(self):
        class FakeEnv:
            def __init__(self, board_type, num_players):
                self._step = 0
                self.state = SimpleNamespace(
                    current_player=1, winner=None, turn_number=0, board=SimpleNamespace(stacks={})
                )

            def reset(self, seed=None):
                return self.state

            def step(self, move):
                if move is None:
                    raise AssertionError("env.step(None) must never be called")
                self._step += 1
                self.state = SimpleNamespace(
                    current_player=2, winner=None, turn_number=1, board=SimpleNamespace(stacks={})
                )
                return self.state, 0.0, False, {}

        class FakeAI:
            def __init__(self, player_number, config):
                self.player_number = player_number
                self.config = config
                self.last_root_policy = {}

            def select_move(self, state):
                return SimpleNamespace(tag="ok") if state.current_player == 1 else None

        par_mod._worker_config.clear()
        par_mod._worker_config.update(
            {
                "board_type": BoardType.SQUARE8,
                "num_players": 2,
                "max_moves": 5,
                "engine": "descent",
                "history_length": 1,
            }
        )

        with (
            patch("app.training.env.RingRiftEnv", FakeEnv),
            patch("app.ai.descent_ai.DescentAI", FakeAI),
            patch("app.ai.nnue.extract_features_from_gamestate", return_value=np.zeros(12 * 8 * 8 + 20, dtype=np.float32)),
            patch("app.ai.nnue.get_board_size", return_value=8),
            patch("app.ai.nnue.FEATURE_PLANES", 12),
        ):
            res = _generate_single_game((0, 7))

        assert res is not None
        assert res.num_samples == 1

    def test_apply_opening_to_state_matches_canonical_move_to_and_from_pos(self):
        """Real app.models.Move uses .to and .from_pos, not .to_position/.from_position."""
        m1 = Move(
            id="m1",
            type=MoveType.PLACE_RING,
            player=1,
            to=Position(x=3, y=4),
        )
        m2 = Move(
            id="m2",
            type=MoveType.MOVE_STACK,
            player=2,
            from_pos=Position(x=3, y=4),
            to=Position(x=5, y=4),
        )

        applied_moves: list[Move] = []

        class FakeEnv:
            def __init__(self):
                self.turn = 0
                self.state = SimpleNamespace(current_player=1, winner=None)

            def legal_moves(self):
                if self.turn == 0:
                    return [
                        Move(id="other", type=MoveType.PLACE_RING, player=1, to=Position(x=0, y=0)),
                        m1,
                    ]
                return [m2]

            def step(self, move):
                applied_moves.append(move)
                self.turn += 1
                return self.state, 0.0, False, {}

        opening = SimpleNamespace(
            opening_id="op1",
            moves=[
                {"to": {"x": 3, "y": 4}, "from": None},
                {"to": Position(x=5, y=4), "from": {"x": 3, "y": 4}},
            ],
        )

        _, _, count = _apply_opening_to_state(FakeEnv(), opening)
        assert count == 2
        assert applied_moves == [m1, m2]

    def test_get_opening_book_caches_per_board_and_num_players(self):
        par_mod._worker_opening_book = None
        if hasattr(par_mod, "_worker_opening_books"):
            par_mod._worker_opening_books.clear()

        created: list[tuple[str, int]] = []

        def fake_get_book(board_type, num_players, auto_generate, min_openings):
            created.append((board_type, num_players))
            return SimpleNamespace(board_type=board_type, num_players=num_players, openings=[1, 2])

        with patch("app.training.opening_book.get_opening_book", side_effect=fake_get_book):
            b1 = _get_opening_book("square8", 2, 10)
            b2 = _get_opening_book("hex8", 4, 10)
            b1_again = _get_opening_book("square8", 2, 10)

        assert b1 is b1_again
        assert b2 is not b1
        assert b2.board_type == "hex8"
        assert b2.num_players == 4
        assert created == [("square8", 2), ("hex8", 4)]

    def test_generate_dataset_parallel_bare_output_filename_and_deterministic_sort(self, tmp_path, monkeypatch):
        """Bare output_file='out.npz' must not crash os.makedirs(''), and results must sort by game_idx."""
        monkeypatch.chdir(tmp_path)

        r1 = GameResult(
            features=np.full((1, 12, 8, 8), 1.0, dtype=np.float32),
            globals=np.zeros((1, 16), dtype=np.float32),
            values=np.array([1.0], dtype=np.float32),
            policy_indices=[np.array([1], dtype=np.int64)],
            policy_values=[np.array([1.0], dtype=np.float32)],
            values_mp=None,
            num_players=None,
            num_samples=1,
            game_idx=1,
            duration_sec=0.1,
            effective_temps=np.array([1.0], dtype=np.float32),
            game_lengths=np.array([5], dtype=np.int32),
            piece_counts=np.array([2], dtype=np.int32),
            outcomes=np.array([2], dtype=np.int64),
        )
        r0 = GameResult(
            features=np.full((1, 12, 8, 8), 0.0, dtype=np.float32),
            globals=np.zeros((1, 16), dtype=np.float32),
            values=np.array([-1.0], dtype=np.float32),
            policy_indices=[np.array([0], dtype=np.int64)],
            policy_values=[np.array([1.0], dtype=np.float32)],
            values_mp=None,
            num_players=None,
            num_samples=1,
            game_idx=0,
            duration_sec=0.1,
            effective_temps=np.array([1.0], dtype=np.float32),
            game_lengths=np.array([4], dtype=np.int32),
            piece_counts=np.array([1], dtype=np.int32),
            outcomes=np.array([0], dtype=np.int64),
        )

        f0 = MagicMock()
        f0.result.return_value = r0
        f1 = MagicMock()
        f1.result.return_value = r1

        with patch("app.training.parallel_selfplay.ProcessPoolExecutor") as mock_exec:
            mock_exec.return_value.__enter__.return_value.submit.side_effect = [f0, f1]
            # Simulate out-of-order completion: game 1 finishes before game 0
            with patch("app.training.parallel_selfplay.as_completed", return_value=[f1, f0]):
                total = generate_dataset_parallel(
                    num_games=2,
                    output_file="bare_output.npz",
                    num_workers=2,
                    feature_version=2,
                )

            init_cfg = mock_exec.call_args.kwargs["initargs"][0]
            assert init_cfg["feature_version"] == 2

        assert total == 2
        out_path = tmp_path / "bare_output.npz"
        assert out_path.exists()
        data = np.load(out_path, allow_pickle=True)
        # Must be sorted by game_idx: game 0 (-1.0) first, game 1 (+1.0) second
        np.testing.assert_allclose(data["values"], np.array([-1.0, 1.0], dtype=np.float32))

    def test_generate_dataset_parallel_env_and_validation_guards(self, tmp_path):
        with pytest.raises(ValueError, match="num_games"):
            generate_dataset_parallel(num_games=-1, output_file=str(tmp_path / "x.npz"), num_workers=1)

        with pytest.raises(ValueError, match="num_workers"):
            generate_dataset_parallel(num_games=1, output_file=str(tmp_path / "x.npz"), num_workers=0)

        with patch("app.training.parallel_selfplay.ProcessPoolExecutor") as mock_exec:
            assert generate_dataset_parallel(num_games=0, output_file=str(tmp_path / "x.npz"), num_workers=2) == 0
            mock_exec.assert_not_called()

        with (
            patch.dict(
                os.environ,
                {"RINGRIFT_MAX_DEFAULT_WORKERS": "bad", "RINGRIFT_PARALLEL_WORKERS": "-3"},
                clear=False,
            ),
            patch("app.training.parallel_selfplay.ProcessPoolExecutor") as mock_exec,
            patch("app.training.parallel_selfplay.as_completed", return_value=[]),
        ):
            mock_exec.return_value.__enter__.return_value.submit.return_value.result.return_value = None
            generate_dataset_parallel(num_games=1, output_file=str(tmp_path / "x.npz"))
            assert mock_exec.call_args.kwargs["max_workers"] >= 1

    def test_worker_init_handles_torch_interop_runtime_error(self):
        """Calling _worker_init when torch interop threads cannot be reset must not raise RuntimeError."""
        fake_torch = SimpleNamespace(
            set_num_threads=MagicMock(),
            set_num_interop_threads=MagicMock(side_effect=RuntimeError("already initialized")),
        )
        with patch.dict("sys.modules", {"torch": fake_torch}):
            _worker_init({"board_type": BoardType.SQUARE8, "num_players": 2})

        fake_torch.set_num_threads.assert_called_once_with(1)
        assert par_mod._worker_config["num_players"] == 2

    def test_parallel_selfplay_config_validation(self):
        with pytest.raises(ValueError):
            ParallelSelfplayConfig(num_players=1)
        with pytest.raises(ValueError):
            ParallelSelfplayConfig(num_players=4, max_players=2)
        with pytest.raises(ValueError):
            ParallelSelfplayConfig(history_length=-1)
        with pytest.raises(ValueError):
            ParallelSelfplayConfig(temperature=float("nan"))
        with pytest.raises(ValueError):
            ParallelSelfplayConfig(gumbel_simulations=0)
