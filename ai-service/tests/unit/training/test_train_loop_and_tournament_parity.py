"""Regression tests for Wave 43: train_loop.py and tournament.py.

Covers verified bugs in:
- tournament.py:
  1. Seed ignored by Tournament, run_tournament, and run_tournament_adaptive
     (causing every adaptive batch to replay identical game_idx=0..N-1 seeds)
  2. 3p/4p multiplayer Elo baseline in Tournament._update_elo (0.5 vs 1/N
     Bradley-Terry 1-vs-(N-1) expectation, plus extreme rating overflow guard)
  3. _determine_winner_by_tiebreaker failing to fall back to board.eliminated_rings
     when player.eliminated_rings == 0 (inconsistent with infer_victory_reason)
  4. run_tournament_adaptive infinite loop on batch_size <= 0 and negative num_games
  5. Tournament tracking real game_lengths / avg_game_length in run_tournament
  6. infer_victory_reason integer key support in board.eliminated_rings
- train_loop.py:
  7. run_training_loop passing board_type & num_players to Tournament and GPU datagen
  8. run_training_loop CPU datagen varying seed per iteration (config.seed + i)
  9. _run_training_loop_optimized promoting first model cleanly when best_model_file
     does not exist yet (instead of passing missing file to Tournament)
  10. _run_training_loop_optimized passing board_type & num_players to Tournament and
      GPU datagen, and clamping NaN/non-positive curriculum_weight safely
  11. _run_training_loop_optimized handling SameFileError when result.model_path == best_model_file
  12. export_heuristic_profiles creating missing log_dir cleanly
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.models import BoardType, GameStatus
from app.training.config import TrainConfig
from app.training.tournament import (
    Tournament,
    infer_victory_reason,
    run_tournament,
    run_tournament_adaptive,
)
from app.training.train_loop import (
    export_heuristic_profiles,
    run_training_loop,
)

# =============================================================================
# tournament.py regression tests
# =============================================================================


class TestTournamentParity:
    def test_tournament_seed_changes_ai_and_initial_state_seeds(self) -> None:
        t1 = Tournament("a.pth", "b.pth", seed=101)
        t2 = Tournament("a.pth", "b.pth", seed=202)

        s1 = t1._create_initial_state(game_idx=0)
        s2 = t2._create_initial_state(game_idx=0)
        assert s1.rng_seed != s2.rng_seed

        with patch("app.training.tournament.DescentAI") as mock_ai:
            t1._create_ai(1, "a.pth", game_idx=0)
            seed_a = mock_ai.call_args[0][1].rng_seed
            mock_ai.reset_mock()
            t2._create_ai(1, "a.pth", game_idx=0)
            seed_b = mock_ai.call_args[0][1].rng_seed

        assert seed_a != seed_b

    def test_run_tournament_adaptive_uses_distinct_seeds_per_batch(self) -> None:
        observed_seeds: list[int | None] = []

        class FakeTournament:
            def __init__(self, *args, **kwargs):
                self.seed = kwargs.get("seed")
                self.victory_reasons = {"ring_elimination": kwargs.get("num_games", 0)}
                self.ratings = {"A": 1500.0, "B": 1500.0}
                self.game_lengths = [10] * kwargs.get("num_games", 0)

            def run(self):
                observed_seeds.append(self.seed)
                return {"A": 5, "B": 5, "Draw": 0}

        with (
            patch("app.training.tournament.Tournament", FakeTournament),
            patch(
                "app.training.significance.wilson_score_interval",
                return_value=(0.40, 0.90),
            ),
        ):
            run_tournament_adaptive(
                "a.pth",
                "b.pth",
                min_games=10,
                max_games=30,
                batch_size=10,
                seed=None,
            )

        assert len(observed_seeds) == 3
        assert len(set(observed_seeds)) == 3

    def test_multiplayer_elo_update_preserves_zero_drift_for_equal_strength_4p(self) -> None:
        # In 4p (1 candidate A vs 3 baseline B), equal strength means A wins 1/4 of games
        # and B wins 3/4 of games. Average Elo delta must be ~0, not -191!
        t = Tournament("a.pth", "b.pth", num_players=4, k_elo=32)
        t._update_elo("A")
        t._update_elo("B")
        t._update_elo("B")
        t._update_elo("B")

        assert abs(t.ratings["A"] - 1500.0) < 5.0
        assert abs(t.ratings["B"] - 1500.0) < 5.0
        assert abs((t.ratings["A"] + t.ratings["B"]) - 3000.0) < 1e-6

        # Extreme rating gap must not raise OverflowError
        t.ratings["A"] = 100.0
        t.ratings["B"] = 100000.0
        t._update_elo("A")
        assert math.isfinite(t.ratings["A"])
        assert math.isfinite(t.ratings["B"])

    def test_tiebreaker_falls_back_to_board_eliminated_rings_when_player_zero(self) -> None:
        t = Tournament("a.pth", "b.pth", num_players=2)
        state = MagicMock()
        p1 = MagicMock()
        p1.player_number = 1
        p1.eliminated_rings = 0
        p1.rings_in_hand = 5
        p2 = MagicMock()
        p2.player_number = 2
        p2.eliminated_rings = 0
        p2.rings_in_hand = 5
        state.players = [p1, p2]
        state.move_history = []
        state.board = MagicMock()
        state.board.collapsed_spaces = {}
        state.board.eliminated_rings = {"1": 1, "2": 7}
        state.board.markers = {}
        state.board.stacks = {"0,0": MagicMock()}

        # P2 has 7 eliminated rings on board vs P1's 1 -> P2 must win tiebreaker
        assert t._determine_winner_by_tiebreaker(state) == 2

    def test_adaptive_handles_non_positive_batch_size_and_run_tournament_negative_games(
        self,
    ) -> None:
        calls = [0]

        def bounded_run():
            calls[0] += 1
            if calls[0] > 5:
                raise RuntimeError("Infinite loop detected in run_tournament_adaptive(batch_size=0)")
            return {"A": 1, "B": 0, "Draw": 0}

        with (
            patch("app.training.tournament.Tournament") as mock_t_cls,
            patch(
                "app.training.significance.wilson_score_interval",
                return_value=(0.85, 0.95),
            ),
        ):
            inst = MagicMock()
            inst.run.side_effect = bounded_run
            inst.victory_reasons = {"ring_elimination": 1}
            inst.ratings = {"A": 1516.0, "B": 1484.0}
            inst.game_lengths = [12]
            mock_t_cls.return_value = inst

            res = run_tournament_adaptive(
                "a.pth",
                "b.pth",
                min_games=1,
                max_games=2,
                batch_size=0,
            )
            assert res["total_games"] >= 1

        # Negative num_games in run_tournament must clamp cleanly to 0
        t_neg = run_tournament("a.pth", "b.pth", num_games=-5)
        assert t_neg["total_games"] == 0

    def test_run_tournament_tracks_avg_game_length_and_int_elim_keys(self) -> None:
        # infer_victory_reason with int key in board.eliminated_rings
        state = MagicMock()
        state.game_status = GameStatus.COMPLETED
        state.winner = 2
        state.rules_options = None
        state.victory_threshold = 10
        state.territory_victory_threshold = 30
        state.territory_victory_minimum = None
        state.lps_exclusive_player_for_completed_round = None
        p2 = MagicMock()
        p2.player_number = 2
        p2.eliminated_rings = 0
        state.players = [p2]
        state.board = MagicMock()
        state.board.eliminated_rings = {2: 10}
        state.board.collapsed_spaces = {}
        state.board.stacks = {"0,0": MagicMock()}
        assert infer_victory_reason(state) == "ring_elimination"

        # avg_game_length computed from actual moves played
        t = Tournament("a.pth", "b.pth", num_games=2, max_moves=5)
        fake_ai = MagicMock()
        fake_ai.select_move.return_value = MagicMock()

        step = [0]

        def apply_move_side_effect(st, mv):
            step[0] += 1
            if step[0] % 3 == 0:
                done = MagicMock()
                done.game_status = GameStatus.COMPLETED
                done.winner = 1
                done.rules_options = None
                done.victory_threshold = 10
                done.territory_victory_threshold = 30
                done.territory_victory_minimum = None
                done.lps_exclusive_player_for_completed_round = None
                done.players = st.players
                done.board = st.board
                return done
            return st

        with (
            patch.object(t, "_create_ai", return_value=fake_ai),
            patch("app.training.tournament.GameEngine.apply_move", side_effect=apply_move_side_effect),
        ):
            t.run()

        assert t.game_lengths == [3, 3]


# =============================================================================
# train_loop.py regression tests
# =============================================================================


def _make_isolated_train_config(tmp_path: Path, **kwargs) -> TrainConfig:
    """Create a TrainConfig with all directories pinned inside tmp_path."""
    cfg = TrainConfig(**kwargs)
    cfg.model_dir = str(tmp_path / "models")
    cfg.data_dir = str(tmp_path / "data")
    cfg.log_dir = str(tmp_path / "logs")
    Path(cfg.model_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.data_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    return cfg


class TestTrainLoopParity:
    def test_run_training_loop_passes_board_type_and_num_players_to_tournament_and_gpu(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = _make_isolated_train_config(
            tmp_path,
            board_type=BoardType.HEX8,
            num_players=4,
            iterations=1,
            episodes_per_iter=2,
            epochs_per_iter=1,
            model_id="m",
            use_gpu_parallel_datagen=True,
        )
        (Path(cfg.model_dir) / "m_best.pth").write_bytes(b"old-best")

        def fake_train_model(*, save_path: str, **_kwargs):
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            Path(save_path).write_bytes(b"new-candidate")

        with (
            patch("app.training.train_loop.generate_dataset_gpu_parallel") as mock_gpu,
            patch("app.training.train_loop.train_model", side_effect=fake_train_model),
            patch("app.training.train_loop.Tournament") as mock_t_cls,
        ):
            mock_t = MagicMock()
            mock_t.run.return_value = {"A": 40, "B": 10, "Draw": 0}
            mock_t_cls.return_value = mock_t

            run_training_loop(config=cfg, use_optimized_pipeline=False, allow_unchecked_games=True)

        assert mock_gpu.call_args.kwargs["num_players"] == 4
        assert mock_gpu.call_args.kwargs["board_type"] == BoardType.HEX8
        assert mock_t_cls.call_args.kwargs["board_type"] == BoardType.HEX8
        assert mock_t_cls.call_args.kwargs["num_players"] == 4

    def test_run_training_loop_cpu_datagen_varies_seed_across_iterations(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = _make_isolated_train_config(
            tmp_path,
            board_type=BoardType.SQUARE8,
            num_players=2,
            iterations=2,
            episodes_per_iter=2,
            epochs_per_iter=1,
            seed=100,
            model_id="m",
            use_gpu_parallel_datagen=False,
        )

        def fake_train_model(*, save_path: str, **_kwargs):
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            Path(save_path).write_bytes(b"candidate")

        with (
            patch("app.training.train_loop.generate_dataset") as mock_cpu,
            patch("app.training.train_loop.train_model", side_effect=fake_train_model),
            patch("app.training.train_loop.Tournament") as mock_t_cls,
        ):
            mock_t = MagicMock()
            mock_t.run.return_value = {"A": 10, "B": 40, "Draw": 0}
            mock_t_cls.return_value = mock_t

            run_training_loop(config=cfg, use_optimized_pipeline=False, allow_unchecked_games=True)

        seeds = [call.kwargs["seed"] for call in mock_cpu.call_args_list]
        assert seeds == [100, 101]

    def test_optimized_loop_promotes_first_model_when_best_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = _make_isolated_train_config(
            tmp_path,
            board_type=BoardType.HEX8,
            num_players=3,
            iterations=1,
            episodes_per_iter=4,
            epochs_per_iter=1,
            model_id="m",
            use_gpu_parallel_datagen=True,
        )
        trained_ckpt = Path(cfg.model_dir) / "m_trained.pth"
        trained_ckpt.write_bytes(b"first-trained")

        fake_pipeline = MagicMock()
        fake_pipeline.get_status.return_value.available_features = []
        fake_pipeline.should_train.return_value = (True, "ready")
        fake_pipeline.get_curriculum_weight.return_value = 1.0
        fake_pipeline.run_training.return_value = MagicMock(
            success=True,
            message="ok",
            model_path=str(trained_ckpt),
        )

        with (
            patch("app.training.train_loop.HAS_OPTIMIZED_PIPELINE", True),
            patch("app.training.train_loop.get_optimized_pipeline", return_value=fake_pipeline),
            patch("app.training.train_loop.generate_dataset_gpu_parallel") as mock_gpu,
            patch("app.training.train_loop.Tournament") as mock_t_cls,
        ):
            run_training_loop(config=cfg, use_optimized_pipeline=True, allow_unchecked_games=True)

        # Must NOT run Tournament against nonexistent best_model_file; promotes directly!
        mock_t_cls.assert_not_called()
        assert mock_gpu.call_args.kwargs["num_players"] == 3
        assert (Path(cfg.model_dir) / "m_best.pth").read_bytes() == b"first-trained"
        assert (Path(cfg.model_dir) / "m.pth").read_bytes() == b"first-trained"

    def test_optimized_loop_handles_nan_curriculum_weight_and_passes_board_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = _make_isolated_train_config(
            tmp_path,
            board_type=BoardType.HEXAGONAL,
            num_players=3,
            iterations=1,
            episodes_per_iter=6,
            epochs_per_iter=1,
            model_id="m",
            use_gpu_parallel_datagen=True,
        )
        (Path(cfg.model_dir) / "m_best.pth").write_bytes(b"existing-best")
        trained_ckpt = Path(cfg.model_dir) / "m_cand.pth"
        trained_ckpt.write_bytes(b"cand")

        fake_pipeline = MagicMock()
        fake_pipeline.get_status.return_value.available_features = []
        fake_pipeline.should_train.return_value = (True, "ready")
        fake_pipeline.get_curriculum_weight.return_value = float("nan")
        fake_pipeline.run_training.return_value = MagicMock(
            success=True,
            message="ok",
            model_path=str(trained_ckpt),
        )

        with (
            patch("app.training.train_loop.HAS_OPTIMIZED_PIPELINE", True),
            patch("app.training.train_loop.get_optimized_pipeline", return_value=fake_pipeline),
            patch("app.training.train_loop.generate_dataset_gpu_parallel") as mock_gpu,
            patch("app.training.train_loop.Tournament") as mock_t_cls,
        ):
            mock_t = MagicMock()
            mock_t.run.return_value = {"A": 40, "B": 10, "Draw": 0}
            mock_t_cls.return_value = mock_t

            run_training_loop(config=cfg, use_optimized_pipeline=True, allow_unchecked_games=True)

        assert mock_gpu.call_args.kwargs["num_games"] >= 1
        assert mock_t_cls.call_args.kwargs["board_type"] == BoardType.HEXAGONAL
        assert mock_t_cls.call_args.kwargs["num_players"] == 3

    def test_optimized_loop_avoids_same_file_error_when_model_path_equals_target(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = _make_isolated_train_config(
            tmp_path,
            board_type=BoardType.SQUARE8,
            num_players=2,
            iterations=1,
            episodes_per_iter=2,
            epochs_per_iter=1,
            model_id="m",
            use_gpu_parallel_datagen=True,
        )
        model_file = Path(cfg.model_dir) / "m.pth"
        best_file = Path(cfg.model_dir) / "m_best.pth"
        model_file.write_bytes(b"same-file-bytes")
        best_file.write_bytes(b"old-best")

        fake_pipeline = MagicMock()
        fake_pipeline.get_status.return_value.available_features = []
        fake_pipeline.should_train.return_value = (True, "ready")
        fake_pipeline.get_curriculum_weight.return_value = 1.0
        # Pipeline saved directly to model_file -> copying to model_file must not raise SameFileError
        fake_pipeline.run_training.return_value = MagicMock(
            success=True,
            message="ok",
            model_path=str(model_file),
        )

        with (
            patch("app.training.train_loop.HAS_OPTIMIZED_PIPELINE", True),
            patch("app.training.train_loop.get_optimized_pipeline", return_value=fake_pipeline),
            patch("app.training.train_loop.generate_dataset_gpu_parallel"),
            patch("app.training.train_loop.Tournament") as mock_t_cls,
        ):
            mock_t = MagicMock()
            mock_t.run.return_value = {"A": 45, "B": 5, "Draw": 0}
            mock_t_cls.return_value = mock_t

            run_training_loop(config=cfg, use_optimized_pipeline=True, allow_unchecked_games=True)

        assert best_file.read_bytes() == b"same-file-bytes"
        assert model_file.read_bytes() == b"same-file-bytes"

    def test_export_heuristic_profiles_creates_missing_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        missing_dir = "nested/new_logs"
        export_heuristic_profiles(missing_dir)

        out_path = tmp_path / missing_dir / "heuristic_profiles.v1.json"
        assert out_path.exists()
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert len(data) > 0
