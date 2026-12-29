"""Regression tests for pbt.py and mixed_opponent_selfplay.py parity/correctness."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.models import BoardType, GameStatus
from app.training.mixed_opponent_selfplay import MixedOpponentSelfplayRunner
from app.training.pbt import HyperparameterSpec, PBTConfig, PBTController, PBTWorker
from app.training.selfplay_config import SelfplayConfig

# =============================================================================
# pbt.py Regression Tests
# =============================================================================


class TestPBTParity:
    """Parity and correctness regressions for app.training.pbt."""

    def test_pbt_hyperparameter_spec_and_config_validation(self, tmp_path: Path) -> None:
        """HyperparameterSpec and PBTConfig must reject invalid bounds, scales, and NaN."""
        with pytest.raises(ValueError, match="min_value"):
            HyperparameterSpec(name="lr", min_value=1.0, max_value=0.1)

        with pytest.raises(ValueError, match="scale"):
            HyperparameterSpec(name="lr", min_value=0.0, max_value=1.0, scale="log")

        with pytest.raises(ValueError, match="scale"):
            HyperparameterSpec(name="lr", min_value=0.1, max_value=1.0, scale="exp")

        with pytest.raises(ValueError, match="mutation_strength"):
            HyperparameterSpec(name="lr", min_value=0.1, max_value=1.0, mutation_strength=-0.1)

        with pytest.raises(ValueError, match="population_size"):
            PBTConfig(population_size=0, checkpoint_dir=str(tmp_path))

        with pytest.raises(ValueError, match="exploit_interval_steps"):
            PBTConfig(exploit_interval_steps=0, checkpoint_dir=str(tmp_path))

        with pytest.raises(ValueError, match="exploit_fraction"):
            PBTConfig(exploit_fraction=0.0, checkpoint_dir=str(tmp_path))

        with pytest.raises(ValueError, match="explore_mutation_prob"):
            PBTConfig(explore_mutation_prob=1.5, checkpoint_dir=str(tmp_path))

    def test_pbt_exploit_records_pre_copy_performance_and_disjoint_top_bottom(
        self, tmp_path: Path
    ) -> None:
        """exploit_and_explore records true pre-copy performance and keeps top/bottom disjoint."""
        spec = HyperparameterSpec(name="lr", min_value=1e-4, max_value=1e-2, scale="log")
        cfg = PBTConfig(
            population_size=4,
            exploit_fraction=0.75,  # Must be capped at n_workers // 2 = 2 (disjoint!)
            checkpoint_dir=str(tmp_path),
            hyperparameter_specs=[spec],
        )
        ctrl = PBTController(cfg)

        for wid, perf, lr in [(0, 100.0, 1e-3), (1, 80.0, 2e-3), (2, 40.0, 3e-3), (3, 10.0, 4e-3)]:
            w = PBTWorker(worker_id=wid, hyperparameters={"lr": lr}, checkpoint_dir=tmp_path)
            w.update_performance(perf)
            ctrl.add_worker(w)

        ctrl.exploit_and_explore()

        assert len(ctrl.history) == 1
        event = ctrl.history[0]
        # Only bottom 2 workers replaced (strictly disjoint from top 2!)
        assert len(event["replacements"]) == 2
        replaced_ids = {r["bottom_id"] for r in event["replacements"]}
        source_ids = {r["top_id"] for r in event["replacements"]}
        assert replaced_ids.isdisjoint(source_ids)

        # old_performance must capture true pre-exploit performance (NOT 0.0 from copy_from!)
        by_bottom = {r["bottom_id"]: r for r in event["replacements"]}
        assert by_bottom[3]["old_performance"] == pytest.approx(10.0)
        assert by_bottom[2]["old_performance"] == pytest.approx(40.0)

        # History rankings must snapshot pre-exploit performance & copied HP dicts
        ranking_by_id = {r["id"]: r for r in event["rankings"]}
        assert ranking_by_id[3]["perf"] == pytest.approx(10.0)
        ctrl.workers[0].hyperparameters["lr"] = 999.0
        assert ranking_by_id[0]["hp"]["lr"] == pytest.approx(1e-3)

    def test_pbt_ranked_workers_and_stats_handle_nan_and_return_python_floats(
        self, tmp_path: Path
    ) -> None:
        """NaN workers must always rank last; get_population_stats ignores NaN and returns floats."""
        cfg = PBTConfig(
            population_size=3,
            higher_is_better=True,
            checkpoint_dir=str(tmp_path),
        )
        ctrl = PBTController(cfg)
        w_nan = PBTWorker(worker_id=0, hyperparameters={"lr": 1e-3}, checkpoint_dir=tmp_path)
        w_nan.update_performance(float("nan"))
        w_good = PBTWorker(worker_id=1, hyperparameters={"lr": 1e-3}, checkpoint_dir=tmp_path)
        w_good.update_performance(1600.0)
        w_mid = PBTWorker(worker_id=2, hyperparameters={"lr": 1e-3}, checkpoint_dir=tmp_path)
        w_mid.update_performance(1500.0)
        ctrl.add_worker(w_nan)
        ctrl.add_worker(w_good)
        ctrl.add_worker(w_mid)

        ranked = ctrl.get_ranked_workers()
        assert [w.worker_id for w in ranked] == [1, 2, 0]
        assert ctrl.get_best_worker() is w_good

        stats = ctrl.get_population_stats()
        assert isinstance(stats["mean_performance"], float)
        assert type(stats["mean_performance"]) is float
        assert math.isfinite(stats["mean_performance"])
        assert stats["mean_performance"] == pytest.approx(1550.0)
        assert stats["max_performance"] == pytest.approx(1600.0)
        assert stats["best_worker_id"] == 1

    def test_pbt_mutate_hyperparameters_log_scale_guards_non_positive_and_returns_python_types(
        self, tmp_path: Path
    ) -> None:
        """Log-scale mutation must guard <= 0 / NaN values and return plain Python int/float."""
        specs = [
            HyperparameterSpec(name="lr", min_value=1e-5, max_value=1e-2, scale="log"),
            HyperparameterSpec(name="batch", min_value=32, max_value=256, scale="log", discrete=True),
        ]
        cfg = PBTConfig(
            population_size=2,
            explore_mutation_prob=1.0,
            explore_resample_prob=0.0,  # Force perturbation path
            checkpoint_dir=str(tmp_path),
            hyperparameter_specs=specs,
        )
        ctrl = PBTController(cfg)

        initial = ctrl.sample_initial_hyperparameters()
        assert type(initial["lr"]) is float
        assert type(initial["batch"]) is int

        # Perturbing invalid current <= 0 or NaN must stay finite & within [min_value, max_value]
        mutated = ctrl._mutate_hyperparameters({"lr": -0.5, "batch": float("nan")})
        assert type(mutated["lr"]) is float
        assert math.isfinite(mutated["lr"])
        assert 1e-5 <= mutated["lr"] <= 1e-2
        assert type(mutated["batch"]) is int
        assert 32 <= mutated["batch"] <= 256

    def test_pbt_save_load_state_atomic_and_preserves_population_on_corrupt_load(
        self, tmp_path: Path
    ) -> None:
        """load_state failure must not wipe existing workers/step_count; save_state is atomic."""
        cfg = PBTConfig(population_size=2, checkpoint_dir=str(tmp_path))
        ctrl = PBTController(cfg)
        ctrl.step_count = 42
        w0 = PBTWorker(worker_id=0, hyperparameters={"learning_rate": 1e-3}, checkpoint_dir=tmp_path)
        w0.update_performance(1550.0)
        ctrl.add_worker(w0)

        state_path = ctrl.save_state()
        assert state_path.exists()
        assert not list(tmp_path.glob("*.tmp*"))

        # Corrupt state file (second worker entry missing required keys)
        bad_path = tmp_path / "bad_state.json"
        bad_path.write_text(
            json.dumps({
                "step_count": 999,
                "workers": [
                    {"worker_id": 10, "hyperparameters": {}, "performance": 1.0, "steps": 1, "generation": 0},
                    {"worker_id": 11},  # Malformed!
                ],
            }),
            encoding="utf-8",
        )
        assert ctrl.load_state(bad_path) is False
        # Existing population and step_count must remain intact!
        assert ctrl.step_count == 42
        assert list(ctrl.workers.keys()) == [0]

    def test_pbt_worker_save_load_checkpoint_atomic_and_validates_steps(
        self, tmp_path: Path
    ) -> None:
        """PBTWorker rejects negative step increments, saves atomically, and validates loaded payload."""
        w = PBTWorker(worker_id=1, hyperparameters={"lr": 1e-3}, checkpoint_dir=tmp_path)
        with pytest.raises(ValueError, match="steps"):
            w.increment_steps(-5)

        ckpt_path = w.save_checkpoint()
        assert ckpt_path.exists()

        # Simulate mid-write failure -> existing checkpoint must remain intact and no .tmp files left
        with (
            patch("torch.save", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            w.save_checkpoint()
        assert ckpt_path.exists()
        assert not list(tmp_path.glob("*.tmp*"))

        # Non-dict checkpoint payload must fail cleanly and return False
        with patch("app.training.pbt.safe_load_checkpoint", return_value=["not", "a", "dict"]):
            assert w.load_checkpoint(ckpt_path) is False

    def test_pbt_ranked_workers_deterministic_tiebreak_by_worker_id(
        self, tmp_path: Path
    ) -> None:
        """Equal-performance workers must tie-break deterministically by worker_id ascending."""
        cfg = PBTConfig(population_size=3, higher_is_better=True, checkpoint_dir=str(tmp_path))
        ctrl = PBTController(cfg)
        for wid in [5, 1, 3]:
            w = PBTWorker(worker_id=wid, hyperparameters={"lr": 1e-3}, checkpoint_dir=tmp_path)
            w.update_performance(1500.0)
            ctrl.add_worker(w)

        assert [w.worker_id for w in ctrl.get_ranked_workers()] == [1, 3, 5]


# =============================================================================
# mixed_opponent_selfplay.py Regression Tests
# =============================================================================


class TestMixedOpponentSelfplayParity:
    """Parity and correctness regressions for app.training.mixed_opponent_selfplay."""

    def test_mixed_opponent_pfsp_records_wins_of_the_network_in_either_seat(self) -> None:
        """The network sits at 1, 2, 1, ... (players are 1-indexed); its wins are current_model_won=True."""
        cfg = SelfplayConfig(board_type="hex8", num_players=2, max_moves=1, earlier_networks=["model_v1"])
        runner = MixedOpponentSelfplayRunner(cfg, opponent_mix={"earlier_network": 1.0})
        runner._earlier_players = {"model_v1": MagicMock()}

        fake_state = SimpleNamespace(
            game_status=GameStatus.COMPLETED,
            current_player=1,
            winner=1,
        )
        recorded: list[tuple[str, str, bool, bool]] = []
        runner._engine = MagicMock()

        with (
            patch("app.training.initial_state.create_initial_state", return_value=fake_state),
            patch.object(runner, "_get_pfsp_context", return_value=("model_v2", "model_v1")),
            patch.object(
                runner,
                "record_pfsp_result",
                side_effect=lambda cur, opp, won, draw: recorded.append((cur, opp, won, draw)),
            ),
        ):
            runner.run_game(0)
            runner.run_game(1)
            fake_state.winner = 2
            runner.run_game(1)
            fake_state.winner = None  # Draw
            runner.run_game(2)

        assert recorded == [
            ("model_v2", "model_v1", True, False),
            ("model_v2", "model_v1", False, False),
            ("model_v2", "model_v1", True, False),
            ("model_v2", "model_v1", False, True),
        ]

    def test_mixed_opponent_init_rejects_empty_nan_negative_and_unknown_mix(self) -> None:
        """Invalid opponent mixes (empty, all-zero, negative, NaN, unknown) must raise ValueError."""
        cfg = SelfplayConfig(board_type="hex8", num_players=2)

        with pytest.raises(ValueError, match="opponent"):
            MixedOpponentSelfplayRunner(cfg, opponent_mix={})

        with pytest.raises(ValueError, match="opponent"):
            MixedOpponentSelfplayRunner(cfg, opponent_mix={"random": 0.0})

        with pytest.raises(ValueError, match=r"probability|weight"):
            MixedOpponentSelfplayRunner(cfg, opponent_mix={"random": -0.2, "heuristic": 1.0})

        with pytest.raises(ValueError, match=r"probability|weight|finite"):
            MixedOpponentSelfplayRunner(cfg, opponent_mix={"random": float("nan"), "heuristic": 1.0})

        with pytest.raises(ValueError, match="Unknown opponent"):
            MixedOpponentSelfplayRunner(cfg, opponent_mix={"nonexistent_bot": 1.0})

    def test_get_opponent_mix_for_board_normalizes_board_type_case_and_enum(self) -> None:
        """get_opponent_mix_for_board must normalize BoardType enum and mixed-case/whitespace strings."""
        from_enum = MixedOpponentSelfplayRunner.get_opponent_mix_for_board(
            BoardType.SQUARE8, num_players=2
        )
        from_upper = MixedOpponentSelfplayRunner.get_opponent_mix_for_board(
            " SQUARE8 ", num_players=2
        )
        from_str = MixedOpponentSelfplayRunner.get_opponent_mix_for_board(
            "square8", num_players=2
        )
        assert from_enum == from_str
        assert from_upper == from_str
        assert from_upper["heuristic"] == pytest.approx(0.30)

    def test_select_opponent_for_game_respects_config_seed_deterministically(self) -> None:
        """Seeded runners must produce identical opponent sequences immune to global random state."""
        cfg1 = SelfplayConfig(board_type="hex8", num_players=2, seed=12345)
        cfg2 = SelfplayConfig(board_type="hex8", num_players=2, seed=12345)
        runner1 = MixedOpponentSelfplayRunner(cfg1)
        runner2 = MixedOpponentSelfplayRunner(cfg2)

        random.seed(999)
        seq1 = [runner1.select_opponent_for_game() for _ in range(15)]
        random.seed(1)
        seq2 = [runner2.select_opponent_for_game() for _ in range(15)]

        assert seq1 == seq2

    def test_get_move_for_opponent_sets_mcts_and_random_player_number(self) -> None:
        """Opponent MCTS and random AIs must have player_number synced to current_player."""
        cfg = SelfplayConfig(board_type="hex8", num_players=3)
        runner = MixedOpponentSelfplayRunner(cfg, opponent_mix={"mcts": 0.5, "random": 0.5})

        observed_mcts_players: list[int] = []
        observed_random_players: list[int] = []

        class StubAI:
            def __init__(self, log: list[int]) -> None:
                self.player_number = 1
                self._log = log

            def select_move(self, _state: object) -> str:
                self._log.append(self.player_number)
                return f"move_p{self.player_number}"

        runner._mcts_ai = StubAI(observed_mcts_players)
        runner._random_ai = StubAI(observed_random_players)

        state = SimpleNamespace(current_player=2)
        assert runner._get_move_for_opponent("mcts", state, 2) == "move_p2"
        assert runner._get_move_for_opponent("random", state, 3) == "move_p3"
        assert observed_mcts_players == [2]
        assert observed_random_players == [3]

    def test_setup_respects_use_gpu_false_and_config_simulation_budget(self) -> None:
        """setup() must pass device='cpu' when use_gpu=False and forward simulation_budget to MCTS."""
        cfg = SelfplayConfig(
            board_type="hex8",
            num_players=2,
            use_gpu=False,
            device=None,
            simulation_budget=64,
        )
        runner = MixedOpponentSelfplayRunner(cfg, opponent_mix={"mcts": 1.0})

        with (
            patch("app.training.selfplay_runner.SelfplayRunner.setup"),
            patch("app.ai.factory.create_mcts") as mock_create_mcts,
            patch.object(runner, "_get_model_path", return_value=None),
        ):
            mock_create_mcts.return_value.neural_net.model.num_players = 2
            runner.setup()

        assert mock_create_mcts.call_count == 2
        for call in mock_create_mcts.call_args_list:
            assert call.kwargs["device"] == "cpu"
            assert call.kwargs["simulation_budget"] == 64

    def test_run_game_filters_non_finite_move_probs_and_handles_mcts_fallback(self) -> None:
        """run_game filters NaN/Inf from move_probs and handles Player 1 MCTS errors cleanly."""
        cfg = SelfplayConfig(board_type="hex8", num_players=2, max_moves=2)
        runner = MixedOpponentSelfplayRunner(cfg, opponent_mix={"random": 1.0})

        state0 = SimpleNamespace(game_status=GameStatus.ACTIVE, current_player=1, winner=None)
        state1 = SimpleNamespace(game_status=GameStatus.COMPLETED, current_player=2, winner=1)

        p1_mcts = MagicMock()
        p1_mcts.select_move.return_value = "m_good"
        p1_mcts.get_visit_distribution.return_value = (
            ["m_good", "m_nan", "m_inf"],
            [0.8, float("nan"), float("inf")],
        )
        runner._network_mcts = p1_mcts
        runner._engine = MagicMock()
        runner._engine.apply_move.return_value = state1

        with (
            patch("app.training.initial_state.create_initial_state", return_value=state0),
            patch("app.training.mcts_labeling.build_move_key", side_effect=str),
            patch.object(runner, "_get_pfsp_context", return_value=(None, None)),
        ):
            res = runner.run_game(0)

        assert res.num_moves == 1
        assert res.move_probs == [{"m_good": 0.8}]
        assert res.duration_ms >= 0.0
