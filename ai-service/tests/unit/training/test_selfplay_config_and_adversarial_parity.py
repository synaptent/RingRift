"""Regression tests for Wave 42: selfplay_config.py and adversarial_positions.py.

Covers verified bugs in:
- selfplay_config.py:
  1. parse_selfplay_args([]) overwriting simulation_budget=800 and difficulty=8 with None
  2. parse_selfplay_args --opponent-mix accepting NaN, Inf, negative, empty-key, and zero-sum weights
  3. SelfplayConfig.from_dict crashing on extra keys & case-sensitive output_format
  4. SelfplayConfig.is_heterogeneous_game false positive on engine aliases & false negative on partial overrides
  5. SelfplayConfig.get_player_ai_config returning aliased internal dict & invalid num_players/temperature
- adversarial_positions.py:
  6. PositionEvaluator.evaluate_uncertainty returning hardcoded 0.0 for single-model evaluation
  7. AdversarialGenerator.generate -> save_positions crashing on np.int64 in move_history
  8. save_positions / load_positions silently dropping ground_truth_value and ground_truth_policy
  9. hex8 (8x8 instead of 9x9) and hexagonal (11x11 instead of 25x25) board sizes + 4p channel drop
  10. AdversarialGenerator.generate(num_positions=0) falling back to 100 instead of returning []
  11. _generate_perturbation_based(count=1) computing count // 2 == 0 and returning []
  12. _generate_random_position crashing when min_game_length > max_game_length & _perturb_position when max_perturbations == 0
  13. generate_adversarial_training_data returning NaN avg_difficulty on empty positions & _generate_replay_based min_game_length=2 handling
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from app.training.adversarial_positions import (
    AdversarialConfig,
    AdversarialGenerator,
    AdversarialPosition,
    AdversarialStrategy,
    PositionEvaluator,
    generate_adversarial_training_data,
)
from app.training.selfplay_config import (
    OutputFormat,
    SelfplayConfig,
    parse_selfplay_args,
)

# =============================================================================
# selfplay_config.py regression tests
# =============================================================================


class TestSelfplayConfigParity:
    def test_parse_selfplay_args_preserves_default_budget_and_difficulty(self) -> None:
        config = parse_selfplay_args([])
        assert config.simulation_budget == 800
        assert config.get_effective_budget() == 800
        assert config.difficulty == 8

    def test_parse_selfplay_args_rejects_invalid_opponent_mix_weights(self) -> None:
        for bad_mix in (
            "random:nan,heuristic:0.5",
            "random:inf,heuristic:0.5",
            "random:-0.5,heuristic:1.0",
            ":0.5,heuristic:0.5",
            "random:0,heuristic:0",
        ):
            config = parse_selfplay_args(["--mixed-opponents", "--opponent-mix", bad_mix])
            assert config.opponent_mix is None, f"Should reject bad opponent mix: {bad_mix}"

    def test_from_dict_ignores_unknown_keys_and_normalizes_output_format(self) -> None:
        config = SelfplayConfig.from_dict(
            {
                "board_type": "hex8",
                "num_players": 2,
                "output_format": "  JSONL ",
                "legacy_removed_field": 123,
                "config_key": "hex8_2p",
            }
        )
        assert config.board_type == "hex8"
        assert config.output_format == OutputFormat.JSONL

    def test_is_heterogeneous_game_normalizes_aliases_and_checks_all_players(self) -> None:
        # Same engine via alias must NOT be treated as heterogeneous
        same_engine_cfg = SelfplayConfig(
            num_players=2,
            engine_mode="gumbel-mcts",
            player_ai_configs={
                1: {"engine": "gumbel-mcts", "budget": 200},
                2: {"engine": "gumbel", "budget": 200},
            },
        )
        assert same_engine_cfg.is_heterogeneous_game() is False

        # Partial override (player 1 heuristic, player 2 falls back to global gumbel-mcts)
        partial_override_cfg = SelfplayConfig(
            num_players=2,
            engine_mode="gumbel-mcts",
            player_ai_configs={
                1: {"engine": "heuristic", "difficulty": 5},
            },
        )
        assert partial_override_cfg.is_heterogeneous_game() is True

    def test_get_player_ai_config_returns_copy_and_validates_core_bounds(self) -> None:
        cfg = SelfplayConfig(
            player_ai_configs={1: {"engine": "gumbel-mcts", "budget": 200}},
        )
        returned = cfg.get_player_ai_config(1)
        returned["budget"] = 9999
        assert cfg.player_ai_configs is not None
        assert cfg.player_ai_configs[1]["budget"] == 200

        with pytest.raises(ValueError, match="num_players"):
            SelfplayConfig(num_players=1)

        with pytest.raises(ValueError, match="temperature"):
            SelfplayConfig(temperature=float("nan"))

        with pytest.raises(ValueError, match="temperature"):
            SelfplayConfig(temperature=-0.1)


# =============================================================================
# adversarial_positions.py regression tests
# =============================================================================


class TestAdversarialPositionsParity:
    def test_single_model_evaluate_uncertainty_computes_policy_entropy(self) -> None:
        torch = pytest.importorskip("torch")

        class UniformModel:
            def __call__(self, x):
                batch = x.shape[0]
                return torch.zeros((batch, 16)), torch.tensor([[0.5]])

        evaluator = PositionEvaluator(model_paths=[])
        evaluator.models = [UniformModel()]

        features = np.zeros((5, 8, 8), dtype=np.float32)
        uncertainty, policy, value = evaluator.evaluate_uncertainty(features)

        # Uniform 16-action policy has maximal normalized entropy == 1.0 (not hardcoded 0.0!)
        assert isinstance(uncertainty, float)
        assert uncertainty > 0.99
        assert len(policy) == 16
        assert value == pytest.approx(0.5)

    def test_generated_positions_save_and_load_without_np_int64_crash(
        self, tmp_path: Path
    ) -> None:
        cfg = AdversarialConfig(
            num_positions=3,
            strategies=[AdversarialStrategy.UNCERTAINTY],
            min_uncertainty=0.0,
        )
        gen = AdversarialGenerator(config=cfg)
        positions = gen.generate(num_positions=3, board_type="square8", num_players=2)
        assert len(positions) == 3

        out_path = tmp_path / "adv.json"
        gen.save_positions(positions, out_path)
        loaded = AdversarialGenerator.load_positions(out_path)
        assert len(loaded) == len(positions)
        assert loaded[0].board_state.shape == (8, 8)

    def test_save_and_load_preserves_ground_truth_labels(self, tmp_path: Path) -> None:
        policy = np.array([0.1, 0.7, 0.2], dtype=np.float32)
        pos = AdversarialPosition(
            position_id="gt_001",
            board_type="hex8",
            num_players=2,
            board_state=np.zeros((9, 9), dtype=np.int8),
            move_history=[{"position": [4, 4], "player": 0}],
            strategy=AdversarialStrategy.REPLAY,
            difficulty_score=0.8,
            uncertainty_score=0.6,
            disagreement_score=0.1,
            ground_truth_value=0.75,
            ground_truth_policy=policy,
            created_at="2026-01-01T00:00:00Z",
        )

        out_path = tmp_path / "gt.json"
        gen = AdversarialGenerator()
        gen.save_positions([pos], out_path)
        loaded = AdversarialGenerator.load_positions(out_path)

        assert len(loaded) == 1
        assert loaded[0].ground_truth_value == pytest.approx(0.75)
        assert loaded[0].ground_truth_policy is not None
        assert np.allclose(loaded[0].ground_truth_policy, policy)

    def test_hex8_hexagonal_board_sizes_and_4p_feature_channels(self) -> None:
        gen = AdversarialGenerator()
        hex8_board, _ = gen._generate_random_position("hex8", num_players=2)
        assert hex8_board is not None
        assert hex8_board.shape == (9, 9)

        hex_full_board, _ = gen._generate_random_position("hexagonal", num_players=2)
        assert hex_full_board is not None
        assert hex_full_board.shape == (25, 25)

        reconstructed_hex8 = gen._reconstruct_board("hex8", 2, [{"position": [8, 8], "player": 0}])
        assert reconstructed_hex8 is not None
        assert reconstructed_hex8.shape == (9, 9)
        assert reconstructed_hex8[8, 8] == 1

        # 4-player board must encode player 4 (value 4) in features rather than dropping it
        board_4p = np.zeros((8, 8), dtype=np.int8)
        board_4p[0, 0] = 4
        features_4p = gen._state_to_features(board_4p, "square8")
        assert features_4p.shape[0] >= 5
        assert features_4p[4, 0, 0] == 1.0

    def test_generate_zero_positions_returns_empty_not_default_100(self) -> None:
        cfg = AdversarialConfig(
            num_positions=100,
            strategies=[AdversarialStrategy.UNCERTAINTY],
            min_uncertainty=0.0,
        )
        gen = AdversarialGenerator(config=cfg)
        assert gen.generate(num_positions=0) == []
        assert gen.generate(num_positions=-5) == []

    def test_generate_perturbation_based_with_count_one_generates_position(self) -> None:
        cfg = AdversarialConfig(
            num_positions=1,
            strategies=[AdversarialStrategy.PERTURBATION],
            min_uncertainty=0.0,
        )
        gen = AdversarialGenerator(config=cfg)
        positions = gen._generate_perturbation_based(1, "square8", 2)
        assert len(positions) == 1

    def test_random_position_and_perturbation_handle_extreme_config_bounds(self) -> None:
        cfg = AdversarialConfig(
            min_game_length=50,
            max_game_length=10,
            max_perturbations=0,
        )
        gen = AdversarialGenerator(config=cfg)

        board, history = gen._generate_random_position("square8", num_players=2)
        assert board is not None
        assert len(history) <= 10

        perturbed = gen._perturb_position(board.copy(), "square8")
        assert perturbed is not None
        assert np.array_equal(perturbed, board)

    def test_generate_adversarial_training_data_empty_avg_difficulty_and_short_replay(
        self, tmp_path: Path
    ) -> None:
        # Empty generation must produce finite 0.0 avg_difficulty (not NaN)
        out_path = tmp_path / "empty_adv.json"
        stats = generate_adversarial_training_data(
            model_paths=[],
            game_db_path=tmp_path / "missing.db",
            output_path=out_path,
            num_positions=0,
        )
        assert stats["num_generated"] == 0
        assert math.isfinite(stats["avg_difficulty"])
        assert stats["avg_difficulty"] == 0.0

        # Replay DB with short 4-move game and min_game_length=2 must sample without skipping
        db_path = tmp_path / "games.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                status TEXT,
                board_type TEXT,
                num_players INTEGER,
                move_history TEXT,
                winner INTEGER,
                created_at TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO games VALUES (
                'g_short_001', 'completed', 'square8', 2,
                '[{"position": [0, 0], "player": 0}, {"position": [0, 1], "player": 1}, {"position": [1, 0], "player": 0}, {"position": [1, 1], "player": 1}]',
                1, '2026-01-01T00:00:00Z'
            )
            """
        )
        conn.commit()
        conn.close()

        replay_gen = AdversarialGenerator(
            config=AdversarialConfig(
                num_positions=2,
                strategies=[AdversarialStrategy.REPLAY],
                min_game_length=2,
            ),
            game_db_path=db_path,
        )
        replay_positions = replay_gen._generate_replay_based(2, "square8", 2)
        assert len(replay_positions) >= 1
        assert replay_positions[0].strategy == AdversarialStrategy.REPLAY
