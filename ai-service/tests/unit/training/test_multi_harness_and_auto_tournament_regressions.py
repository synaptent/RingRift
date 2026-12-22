"""Regression tests for multi_harness_gauntlet.py and auto_tournament.py."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.ai.harness.base_harness import HarnessType, ModelType
from app.training.auto_tournament import (
    AutoTournamentPipeline,
    RegisteredModel,
    calculate_binomial_p_value,
    calculate_elo_change,
    expected_score,
)
from app.training.model_versioning import ModelMetadata
from app.training.multi_harness_gauntlet import (
    EloRating,
    HarnessConfig,
    MultiHarnessGauntlet,
    NNUEEvaluationProfile,
    evaluate_nnue_model,
    get_compatible_harnesses_for_model,
    is_harness_compatible,
)


class TestMultiHarnessGauntletRegressions:
    def test_evaluate_nnue_model_does_not_crash_when_all_harnesses_fail(self, tmp_path):
        """When all harnesses fail, best_elo must stay numeric (0.0) so logging never raises TypeError."""
        model_path = tmp_path / "nnue_hex8_2p.pt"
        model_path.write_bytes(b"stub")

        async def failing_eval(self, **_kwargs):
            raise RuntimeError("harness failed")

        with patch.object(MultiHarnessGauntlet, "_evaluate_single_harness", failing_eval):
            result = asyncio.run(
                evaluate_nnue_model(model_path, board_type="hex8", num_players=2)
            )
        assert result.best_harness is None
        assert result.best_elo == 0.0

    def test_evaluate_model_ignores_nan_elo_when_selecting_best_harness(self, tmp_path):
        """A NaN Elo rating from one harness must not beat a finite harness rating."""
        model_path = tmp_path / "model.pth"
        model_path.write_bytes(b"stub")
        gauntlet = MultiHarnessGauntlet()

        async def fake_eval(self, harness, **_kwargs):
            if harness == HarnessType.GUMBEL_MCTS:
                return EloRating(elo=float("nan"), games_played=10, wins=5, losses=5, draws=0, win_rate=0.5)
            return EloRating(elo=1420.0, games_played=10, wins=7, losses=3, draws=0, win_rate=0.7)

        with patch.object(MultiHarnessGauntlet, "_evaluate_single_harness", fake_eval):
            result = asyncio.run(
                gauntlet.evaluate_model(
                    model_path=model_path,
                    model_type=ModelType.NEURAL_NET,
                    board_type="hex8",
                    num_players=2,
                    harnesses=[HarnessType.GUMBEL_MCTS, HarnessType.POLICY_ONLY],
                )
            )
        assert result.best_harness == HarnessType.POLICY_ONLY
        assert result.best_elo == pytest.approx(1420.0)

    def test_evaluate_all_harnesses_respects_baseline_count_and_minimum_one_game(self, tmp_path):
        """games_per_harness=1 must pass >=1 game per baseline (not 0), scaling by len(baselines)."""
        model_path = tmp_path / "model.pth"
        model_path.write_bytes(b"stub")
        gauntlet = MultiHarnessGauntlet(default_baselines=["random", "heuristic", "mcts_light"])

        seen_games: list[int] = []

        async def fake_eval_model(self, **_kwargs):
            seen_games.append(self.default_games_per_baseline)
            from app.training.multi_harness_gauntlet import MultiHarnessResult
            return MultiHarnessResult(model_path=str(model_path), board_type="hex8", num_players=2)

        with patch.object(MultiHarnessGauntlet, "evaluate_model", fake_eval_model):
            asyncio.run(
                gauntlet.evaluate_all_harnesses(
                    model_path=model_path,
                    board_type="hex8",
                    num_players=2,
                    games_per_harness=1,
                    register_with_elo=False,
                )
            )
        assert seen_games == [1]

    def test_compatibility_helpers_recognize_neural_net_enum_value(self):
        """model_type='neural_net' (ModelType.NEURAL_NET.value) must map to 'nn', not 'nnue'."""
        nn_list = get_compatible_harnesses_for_model("nn")
        neural_net_list = get_compatible_harnesses_for_model("neural_net")
        assert neural_net_list == nn_list
        assert is_harness_compatible("policy_only", "neural_net") == is_harness_compatible("policy_only", "nn")

    def test_evaluate_single_harness_rejects_all_unknown_baselines(self, tmp_path):
        """Passing only unknown baseline names must raise ValueError instead of empty gauntlet run."""
        model_path = tmp_path / "model.pth"
        model_path.write_bytes(b"stub")
        gauntlet = MultiHarnessGauntlet()
        cfg = HarnessConfig(
            harness_type=HarnessType.POLICY_ONLY,
            baselines=["nonexistent_baseline_xyz"],
        )
        with pytest.raises(ValueError, match="baseline"):
            asyncio.run(
                gauntlet._evaluate_single_harness(
                    model_path=model_path,
                    model_type=ModelType.NEURAL_NET,
                    board_type="hex8",
                    num_players=2,
                    harness=HarnessType.POLICY_ONLY,
                    config=cfg,
                )
            )

    def test_nnue_profile_get_harness_config_copies_baselines(self):
        """Mutating returned HarnessConfig.baselines must not mutate profile.baselines."""
        profile = NNUEEvaluationProfile(baselines=["random", "heuristic"])
        cfg = profile.get_harness_config(HarnessType.MINIMAX)
        cfg.baselines.append("mcts_light")
        assert profile.baselines == ["random", "heuristic"]


class TestAutoTournamentRegressions:
    def test_calculate_binomial_p_value_handles_large_trials_without_overflow(self):
        """Large trial counts (n >= 1100) must not crash with OverflowError: int too large."""
        p_equal = calculate_binomial_p_value(successes=550, trials=1100, null_probability=0.5)
        assert math.isfinite(p_equal)
        assert 0.45 <= p_equal <= 0.55

        p_strong = calculate_binomial_p_value(successes=650, trials=1100, null_probability=0.5)
        assert math.isfinite(p_strong)
        assert 0.0 <= p_strong < 1e-6

        # Boundary checks
        assert calculate_binomial_p_value(0, 10) == pytest.approx(1.0)
        assert calculate_binomial_p_value(11, 10) == pytest.approx(0.0)
        assert calculate_binomial_p_value(5, 10, null_probability=0.0) == pytest.approx(0.0)
        assert calculate_binomial_p_value(10, 10, null_probability=1.0) == pytest.approx(1.0)

    def test_expected_score_and_elo_change_handle_extreme_rating_diffs(self):
        """Extreme Elo differences must not raise OverflowError."""
        e = expected_score(0.0, 200000.0)
        assert e == pytest.approx(0.0)
        new_a, new_b = calculate_elo_change(0.0, 200000.0, score_a=1.0)
        assert math.isfinite(new_a) and math.isfinite(new_b)

    def test_registered_model_from_dict_does_not_mutate_input_dict(self):
        """RegisteredModel.from_dict must not mutate the caller's dict in place."""
        meta = ModelMetadata(model_class="M", architecture_version="v1.0.0", checksum="abc")
        payload = {
            "model_id": "m1",
            "model_path": "/tmp/m1.pth",
            "metadata": meta.to_dict(),
            "elo_rating": 1500.0,
        }
        m1 = RegisteredModel.from_dict(payload)
        m2 = RegisteredModel.from_dict(payload)
        assert isinstance(payload["metadata"], dict)
        assert m1.model_id == m2.model_id

    def test_register_model_does_not_deduplicate_empty_checksum_and_preserves_zero_elo(self, tmp_path):
        """Empty checksum '' must not collide distinct models; initial_elo=0.0 must not become 1500."""
        models_dir = tmp_path / "models"
        results_dir = tmp_path / "results"
        models_dir.mkdir()
        p1 = models_dir / "a.pth"
        p2 = models_dir / "b.pth"
        p1.write_bytes(b"a")
        p2.write_bytes(b"b")

        pipeline = AutoTournamentPipeline(str(models_dir), str(results_dir))
        m1 = ModelMetadata(model_class="M", architecture_version="v1.0.0", checksum="")
        m2 = ModelMetadata(model_class="M", architecture_version="v2.0.0", checksum="")

        id1 = pipeline.register_model(str(p1), metadata=m1, initial_elo=0.0)
        id2 = pipeline.register_model(str(p2), metadata=m2, initial_elo=1600.0)
        assert id1 != id2
        assert pipeline.get_model(id1).elo_rating == pytest.approx(0.0)  # type: ignore[union-attr]

    def test_run_tournament_deduplicates_participants_and_counts_actual_games(self, tmp_path):
        """Duplicate participant IDs must not pit a model against itself; games_played uses actual games."""
        models_dir = tmp_path / "models"
        results_dir = tmp_path / "results"
        models_dir.mkdir()
        p1 = models_dir / "a.pth"
        p2 = models_dir / "b.pth"
        p1.write_bytes(b"a")
        p2.write_bytes(b"b")

        pipeline = AutoTournamentPipeline(str(models_dir), str(results_dir))
        id1 = pipeline.register_model(
            str(p1), metadata=ModelMetadata(model_class="M", architecture_version="v1", checksum="c1")
        )
        id2 = pipeline.register_model(
            str(p2), metadata=ModelMetadata(model_class="M", architecture_version="v2", checksum="c2")
        )

        # Duplicate single participant must fail with < 2 unique participants
        with pytest.raises(ValueError, match="at least 2"):
            pipeline.run_tournament(participants=[id1, id1], games_per_match=4)

        # Mock Tournament returning fewer actual games (3) than requested (10)
        class _FakeTournament:
            def __init__(self, **_kwargs):
                self.ratings = {"A": 1500.0, "B": 1500.0}
                self.victory_reasons = {"territory": 2, "draw": 1}

            def run(self):
                self.ratings["A"] = 1516.0
                self.ratings["B"] = 1484.0
                return {"A": 2, "B": 0, "Draw": 1}

        with patch("app.training.auto_tournament.Tournament", _FakeTournament):
            pipeline.run_tournament(participants=[id1, id2, id1], games_per_match=10)

        # Must only have played 1 matchup of 3 actual games
        assert pipeline.get_model(id1).games_played == 3  # type: ignore[union-attr]
        assert pipeline.get_model(id2).games_played == 3  # type: ignore[union-attr]
