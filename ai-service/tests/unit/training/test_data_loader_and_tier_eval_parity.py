"""Regression tests for data_loader_factory.py and tier_eval_runner.py parity/integrity fixes."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from app.models import AIType, BoardType, GameStatus
from app.training import (
    data_loader_factory as dlf,
    tier_eval_runner as ter,
)
from app.training.data_loader_factory import (
    DataLoaderConfig,
    compute_curriculum_file_weights,
    compute_num_workers,
    create_standard_loaders,
    infer_config_key_from_path,
)
from app.training.tier_eval_config import TierEvaluationConfig, TierOpponentConfig
from app.training.tier_eval_runner import (
    MatchupStats,
    TierEvaluationResult,
    _play_matchup,
    run_tier_evaluation,
)


class _DummyDataset(Dataset):
    """Minimal in-memory dataset for deterministic split and sampler tests."""

    def __init__(self, size: int, sample_weights: np.ndarray | None = None) -> None:
        self._size = size
        self.sample_weights = sample_weights
        self.has_multi_player_values = False
        self.spatial_shape = (8, 8)

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor([float(idx)]), torch.tensor(0.0)


class TestDataLoaderFactoryParityFixes:
    """Regression tests covering live bugs in app/training/data_loader_factory.py."""

    def test_create_standard_loaders_is_deterministic_with_seed_and_handles_single_sample(
        self, tmp_path: Path
    ) -> None:
        """random_split must use config.seed generator; 1-sample dataset must not crash with train_size=0."""
        dummy_npz = tmp_path / "dummy.npz"
        dummy_npz.write_bytes(b"")

        # 1) Determinism independent of global torch RNG state
        with patch.object(dlf, "RingRiftDataset", side_effect=lambda *a, **kw: _DummyDataset(20)):
            torch.manual_seed(111)
            res1 = create_standard_loaders(DataLoaderConfig(seed=42, num_workers=0), str(dummy_npz))
            torch.manual_seed(999)
            res2 = create_standard_loaders(DataLoaderConfig(seed=42, num_workers=0), str(dummy_npz))

        assert res1.train_loader is not None and res2.train_loader is not None
        assert list(res1.train_loader.dataset.indices) == list(res2.train_loader.dataset.indices)
        assert list(res1.val_loader.dataset.indices) == list(res2.val_loader.dataset.indices)

        # 2) Single-sample dataset must not crash DataLoader with num_samples=0
        with patch.object(dlf, "RingRiftDataset", side_effect=lambda *a, **kw: _DummyDataset(1)):
            res_one = create_standard_loaders(DataLoaderConfig(seed=42, num_workers=0), str(dummy_npz))
        assert res_one.train_size == 1
        assert res_one.val_size == 0
        assert res_one.train_loader is not None
        assert res_one.val_loader is None

    def test_create_standard_loaders_passes_num_workers_in_non_distributed_mode(
        self, tmp_path: Path
    ) -> None:
        """Non-distributed DataLoaders must honor computed num_workers."""
        dummy_npz = tmp_path / "dummy.npz"
        dummy_npz.write_bytes(b"")

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(dlf, "RingRiftDataset", side_effect=lambda *a, **kw: _DummyDataset(20)),
        ):
            os.environ.pop("RINGRIFT_DATALOADER_WORKERS", None)
            res = create_standard_loaders(
                DataLoaderConfig(distributed=False, num_workers=2),
                str(dummy_npz),
            )

        assert res.num_workers == 2
        assert res.train_loader is not None and res.train_loader.num_workers == 2
        assert res.val_loader is not None and res.val_loader.num_workers == 2

    def test_create_standard_loaders_sanitizes_nan_and_zero_sample_weights(
        self, tmp_path: Path
    ) -> None:
        """NaN, negative, Inf, or all-zero sample_weights must not break WeightedRandomSampler."""
        dummy_npz = tmp_path / "dummy.npz"
        dummy_npz.write_bytes(b"")
        bad_weights = np.array([float("nan"), -2.0, 0.0, float("inf"), float("-inf")] * 4, dtype=np.float32)

        with patch.object(
            dlf,
            "WeightedRingRiftDataset",
            side_effect=lambda *a, **kw: _DummyDataset(20, sample_weights=bad_weights),
        ):
            res = create_standard_loaders(
                DataLoaderConfig(sampling_weights="quality", num_workers=0, batch_size=4),
                str(dummy_npz),
            )

        assert res.train_sampler is not None
        sampled = list(res.train_sampler)
        assert len(sampled) == res.train_size

    def test_compute_num_workers_handles_invalid_env_and_rejects_negative_config(self) -> None:
        """Negative config_num_workers raises ValueError; invalid/negative env falls back safely."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RINGRIFT_DATALOADER_WORKERS", None)
            with pytest.raises(ValueError, match="num_workers"):
                compute_num_workers(-1)

        with patch.dict(os.environ, {"RINGRIFT_DATALOADER_WORKERS": "not_an_int"}):
            assert compute_num_workers(2) == 2

        with patch.dict(os.environ, {"RINGRIFT_DATALOADER_WORKERS": "-3"}):
            assert compute_num_workers(2) >= 0

    def test_compute_curriculum_file_weights_sanitizes_non_finite_and_non_positive_weights(
        self,
    ) -> None:
        """Invalid default_weight raises ValueError; bad curriculum weights fall back to default."""
        with pytest.raises(ValueError, match="default_weight"):
            compute_curriculum_file_weights(["/a/hex8_2p.npz"], {}, default_weight=0.0)
        with pytest.raises(ValueError, match="default_weight"):
            compute_curriculum_file_weights(["/a/hex8_2p.npz"], {}, default_weight=float("nan"))

        weights = {
            "hex8_2p": float("nan"),
            "square8_2p": -1.5,
            "square8_4p": 0.0,
            "hexagonal_3p": float("inf"),
        }
        paths = [
            "/a/hex8_2p.npz",
            "/a/square8_2p.npz",
            "/a/square8_4p.npz",
            "/a/hexagonal_3p.npz",
        ]
        result = compute_curriculum_file_weights(paths, weights, default_weight=1.0)
        for p in paths:
            assert result[p] == pytest.approx(1.0)

    def test_data_loader_config_validates_numeric_bounds(self) -> None:
        """DataLoaderConfig must reject non-positive batch/policy/world sizes and invalid rank/workers."""
        with pytest.raises(ValueError, match="batch_size"):
            DataLoaderConfig(batch_size=0)
        with pytest.raises(ValueError, match="policy_size"):
            DataLoaderConfig(policy_size=0)
        with pytest.raises(ValueError, match="world_size"):
            DataLoaderConfig(world_size=0)
        with pytest.raises(ValueError, match="rank"):
            DataLoaderConfig(rank=-1, world_size=2)
        with pytest.raises(ValueError, match="rank"):
            DataLoaderConfig(rank=2, world_size=2)
        with pytest.raises(ValueError, match="num_workers"):
            DataLoaderConfig(num_workers=-1)

    def test_infer_config_key_rejects_invalid_player_counts_and_prefix_tokens(self) -> None:
        """infer_config_key_from_path must reject 0p/1p/9p and non-boundary tokens like 2pt."""
        assert infer_config_key_from_path("/data/hex8_0p.npz") is None
        assert infer_config_key_from_path("/data/hex8_9p.npz") is None
        assert infer_config_key_from_path("/data/hex8_2pt_test.npz") is None


class TestTierEvalRunnerParityFixes:
    """Regression tests covering live bugs in app/training/tier_eval_runner.py."""

    @staticmethod
    def _make_tier_config(**overrides: object) -> TierEvaluationConfig:
        base: dict[str, object] = {
            "tier_name": "TEST_TIER",
            "display_name": "Test Tier",
            "board_type": BoardType.SQUARE8,
            "num_players": 2,
            "num_games": 4,
            "candidate_difficulty": 1,
            "time_budget_ms": 0,
            "opponents": [
                TierOpponentConfig(
                    id="baseline_opp",
                    description="Baseline",
                    difficulty=1,
                    ai_type=AIType.RANDOM,
                    role="baseline",
                )
            ],
            "min_win_rate_vs_baseline": 0.7,
            "max_regression_vs_previous_tier": None,
            "promotion_confidence": 0.95,
        }
        base.update(overrides)
        return TierEvaluationConfig(**base)  # type: ignore[arg-type]

    def test_play_matchup_respects_explicit_zero_opponent_games(self) -> None:
        """opponent.games == 0 must play 0 games, not fall back to tier_config.num_games."""
        opp = TierOpponentConfig(
            id="disabled_opp",
            description="Disabled",
            difficulty=1,
            ai_type=AIType.RANDOM,
            role="baseline",
        )
        # The config refuses 0 on creation; the runner must still not replace it.
        object.__setattr__(opp, "games", 0)
        cfg = self._make_tier_config(num_games=5, opponents=[opp])
        stats = _play_matchup(cfg, opp, base_seed=42)
        assert stats.games == 0

    def test_play_matchup_closes_recorder_on_ai_no_move_and_exception(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """UnifiedGameRecorder.__exit__ must be called on ai_no_move break and step exceptions."""
        opp = TierOpponentConfig(
            id="opp",
            description="Opp",
            difficulty=1,
            ai_type=AIType.RANDOM,
            role="baseline",
            games=1,
        )
        cfg = self._make_tier_config(num_games=1, opponents=[opp])

        fake_recorders: list[MagicMock] = []

        class _FakeRecorder:
            def __init__(self, *args: object, **kwargs: object) -> None:
                self.mock = MagicMock()
                fake_recorders.append(self.mock)

            def __enter__(self) -> _FakeRecorder:
                self.mock.enter()
                return self

            def __exit__(self, *args: object) -> None:
                self.mock.exit(*args)

            def add_move(self, *args: object, **kwargs: object) -> None:
                self.mock.add_move()

            def finalize(self, *args: object, **kwargs: object) -> None:
                self.mock.finalize()

        fake_env = MagicMock()
        fake_state = MagicMock(current_player=1, game_status=GameStatus.ACTIVE, winner=None)
        fake_env.reset.return_value = fake_state

        # Case 1: ai_no_move break
        fake_ai = MagicMock()
        fake_ai.select_move.return_value = None
        monkeypatch.setattr(ter, "make_env", lambda _c: fake_env)
        monkeypatch.setattr(ter, "_create_ladder_ai_instance", lambda **kw: fake_ai)
        monkeypatch.setattr(ter.GameEngine, "get_phase_requirement", staticmethod(lambda _s, _p: None))

        with (
            patch("app.db.unified_recording.UnifiedGameRecorder", _FakeRecorder),
            patch("app.db.unified_recording.is_recording_enabled", return_value=True),
        ):
            stats = _play_matchup(cfg, opp, base_seed=1, recording_config=object())

        assert stats.victory_reasons.get("ai_no_move") == 1
        assert len(fake_recorders) == 1
        fake_recorders[0].exit.assert_called_once()

        # Case 2: env.step raises RuntimeError
        fake_ai.select_move.return_value = MagicMock()
        fake_env.step.side_effect = RuntimeError("engine crash")
        with (
            patch("app.db.unified_recording.UnifiedGameRecorder", _FakeRecorder),
            patch("app.db.unified_recording.is_recording_enabled", return_value=True),
            pytest.raises(RuntimeError, match="engine crash"),
        ):
            _play_matchup(cfg, opp, base_seed=1, recording_config=object())

        assert len(fake_recorders) == 2
        fake_recorders[1].exit.assert_called_once()

    def test_play_matchup_closes_recorder_even_if_finalize_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """UnifiedGameRecorder.__exit__ must still run if finalize() raises OSError."""
        opp = TierOpponentConfig(
            id="opp",
            description="Opp",
            difficulty=1,
            ai_type=AIType.RANDOM,
            role="baseline",
            games=1,
        )
        cfg = self._make_tier_config(num_games=1, opponents=[opp])

        exit_mock = MagicMock()

        class _ExplodingFinalizeRecorder:
            def __init__(self, *args: object, **kwargs: object) -> None:
                pass

            def __enter__(self) -> _ExplodingFinalizeRecorder:
                return self

            def __exit__(self, *args: object) -> None:
                exit_mock(*args)

            def add_move(self, *args: object, **kwargs: object) -> None:
                pass

            def finalize(self, *args: object, **kwargs: object) -> None:
                raise OSError("disk full")

        fake_env = MagicMock()
        init_state = MagicMock(current_player=1, game_status=GameStatus.ACTIVE, winner=None)
        done_state = MagicMock(current_player=2, game_status=GameStatus.COMPLETED, winner=1)
        fake_env.reset.return_value = init_state
        fake_env.step.return_value = (done_state, 1.0, True, {"move_count": 1, "victory_reason": "ring_elimination"})

        fake_ai = MagicMock()
        fake_ai.select_move.return_value = MagicMock()
        monkeypatch.setattr(ter, "make_env", lambda _c: fake_env)
        monkeypatch.setattr(ter, "_create_ladder_ai_instance", lambda **kw: fake_ai)

        with (
            patch("app.db.unified_recording.UnifiedGameRecorder", _ExplodingFinalizeRecorder),
            patch("app.db.unified_recording.is_recording_enabled", return_value=True),
        ):
            stats = _play_matchup(cfg, opp, base_seed=1, recording_config=object())

        assert stats.wins == 1
        exit_mock.assert_called_once()

    def test_run_tier_evaluation_rejects_negative_overrides_and_invalid_num_players(self) -> None:
        """Negative overrides, max_moves_override <= 0, and num_players < 2 must raise ValueError."""
        cfg = self._make_tier_config()
        with pytest.raises(ValueError, match="num_games"):
            run_tier_evaluation(cfg, "cand", num_games_override=-1, enable_recording=False)
        with pytest.raises(ValueError, match="time_budget_ms"):
            run_tier_evaluation(cfg, "cand", time_budget_ms_override=-5, enable_recording=False)
        with pytest.raises(ValueError, match="max_moves"):
            run_tier_evaluation(cfg, "cand", max_moves_override=0, enable_recording=False)

        bad_players_cfg = self._make_tier_config()
        object.__setattr__(bad_players_cfg, "num_players", 1)
        with pytest.raises(ValueError, match="num_players"):
            _play_matchup(bad_players_cfg, bad_players_cfg.opponents[0], base_seed=1, num_games_override=0)

    def test_run_tier_evaluation_fails_when_gated_tier_plays_zero_games(self) -> None:
        """A gated tier with opponents that plays 0 games must NOT return overall_pass=True."""
        cfg = self._make_tier_config(min_win_rate_vs_baseline=0.7)
        result = run_tier_evaluation(cfg, "cand", num_games_override=0, enable_recording=False)
        assert result.total_games == 0
        assert result.overall_pass is False

    def test_run_tier_evaluation_validates_promotion_confidence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """NaN or out-of-range promotion_confidence must raise ValueError cleanly."""
        monkeypatch.setattr(
            ter,
            "_play_matchup",
            lambda **kw: MatchupStats(
                opponent_id="baseline_opp",
                opponent_difficulty=1,
                opponent_ai_type="random",
                games=4,
                wins=4,
            ),
        )
        for bad_conf in (float("nan"), -0.1, 1.5):
            cfg = self._make_tier_config()
            object.__setattr__(cfg, "promotion_confidence", bad_conf)
            with pytest.raises(ValueError, match="promotion_confidence"):
                run_tier_evaluation(cfg, "cand", enable_recording=False)

    def test_tier_evaluation_result_to_dict_copies_metrics_and_criteria(self) -> None:
        """Mutating TierEvaluationResult.to_dict() must not mutate internal metrics/criteria."""
        res = TierEvaluationResult(
            tier_name="D2",
            board_type=BoardType.SQUARE8,
            num_players=2,
            candidate_id="cand",
            candidate_difficulty=2,
            total_games=4,
            metrics={"win_rate_vs_baseline": 0.75},
            criteria={"min_win_rate_vs_baseline": True},
            overall_pass=True,
        )
        d = res.to_dict()
        d["metrics"]["win_rate_vs_baseline"] = 0.0
        d["criteria"]["min_win_rate_vs_baseline"] = False

        assert res.metrics["win_rate_vs_baseline"] == pytest.approx(0.75)
        assert res.criteria["min_win_rate_vs_baseline"] is True
