"""Tests for ensemble inference module.

Comprehensive test coverage for:
- EnsembleStrategy enum
- ModelConfig and EnsemblePrediction dataclasses
- EnsemblePredictor (all combination strategies)
- DynamicEnsemble (weight learning)
- Utility functions
"""

import math
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.ai.ensemble_inference import (
    DynamicEnsemble,
    EnsemblePrediction,
    EnsemblePredictor,
    EnsembleStrategy,
    ModelConfig,
    create_ensemble_from_directory,
)


class TestEnsembleStrategy:
    """Test EnsembleStrategy enum."""

    def test_all_strategies_exist(self):
        """Test all strategy values are defined."""
        assert EnsembleStrategy.AVERAGE.value == "average"
        assert EnsembleStrategy.WEIGHTED.value == "weighted"
        assert EnsembleStrategy.VOTING.value == "voting"
        assert EnsembleStrategy.MAX.value == "max"
        assert EnsembleStrategy.BAYESIAN.value == "bayesian"

    def test_strategy_from_string(self):
        """Test creating strategy from string."""
        assert EnsembleStrategy("average") == EnsembleStrategy.AVERAGE
        assert EnsembleStrategy("weighted") == EnsembleStrategy.WEIGHTED

    def test_invalid_strategy_raises(self):
        """Test that invalid strategy raises ValueError."""
        with pytest.raises(ValueError):
            EnsembleStrategy("invalid")


class TestModelConfig:
    """Test ModelConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = ModelConfig(path=Path("/tmp/model.pt"))
        assert config.weight == 1.0
        assert config.elo == 1500.0
        assert config.name == ""

    def test_custom_values(self):
        """Test custom configuration."""
        config = ModelConfig(
            path=Path("/tmp/model.pt"),
            weight=2.0,
            elo=1800.0,
            name="strong_model",
        )
        assert config.weight == 2.0
        assert config.elo == 1800.0
        assert config.name == "strong_model"


class TestEnsemblePrediction:
    """Test EnsemblePrediction dataclass."""

    def test_prediction_fields(self):
        """Test prediction dataclass fields."""
        pred = EnsemblePrediction(
            policy=np.array([0.5, 0.3, 0.2]),
            value=0.6,
            uncertainty=0.1,
            individual_values=[0.5, 0.7],
            individual_policies=[np.array([0.5, 0.3, 0.2])],
            agreement=0.8,
        )

        assert pred.value == 0.6
        assert pred.uncertainty == 0.1
        assert pred.agreement == 0.8
        assert len(pred.individual_values) == 2


class TestEnsemblePredictorInit:
    """Test EnsemblePredictor initialization."""

    def test_init_empty(self):
        """Test initialization without models."""
        ensemble = EnsemblePredictor()
        assert len(ensemble.configs) == 0
        assert len(ensemble.models) == 0

    def test_init_with_strategy_string(self):
        """Test initialization with strategy as string."""
        ensemble = EnsemblePredictor(strategy="average")
        assert ensemble.strategy == EnsembleStrategy.AVERAGE

    def test_init_with_strategy_enum(self):
        """Test initialization with strategy as enum."""
        ensemble = EnsemblePredictor(strategy=EnsembleStrategy.VOTING)
        assert ensemble.strategy == EnsembleStrategy.VOTING

    def test_init_with_model_configs(self):
        """Test initialization with model configs."""
        configs = [
            ModelConfig(path=Path("/tmp/m1.pt"), weight=1.0),
            ModelConfig(path=Path("/tmp/m2.pt"), weight=2.0),
        ]
        ensemble = EnsemblePredictor(model_configs=configs)
        assert len(ensemble.configs) == 2
        assert ensemble.configs[0].weight == 1.0
        assert ensemble.configs[1].weight == 2.0

    def test_init_with_model_paths(self):
        """Test initialization with model paths."""
        ensemble = EnsemblePredictor(
            model_paths=["/tmp/m1.pt", "/tmp/m2.pt"]
        )
        assert len(ensemble.configs) == 2
        assert ensemble.configs[0].name == "m1"
        assert ensemble.configs[1].name == "m2"

    def test_init_settings(self):
        """Test initialization settings."""
        ensemble = EnsemblePredictor(
            temperature=0.5,
            min_agreement_threshold=0.7,
            device="cpu",
        )
        assert ensemble.temperature == 0.5
        assert ensemble.min_agreement_threshold == 0.7
        assert ensemble.device == "cpu"


class TestModelWeights:
    """Test model weight computation."""

    def test_average_weights(self):
        """Test average strategy gives equal weights."""
        configs = [
            ModelConfig(path=Path("/tmp/m1.pt"), weight=1.0),
            ModelConfig(path=Path("/tmp/m2.pt"), weight=5.0),  # Ignored for average
        ]
        ensemble = EnsemblePredictor(
            model_configs=configs,
            strategy="average",
        )

        weights = ensemble._get_model_weights()
        np.testing.assert_allclose(weights, [0.5, 0.5])

    def test_weighted_weights(self):
        """Test weighted strategy uses config weights."""
        configs = [
            ModelConfig(path=Path("/tmp/m1.pt"), weight=1.0),
            ModelConfig(path=Path("/tmp/m2.pt"), weight=3.0),
        ]
        ensemble = EnsemblePredictor(
            model_configs=configs,
            strategy="weighted",
        )

        weights = ensemble._get_model_weights()
        np.testing.assert_allclose(weights, [0.25, 0.75])

    def test_bayesian_weights(self):
        """Test Bayesian strategy weights by Elo."""
        configs = [
            ModelConfig(path=Path("/tmp/m1.pt"), elo=1500.0),
            ModelConfig(path=Path("/tmp/m2.pt"), elo=1700.0),  # Higher Elo = more weight
        ]
        ensemble = EnsemblePredictor(
            model_configs=configs,
            strategy="bayesian",
        )

        weights = ensemble._get_model_weights()
        # Higher Elo model should have higher weight
        assert weights[1] > weights[0]
        assert np.isclose(weights.sum(), 1.0)

    def test_empty_configs_returns_empty_weights(self):
        """Test empty configs returns empty array."""
        ensemble = EnsemblePredictor()
        weights = ensemble._get_model_weights()
        assert len(weights) == 0


class TestPolicyCombination:
    """Test policy combination methods."""

    @pytest.fixture
    def ensemble(self):
        """Create ensemble for testing."""
        return EnsemblePredictor(strategy="weighted")

    def test_weighted_combine(self, ensemble):
        """Test weighted policy combination."""
        policies = [
            np.array([0.8, 0.1, 0.1]),
            np.array([0.2, 0.6, 0.2]),
        ]
        weights = np.array([0.5, 0.5])

        combined = ensemble._weighted_combine(policies, weights)

        # Should be average: [0.5, 0.35, 0.15]
        np.testing.assert_allclose(combined, [0.5, 0.35, 0.15], rtol=0.01)

    def test_weighted_combine_different_weights(self, ensemble):
        """Test weighted combination with different weights."""
        policies = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        ]
        weights = np.array([0.75, 0.25])

        combined = ensemble._weighted_combine(policies, weights)

        np.testing.assert_allclose(combined, [0.75, 0.25, 0.0], rtol=0.01)

    def test_voting_combine(self, ensemble):
        """Test voting policy combination."""
        policies = [
            np.array([0.5, 0.3, 0.2]),  # Best move: 0
            np.array([0.6, 0.2, 0.2]),  # Best move: 0
            np.array([0.1, 0.8, 0.1]),  # Best move: 1
        ]

        combined = ensemble._voting_combine(policies)

        # Move 0 gets 2 votes, move 1 gets 1 vote
        assert combined[0] > combined[1]
        assert np.isclose(combined.sum(), 1.0)

    def test_max_combine(self, ensemble):
        """Test max policy combination."""
        policies = [
            np.array([0.5, 0.3, 0.2]),
            np.array([0.1, 0.8, 0.1]),
        ]

        combined = ensemble._max_combine(policies)

        # Max of each position: [0.5, 0.8, 0.2]
        # After normalization
        expected = np.array([0.5, 0.8, 0.2])
        expected = expected / expected.sum()
        np.testing.assert_allclose(combined, expected, rtol=0.01)

    def test_combine_different_sizes(self, ensemble):
        """Test combining policies of different sizes."""
        policies = [
            np.array([0.5, 0.3, 0.2]),
            np.array([0.4, 0.4, 0.1, 0.1]),  # Larger
        ]
        weights = np.array([0.5, 0.5])

        combined = ensemble._weighted_combine(policies, weights)

        assert len(combined) == 4  # Padded to largest
        assert np.isclose(combined.sum(), 1.0)

    def test_combine_empty_policies(self, ensemble):
        """Test combining empty policies returns uniform."""
        combined = ensemble._weighted_combine([], np.array([]))
        assert len(combined) == 100  # Default size
        assert np.isclose(combined.sum(), 1.0)


class TestUncertaintyAndAgreement:
    """Test uncertainty and agreement computation."""

    @pytest.fixture
    def ensemble(self):
        """Create ensemble for testing."""
        return EnsemblePredictor()

    def test_uncertainty_single_model(self, ensemble):
        """Test uncertainty with single model is zero."""
        policies = [np.array([0.5, 0.3, 0.2])]
        values = [0.5]

        uncertainty = ensemble._compute_uncertainty(policies, values)
        assert uncertainty == 0.0

    def test_uncertainty_agreeing_models(self, ensemble):
        """Test low uncertainty when models agree."""
        # Very similar policies
        policies = [
            np.array([0.5, 0.3, 0.2]),
            np.array([0.5, 0.3, 0.2]),
        ]
        values = [0.5, 0.5]

        uncertainty = ensemble._compute_uncertainty(policies, values)
        assert uncertainty < 0.1  # Low uncertainty

    def test_uncertainty_disagreeing_models(self, ensemble):
        """Test high uncertainty when models disagree."""
        # Very different policies
        policies = [
            np.array([0.9, 0.05, 0.05]),
            np.array([0.05, 0.9, 0.05]),
        ]
        values = [0.8, 0.2]  # Also different values

        uncertainty = ensemble._compute_uncertainty(policies, values)
        assert uncertainty > 0.3  # Higher uncertainty

    def test_agreement_single_model(self, ensemble):
        """Test agreement with single model is 1.0."""
        policies = [np.array([0.5, 0.3, 0.2])]

        agreement = ensemble._compute_agreement(policies)
        assert agreement == 1.0

    def test_agreement_all_agree(self, ensemble):
        """Test full agreement when all models choose same move."""
        policies = [
            np.array([0.6, 0.3, 0.1]),  # Best: 0
            np.array([0.5, 0.3, 0.2]),  # Best: 0
            np.array([0.7, 0.2, 0.1]),  # Best: 0
        ]

        agreement = ensemble._compute_agreement(policies)
        assert agreement == 1.0

    def test_agreement_partial(self, ensemble):
        """Test partial agreement."""
        policies = [
            np.array([0.6, 0.3, 0.1]),  # Best: 0
            np.array([0.3, 0.5, 0.2]),  # Best: 1
            np.array([0.7, 0.2, 0.1]),  # Best: 0
        ]

        agreement = ensemble._compute_agreement(policies)
        assert agreement == pytest.approx(2/3)  # 2 out of 3 agree


class TestEnsemblePredictFlow:
    """Test full prediction flow."""

    @pytest.fixture
    def mock_model(self):
        """Create a mock model for testing."""
        class MockModel(nn.Module):
            def __init__(self, policy_size=64):
                super().__init__()
                self.policy_size = policy_size
                self._gen = torch.Generator().manual_seed(0)

            def forward(self, x):
                batch_size = x.shape[0]
                policy = torch.randn(batch_size, self.policy_size, generator=self._gen)
                value = torch.tanh(torch.randn(batch_size, 1, generator=self._gen))
                return policy, value

        return MockModel()

    def test_predict_no_models(self):
        """Test prediction with no models handles edge case."""
        ensemble = EnsemblePredictor()
        # The _forward_models returns default [uniform], [0.5] when no models
        # but _weighted_combine will fail with empty weights
        # Test the actual behavior - this is an edge case where
        # _forward_models returns defaults but weights is empty
        # The predict() handles this gracefully

        # Add a single mock config so weights aren't empty
        ensemble.configs = [ModelConfig(path=Path("/tmp/mock.pt"))]
        pred = ensemble.predict()

        assert len(pred.policy) == 100  # Default uniform from _forward_models
        assert pred.value == 0.5
        assert len(pred.individual_values) == 1

    def test_predict_with_features(self, mock_model):
        """Test prediction with feature input."""
        ensemble = EnsemblePredictor(device="cpu")
        ensemble.models = [mock_model]
        ensemble.configs = [ModelConfig(path=Path("/tmp/m.pt"))]

        rng = np.random.default_rng(0)
        features = rng.standard_normal((16, 8, 8)).astype(np.float32)
        pred = ensemble.predict(features=features)

        assert isinstance(pred, EnsemblePrediction)
        assert len(pred.policy) == 64
        assert np.isclose(pred.policy.sum(), 1.0, atol=1e-5)
        assert math.isfinite(pred.value)
        assert -1.0 <= pred.value <= 1.0
        assert len(pred.individual_values) == 1
        assert pred.value == pytest.approx(pred.individual_values[0])

    def test_get_best_move(self, mock_model):
        """Test getting best move."""
        ensemble = EnsemblePredictor(device="cpu")
        ensemble.models = [mock_model]
        ensemble.configs = [ModelConfig(path=Path("/tmp/m.pt"))]

        rng = np.random.default_rng(1)
        features = rng.standard_normal((16, 8, 8)).astype(np.float32)
        move, confidence = ensemble.get_best_move(features=features)

        assert isinstance(move, int)
        assert 0 <= move < 64
        assert isinstance(confidence, float)
        assert math.isfinite(confidence)
        assert 0.0 <= confidence <= 1.0

    def test_get_move_with_uncertainty(self, mock_model):
        """Test getting move with uncertainty."""
        ensemble = EnsemblePredictor(device="cpu")
        ensemble.models = [mock_model, mock_model]  # Two models for uncertainty
        ensemble.configs = [
            ModelConfig(path=Path("/tmp/m1.pt")),
            ModelConfig(path=Path("/tmp/m2.pt")),
        ]

        rng = np.random.default_rng(2)
        features = rng.standard_normal((16, 8, 8)).astype(np.float32)
        move, confidence, uncertainty = ensemble.get_move_with_uncertainty(
            features=features,
            exploration_bonus=0.1,
        )

        assert isinstance(move, int)
        assert 0 <= move < 64
        assert isinstance(confidence, float)
        assert math.isfinite(confidence)
        assert isinstance(uncertainty, float)
        assert math.isfinite(uncertainty)
        assert uncertainty >= 0.0


class TestAddModel:
    """Test adding models to ensemble."""

    def test_add_model(self):
        """Test adding model updates configs."""
        ensemble = EnsemblePredictor()
        assert len(ensemble.configs) == 0

        ensemble.add_model(Path("/tmp/new_model.pt"), weight=2.0, elo=1600.0)

        assert len(ensemble.configs) == 1
        assert ensemble.configs[0].weight == 2.0
        assert ensemble.configs[0].elo == 1600.0


class TestDynamicEnsemble:
    """Test DynamicEnsemble weight learning."""

    @pytest.fixture
    def ensemble(self):
        """Create dynamic ensemble for testing."""
        configs = [
            ModelConfig(path=Path("/tmp/m1.pt"), weight=1.0),
            ModelConfig(path=Path("/tmp/m2.pt"), weight=1.0),
        ]
        return DynamicEnsemble(
            model_configs=configs,
            learning_rate=0.1,
        )

    def test_init(self, ensemble):
        """Test dynamic ensemble initialization."""
        assert ensemble.learning_rate == 0.1
        assert len(ensemble.performance_history) == 2
        assert all(len(h) == 0 for h in ensemble.performance_history.values())

    def test_update_weights_reward(self, ensemble):
        """Test weight update with positive reward."""
        initial_weight = ensemble.configs[0].weight

        # Give consistent positive rewards
        for _ in range(10):
            ensemble.update_weights(0, 1.0)

        # Weight should increase
        assert ensemble.configs[0].weight > initial_weight

    def test_update_weights_penalty(self, ensemble):
        """Test weight update with negative reward."""
        initial_weight = ensemble.configs[0].weight

        # Give consistent zero rewards
        for _ in range(10):
            ensemble.update_weights(0, 0.0)

        # Weight should decrease
        assert ensemble.configs[0].weight < initial_weight

    def test_update_weights_clipped(self, ensemble):
        """Test weight is clipped to valid range."""
        # Push weight very high
        for _ in range(100):
            ensemble.update_weights(0, 1.0)

        assert ensemble.configs[0].weight <= 10.0

        # Push weight very low
        for _ in range(200):
            ensemble.update_weights(0, 0.0)

        assert ensemble.configs[0].weight >= 0.1

    def test_record_prediction_outcome(self, ensemble):
        """Test recording prediction outcomes."""
        predictions = [0, 1]  # Model 0 predicted 0, model 1 predicted 1
        correct_move = 0

        ensemble.record_prediction_outcome(predictions, correct_move)

        # Model 0 was correct, should have positive history
        assert 1.0 in ensemble.performance_history[0]
        # Model 1 was wrong, should have zero
        assert 0.0 in ensemble.performance_history[1]

    def test_update_invalid_index(self, ensemble):
        """Test updating invalid model index leaves weights and history unchanged."""
        weights_before = [c.weight for c in ensemble.configs]
        history_before = {k: list(v) for k, v in ensemble.performance_history.items()}
        ensemble.update_weights(999, 1.0)
        assert [c.weight for c in ensemble.configs] == weights_before
        assert {k: list(v) for k, v in ensemble.performance_history.items()} == history_before


class TestCreateEnsembleFromDirectory:
    """Test creating ensemble from directory."""

    def test_create_from_empty_directory(self):
        """Test creating ensemble from empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ensemble = create_ensemble_from_directory(
                Path(tmpdir),
                pattern="*.pt",
            )
            assert len(ensemble.configs) == 0

    def test_create_from_directory_with_models(self):
        """Test creating ensemble from directory with models."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)

            # Create dummy model files
            for i in range(3):
                model_path = tmppath / f"model_{i}.pt"
                torch.save(nn.Linear(10, 10), model_path)

            ensemble = create_ensemble_from_directory(
                tmppath,
                pattern="*.pt",
                strategy="weighted",
            )

            assert len(ensemble.configs) == 3
            assert ensemble.strategy == EnsembleStrategy.WEIGHTED

    def test_max_models_limit(self):
        """Test max_models parameter limits loaded models."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)

            # Create 5 dummy model files
            for i in range(5):
                model_path = tmppath / f"model_{i}.pt"
                torch.save(nn.Linear(10, 10), model_path)

            ensemble = create_ensemble_from_directory(
                tmppath,
                pattern="*.pt",
                max_models=3,
            )

            assert len(ensemble.configs) == 3


class TestForwardModels:
    """Test _forward_models method."""

    def test_forward_no_models(self):
        """Test forward with no models returns defaults."""
        ensemble = EnsemblePredictor()

        policies, values = ensemble._forward_models(None, None)

        assert len(policies) == 1
        assert len(values) == 1
        assert values[0] == 0.5

    def test_forward_with_features(self):
        """Test forward with feature tensor."""
        class MockModel(nn.Module):
            def forward(self, x):
                batch_size = x.shape[0]
                return torch.randn(batch_size, 10), torch.tensor([[0.7]])

        ensemble = EnsemblePredictor(device="cpu")
        ensemble.models = [MockModel()]
        ensemble.configs = [ModelConfig(path=Path("/tmp/m.pt"))]

        features = np.random.randn(16, 8, 8).astype(np.float32)
        policies, values = ensemble._forward_models(None, features)

        assert len(policies) == 1
        assert len(values) == 1
        assert len(policies[0]) == 10

    def test_forward_handles_errors(self):
        """Test forward handles model errors gracefully."""
        class BrokenModel(nn.Module):
            def forward(self, x):
                raise RuntimeError("Model broken")

        ensemble = EnsemblePredictor(device="cpu")
        ensemble.models = [BrokenModel()]
        ensemble.configs = [ModelConfig(path=Path("/tmp/m.pt"))]

        features = np.random.randn(16, 8, 8).astype(np.float32)

        # Should not raise, returns default
        policies, values = ensemble._forward_models(None, features)
        assert len(policies) == 1
        assert values[0] == 0.5


class TestIntegration:
    """Integration tests for ensemble inference."""

    def test_full_pipeline(self):
        """Test full prediction pipeline."""
        # Create simple model
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(16 * 8 * 8, 64 + 1)

            def forward(self, x):
                x = x.view(x.size(0), -1)
                out = self.fc(x)
                return out[:, :-1], out[:, -1:]

        # Create ensemble with multiple models
        ensemble = EnsemblePredictor(
            strategy="weighted",
            temperature=1.0,
            device="cpu",
        )

        # Add models
        models = [SimpleModel(), SimpleModel(), SimpleModel()]
        for i, model in enumerate(models):
            ensemble.models.append(model)
            ensemble.configs.append(ModelConfig(
                path=Path(f"/tmp/m{i}.pt"),
                weight=1.0 + i * 0.5,
            ))

        # Make prediction
        features = np.random.randn(16, 8, 8).astype(np.float32)
        pred = ensemble.predict(features=features)

        # Verify prediction structure
        assert pred.policy.shape == (64,)
        assert np.isclose(pred.policy.sum(), 1.0, rtol=0.01)
        assert isinstance(pred.value, float)
        assert 0 <= pred.uncertainty <= 1
        assert 0 <= pred.agreement <= 1
        assert len(pred.individual_values) == 3
        assert len(pred.individual_policies) == 3

    def test_dynamic_ensemble_learning(self):
        """Test dynamic ensemble weight learning over time."""
        configs = [
            ModelConfig(path=Path("/tmp/good.pt"), weight=1.0),
            ModelConfig(path=Path("/tmp/bad.pt"), weight=1.0),
        ]
        ensemble = DynamicEnsemble(
            model_configs=configs,
            learning_rate=0.1,
        )

        # Simulate: model 0 is good (always right), model 1 is bad
        for _ in range(50):
            ensemble.record_prediction_outcome([0, 1], correct_move=0)

        # Good model should have higher weight
        assert ensemble.configs[0].weight > ensemble.configs[1].weight

    def test_empty_ensemble_predict_does_not_crash(self):
        """Empty EnsemblePredictor.predict() must return uniform fallback without crashing."""
        ensemble = EnsemblePredictor()
        pred = ensemble.predict()
        assert len(pred.policy) == 100
        assert np.isclose(pred.policy.sum(), 1.0)
        assert pred.value == pytest.approx(0.5)

    def test_zero_weights_and_extreme_bayesian_elo_do_not_produce_nan(self):
        """All-zero weights and extreme Elo gaps must produce finite normalized weights."""
        e_zero = EnsemblePredictor(
            model_configs=[
                ModelConfig(path=Path("/nope1.pt"), weight=0.0),
                ModelConfig(path=Path("/nope2.pt"), weight=0.0),
            ],
            strategy="weighted",
        )
        w_zero = e_zero._get_model_weights()
        assert np.all(np.isfinite(w_zero))
        np.testing.assert_allclose(w_zero, [0.5, 0.5])

        e_bayes = EnsemblePredictor(
            model_configs=[
                ModelConfig(path=Path("/nope1.pt"), elo=100.0),
                ModelConfig(path=Path("/nope2.pt"), elo=500000.0),
            ],
            strategy="bayesian",
        )
        w_bayes = e_bayes._get_model_weights()
        assert np.all(np.isfinite(w_bayes))
        assert np.isclose(w_bayes.sum(), 1.0)
        assert w_bayes[1] > w_bayes[0]

    def test_zero_temperature_uses_greedy_onehot_without_nan(self):
        """temperature <= 0 must produce greedy one-hot policy without NaN or div0."""
        m = MagicMock(return_value=(torch.tensor([[1.0, 3.0, 2.0]]), torch.tensor([[0.4]])))
        ensemble = EnsemblePredictor(temperature=0.0)
        ensemble.models = [m]
        ensemble.configs = [ModelConfig(path=Path("/m.pt"), weight=1.0)]

        policies, values = ensemble._forward_models(None, np.zeros((1, 2, 2), dtype=np.float32))
        np.testing.assert_allclose(policies[0], [0.0, 1.0, 0.0])
        assert values[0] == pytest.approx(0.4)

    def test_partial_model_load_aligns_weights_with_loaded_models(self, tmp_path):
        """When first config fails to load, loaded models must use their own weights."""
        m1 = MagicMock(return_value=(torch.tensor([[10.0, 0.0]]), torch.tensor([[0.9]])))
        m2 = MagicMock(return_value=(torch.tensor([[0.0, 10.0]]), torch.tensor([[0.1]])))
        p1 = tmp_path / "m1.pt"
        p2 = tmp_path / "m2.pt"
        p1.write_bytes(b"ok1")
        p2.write_bytes(b"ok2")

        loaded_map = {p1: m1, p2: m2}
        with patch(
            "app.ai.ensemble_inference.safe_load_checkpoint",
            side_effect=lambda p, **kw: loaded_map[Path(p)],
        ):
            ensemble = EnsemblePredictor(
                model_configs=[
                    ModelConfig(path=tmp_path / "missing.pt", weight=100.0),
                    ModelConfig(path=p1, weight=1.0),
                    ModelConfig(path=p2, weight=3.0),
                ],
                strategy="weighted",
            )
        pred = ensemble.predict(features=np.zeros((1, 2, 2), dtype=np.float32))
        # m1 has weight 1/4 (val 0.9), m2 has weight 3/4 (val 0.1) -> 0.25*0.9 + 0.75*0.1 = 0.3
        assert pred.value == pytest.approx(0.3, abs=1e-4)

    def test_compute_uncertainty_handles_heterogeneous_policy_sizes(self):
        """_compute_uncertainty must pad different policy sizes instead of raising ValueError."""
        ensemble = EnsemblePredictor()
        u = ensemble._compute_uncertainty(
            [np.array([0.5, 0.5]), np.array([0.3, 0.3, 0.4])],
            [0.1, 0.2],
        )
        assert np.isfinite(u) and 0.0 <= u <= 1.0

    def test_dynamic_ensemble_add_model_and_negative_index_safe(self):
        """DynamicEnsemble.update_weights must work after add_model and ignore negative indices."""
        de = DynamicEnsemble(learning_rate=0.1)
        de.add_model(Path("/nonexistent.pt"), weight=1.0)
        de.update_weights(0, 1.0)
        assert de.configs[0].weight > 1.0
        # Negative index must be safely ignored
        before = de.configs[0].weight
        de.update_weights(-1, 0.0)
        assert de.configs[0].weight == before
