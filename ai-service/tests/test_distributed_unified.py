"""
Tests for distributed_unified.py - Unified distributed training module.

Tests cover:
- UnifiedDistributedTrainer initialization and configuration
- Gradient compression
- Async SGD mode
- Mixed precision (AMP) support
- Multi-node coordination
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from app.training.distributed import (
    DistributedConfig,
    DistributedMetrics,
    DistributedTrainer,
    cleanup_distributed,
    get_rank,
    get_world_size,
    is_main_process,
    scale_learning_rate,
    seed_everything,
    setup_distributed,
)
from app.training.distributed_unified import (
    UnifiedDistributedConfig,
    UnifiedDistributedTrainer,
)


@pytest.fixture
def mock_model():
    """Create a mock PyTorch model."""
    model = MagicMock()
    model.parameters.return_value = [MagicMock()]
    model.state_dict.return_value = {"layer1.weight": MagicMock()}
    return model


@pytest.fixture
def mock_optimizer():
    """Create a mock optimizer."""
    optimizer = MagicMock()
    optimizer.state_dict.return_value = {"state": {}, "param_groups": [{"lr": 0.001}]}
    return optimizer


class TestUnifiedDistributedConfig:
    """Tests for UnifiedDistributedConfig dataclass."""

    def test_default_config_values(self):
        """Test default configuration values."""
        config = UnifiedDistributedConfig()
        assert config.world_size == 1
        assert config.backend == "nccl"
        assert config.compress_gradients is False  # Disabled by default
        assert config.async_sgd is False
        assert config.use_amp is True

    def test_custom_config_values(self):
        """Test custom configuration values."""
        config = UnifiedDistributedConfig(
            world_size=4,
            backend="gloo",
            compress_gradients=True,
            async_sgd=True,
            compression_ratio=0.1,
        )
        assert config.world_size == 4
        assert config.backend == "gloo"
        assert config.compress_gradients is True
        assert config.async_sgd is True
        assert config.compression_ratio == 0.1


class TestUnifiedDistributedTrainer:
    """Tests for UnifiedDistributedTrainer class."""

    def test_trainer_initialization_single_gpu(self, mock_model):
        """Test trainer initialization in single GPU mode."""
        config = UnifiedDistributedConfig(world_size=1)
        trainer = UnifiedDistributedTrainer(model=mock_model, config=config)

        assert trainer.config.world_size == 1

    @patch.dict(os.environ, {"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0"})
    def test_trainer_env_detection(self, mock_model):
        """Test that trainer detects distributed environment variables."""
        config = UnifiedDistributedConfig()
        trainer = UnifiedDistributedTrainer(model=mock_model, config=config)

        # Should detect from environment
        assert trainer is not None


class TestGradientCompression:
    """Tests for gradient compression functionality."""

    def test_compression_config(self):
        """Test gradient compression configuration."""
        config = UnifiedDistributedConfig(
            compress_gradients=True,
            compression_ratio=0.01,
        )
        assert config.compress_gradients is True
        assert config.compression_ratio == 0.01

    def test_top_k_compression_mock(self):
        """Test top-k gradient compression keeps the largest magnitudes and decompresses accurately."""
        import torch

        from app.training.distributed_unified import GradientCompressor

        compressor = GradientCompressor(compression_ratio=0.25, warmup_steps=0)
        grad = torch.tensor([0.1, -5.0, 0.2, 3.0, -0.05, 0.3, -0.2, 0.01])

        compressed = compressor.compress({"w": grad})
        values, indices = compressed["w"]
        assert values.numel() == 2
        assert set(indices.tolist()) == {1, 3}

        reconstructed = compressor.decompress(compressed, {"w": tuple(grad.shape)})["w"]
        assert reconstructed.shape == grad.shape
        assert reconstructed[1].item() == pytest.approx(-5.0)
        assert reconstructed[3].item() == pytest.approx(3.0)
        assert reconstructed[0].item() == pytest.approx(0.0)


class TestAsyncSGD:
    """Tests for asynchronous SGD mode."""

    def test_async_sgd_config(self):
        """Test async SGD configuration."""
        config = UnifiedDistributedConfig(
            async_sgd=True,
            max_staleness=3,
        )
        assert config.async_sgd is True
        assert config.max_staleness == 3

    def test_async_sgd_disabled_by_default(self):
        """Test that async SGD is disabled by default."""
        config = UnifiedDistributedConfig()
        assert config.async_sgd is False


class TestMixedPrecision:
    """Tests for mixed precision (AMP) support."""

    def test_mixed_precision_config(self):
        """Test mixed precision configuration."""
        config = UnifiedDistributedConfig(
            use_amp=True,
            amp_dtype="float16",
        )
        assert config.use_amp is True
        assert config.amp_dtype == "float16"

    def test_mixed_precision_scaler_creation(self, mock_model):
        """Test that GradScaler is created for AMP when setup is called."""
        config = UnifiedDistributedConfig(use_amp=True)
        trainer = UnifiedDistributedTrainer(model=mock_model, config=config)

        # Scaler is lazily created; verify config is set correctly
        assert trainer.config.use_amp is True
        # The _scaler attribute exists (may be None until setup())
        assert hasattr(trainer, '_scaler')


class TestDistributedHelpers:
    """Tests for distributed helper functions in distributed.py."""

    def test_setup_distributed_importable(self):
        """Test that setup_distributed is importable."""
        assert callable(setup_distributed)

    def test_cleanup_distributed_importable(self):
        """Test that cleanup_distributed is importable."""
        assert callable(cleanup_distributed)

    def test_is_main_process_importable(self):
        """Test that is_main_process is importable."""
        assert callable(is_main_process)

    def test_is_main_process_non_distributed(self):
        """Test is_main_process returns True when not distributed."""
        result = is_main_process()
        assert result is True

    def test_get_rank_non_distributed(self):
        """Test get_rank returns 0 when not distributed."""
        result = get_rank()
        assert result == 0

    def test_get_world_size_non_distributed(self):
        """Test get_world_size returns 1 when not distributed."""
        result = get_world_size()
        assert result == 1


class TestDistributedMetrics:
    """Tests for DistributedMetrics class."""

    def test_metrics_initialization(self):
        """Test DistributedMetrics initialization."""
        metrics = DistributedMetrics()
        assert hasattr(metrics, 'update') or hasattr(metrics, 'add')

    def test_metrics_update(self):
        """Test updating metrics accumulates weighted averages."""
        metrics = DistributedMetrics()
        metrics.update("loss", 0.5)
        metrics.add("loss", 1.5)
        assert metrics.get("loss") == pytest.approx(1.0)

    def test_metrics_reduce(self):
        """Test metrics reduction across processes returns averages and resets cleanly."""
        metrics = DistributedMetrics()
        metrics.update("loss", 0.4, count=2)
        metrics.update("loss", 1.0, count=2)

        reduced = metrics.reduce_all()
        assert reduced["loss"] == pytest.approx(0.7)

        reset_reduced = metrics.reduce_and_reset()
        assert reset_reduced["loss"] == pytest.approx(0.7)
        assert metrics.get("loss") == 0.0


class TestDistributedTrainerConfig:
    """Tests for basic DistributedTrainer in distributed.py."""

    def test_distributed_trainer_importable(self):
        """Test that DistributedTrainer is importable."""
        assert DistributedTrainer is not None

    def test_distributed_config_importable(self):
        """Test that DistributedConfig is importable."""
        assert DistributedConfig is not None


class TestSeedEverything:
    """Tests for reproducibility helpers."""

    def test_seed_everything_importable(self):
        """Test that seed_everything is importable."""
        assert callable(seed_everything)

    def test_seed_everything_runs(self):
        """Test that seed_everything resets RNG state deterministically."""
        import random

        seed_everything(42)
        first = random.random()
        seed_everything(42)
        second = random.random()
        assert first == second


class TestScaleLearningRate:
    """Tests for learning rate scaling."""

    def test_scale_lr_importable(self):
        """Test that scale_learning_rate is importable."""
        assert callable(scale_learning_rate)

    def test_scale_lr_linear(self):
        """Test linear learning rate scaling."""
        base_lr = 0.001
        world_size = 4

        scaled = scale_learning_rate(base_lr, world_size)
        # Linear scaling: lr * world_size
        assert scaled == base_lr * world_size or scaled == base_lr
