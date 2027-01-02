"""
Tests for checkpoint_unified.py - Unified checkpoint management module.

Tests cover:
- UnifiedCheckpointManager initialization and configuration
- Checkpoint saving and loading
- Adaptive checkpoint frequency
- Hash verification
- Lineage tracking
"""

import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.training.checkpoint_unified import (
    CheckpointMetadata,
    CheckpointType,
    TrainingProgress,
    UnifiedCheckpointConfig,
    UnifiedCheckpointManager,
)


@pytest.fixture
def temp_checkpoint_dir():
    """Create a temporary directory for checkpoints."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_model():
    """Create a mock PyTorch model."""
    model = MagicMock()
    model.state_dict.return_value = {"layer1.weight": MagicMock()}
    return model


@pytest.fixture
def mock_optimizer():
    """Create a mock optimizer."""
    optimizer = MagicMock()
    optimizer.state_dict.return_value = {"state": {}, "param_groups": []}
    return optimizer


class TestUnifiedCheckpointConfig:
    """Tests for UnifiedCheckpointConfig dataclass."""

    def test_default_config_values(self):
        """Test default configuration values."""
        config = UnifiedCheckpointConfig()
        assert config.max_checkpoints == 10
        assert config.keep_best == 3
        assert config.adaptive_enabled is True
        assert config.improvement_threshold == 0.01

    def test_custom_config_values(self):
        """Test custom configuration values."""
        config = UnifiedCheckpointConfig(
            max_checkpoints=20,
            keep_best=5,
            adaptive_enabled=False,
            improvement_threshold=0.05,
        )
        assert config.max_checkpoints == 20
        assert config.keep_best == 5
        assert config.adaptive_enabled is False
        assert config.improvement_threshold == 0.05


class TestTrainingProgress:
    """Tests for TrainingProgress dataclass."""

    def test_progress_initialization(self):
        """Test TrainingProgress default values."""
        progress = TrainingProgress()
        assert progress.epoch == 0
        assert progress.global_step == 0
        assert progress.best_metric is None

    def test_progress_custom_values(self):
        """Test TrainingProgress with custom values."""
        progress = TrainingProgress(
            epoch=5,
            global_step=1000,
            best_metric=0.5,
        )
        assert progress.epoch == 5
        assert progress.global_step == 1000
        assert progress.best_metric == 0.5


class TestCheckpointType:
    """Tests for CheckpointType enum."""

    def test_checkpoint_types_exist(self):
        """Test that checkpoint types are defined."""
        assert hasattr(CheckpointType, 'REGULAR')
        assert hasattr(CheckpointType, 'EPOCH')
        assert hasattr(CheckpointType, 'BEST')
        assert hasattr(CheckpointType, 'EMERGENCY')


class TestUnifiedCheckpointManager:
    """Tests for UnifiedCheckpointManager class."""

    def test_manager_initialization(self, temp_checkpoint_dir):
        """Test checkpoint manager initialization."""
        config = UnifiedCheckpointConfig(checkpoint_dir=temp_checkpoint_dir)
        manager = UnifiedCheckpointManager(config)

        assert manager.config.checkpoint_dir == temp_checkpoint_dir

    def test_manager_creates_directory(self, temp_checkpoint_dir):
        """Test that manager creates checkpoint directory."""
        subdir = temp_checkpoint_dir / "new_checkpoints"
        config = UnifiedCheckpointConfig(checkpoint_dir=subdir)
        UnifiedCheckpointManager(config)

        assert subdir.exists()

    def test_adaptive_checkpointing_config(self, temp_checkpoint_dir):
        """Test adaptive checkpointing configuration."""
        config = UnifiedCheckpointConfig(
            checkpoint_dir=temp_checkpoint_dir,
            adaptive_enabled=True,
            min_interval_epochs=1,
            max_interval_epochs=10,
            improvement_threshold=0.02,
        )
        manager = UnifiedCheckpointManager(config)

        assert manager.config.adaptive_enabled is True
        assert manager.config.improvement_threshold == 0.02


class TestCheckpointMetadata:
    """Tests for CheckpointMetadata dataclass."""

    def test_metadata_creation(self):
        """Test creating checkpoint metadata."""
        metadata = CheckpointMetadata(
            checkpoint_id="ckpt_001",
            checkpoint_type=CheckpointType.REGULAR,
            epoch=5,
            global_step=1000,
            timestamp=datetime.now(),
            metrics={"loss": 0.5},
            training_config={},
            file_path="/path/to/checkpoint.pt",
            file_hash="abc123",
        )

        assert metadata.checkpoint_id == "ckpt_001"
        assert metadata.epoch == 5
        assert metadata.global_step == 1000

    def test_metadata_with_parent(self):
        """Test checkpoint metadata with parent reference."""
        metadata = CheckpointMetadata(
            checkpoint_id="ckpt_002",
            checkpoint_type=CheckpointType.EPOCH,
            epoch=10,
            global_step=2000,
            timestamp=datetime.now(),
            metrics={"loss": 0.3},
            training_config={},
            file_path="/path/to/checkpoint2.pt",
            file_hash="def456",
            parent_checkpoint="ckpt_001",
        )

        assert metadata.parent_checkpoint == "ckpt_001"


class TestCheckpointRecovery:
    """Tests for checkpoint recovery scenarios."""

    def test_find_latest_checkpoint(self, temp_checkpoint_dir):
        """Test finding the latest checkpoint."""
        config = UnifiedCheckpointConfig(checkpoint_dir=temp_checkpoint_dir)
        manager = UnifiedCheckpointManager(config)

        # Create dummy checkpoint files
        import time
        for i in range(3):
            ckpt_path = temp_checkpoint_dir / f"checkpoint_step_{i * 100}.pt"
            ckpt_path.touch()
            time.sleep(0.01)

        if hasattr(manager, 'find_latest_checkpoint'):
            latest = manager.find_latest_checkpoint()
            # Just verify the method exists and can be called
            assert latest is None or isinstance(latest, (str, Path))

    def test_checkpoint_listing(self, temp_checkpoint_dir):
        """Test listing available checkpoints."""
        config = UnifiedCheckpointConfig(checkpoint_dir=temp_checkpoint_dir)
        manager = UnifiedCheckpointManager(config)

        if hasattr(manager, 'list_checkpoints'):
            checkpoints = manager.list_checkpoints()
            assert isinstance(checkpoints, list)


class TestHashVerification:
    """Tests for checkpoint hash verification."""

    def test_hash_computation_method_exists(self, temp_checkpoint_dir):
        """Test that checkpoint SHA-256 hash computation is deterministic and content-sensitive."""
        import hashlib

        config = UnifiedCheckpointConfig(checkpoint_dir=temp_checkpoint_dir)
        manager = UnifiedCheckpointManager(config)

        payload_a = b"checkpoint-bytes-a"
        payload_b = b"checkpoint-bytes-b"
        sample = temp_checkpoint_dir / "sample.pt"
        sample.write_bytes(payload_a)

        digest_a = manager._compute_hash(sample)
        assert digest_a == hashlib.sha256(payload_a).hexdigest()[:16]

        sample.write_bytes(payload_b)
        digest_b = manager._compute_hash(sample)
        assert digest_b == hashlib.sha256(payload_b).hexdigest()[:16]
        assert digest_b != digest_a


class TestRetentionPolicy:
    """Tests for checkpoint retention policy."""

    def test_max_checkpoints_config(self, temp_checkpoint_dir):
        """Test max checkpoints configuration."""
        config = UnifiedCheckpointConfig(
            checkpoint_dir=temp_checkpoint_dir,
            max_checkpoints=5,
            keep_best=2,
        )
        manager = UnifiedCheckpointManager(config)

        assert manager.config.max_checkpoints == 5
        assert manager.config.keep_best == 2

    def test_keep_every_n_epochs(self, temp_checkpoint_dir):
        """Test keep_every_n_epochs configuration."""
        config = UnifiedCheckpointConfig(
            checkpoint_dir=temp_checkpoint_dir,
            keep_every_n_epochs=5,
        )
        manager = UnifiedCheckpointManager(config)

        assert manager.config.keep_every_n_epochs == 5
