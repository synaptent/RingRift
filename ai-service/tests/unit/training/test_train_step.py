"""Unit tests for train_step.py.

December 2025: Tests for the core batch-level training step module.
"""

import pytest
import torch
import torch.nn as nn

from app.training.train_step import (
    BatchData,
    LossComponents,
    TrainStepConfig,
    TrainStepContext,
    TrainStepResult,
    apply_label_smoothing,
    compute_entropy_bonus,
    compute_policy_loss,
    compute_value_loss,
    pad_policy_targets,
    parse_batch,
    run_training_step,
    transfer_batch_to_device,
    validate_policy_targets,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def device():
    """Return the device to use for tests."""
    return torch.device("cpu")


@pytest.fixture
def batch_size():
    """Standard batch size for tests."""
    return 8


@pytest.fixture
def policy_size():
    """Standard policy size for tests."""
    return 64


@pytest.fixture
def simple_batch(batch_size, policy_size):
    """Create a simple 4-tuple batch."""
    return (
        torch.randn(batch_size, 40, 9, 9),  # features
        torch.randn(batch_size, 20),  # globals
        torch.rand(batch_size),  # value targets
        torch.softmax(torch.randn(batch_size, policy_size), dim=1),  # policy targets
    )


@pytest.fixture
def streaming_batch(batch_size, policy_size):
    """Create a streaming format batch."""
    features = torch.randn(batch_size, 40, 9, 9)
    globals_vec = torch.randn(batch_size, 20)
    value_targets = torch.rand(batch_size)
    policy_targets = torch.softmax(torch.randn(batch_size, policy_size), dim=1)
    return ((features, globals_vec), (value_targets, policy_targets))


@pytest.fixture
def simple_model(policy_size):
    """Create a simple mock model for testing."""
    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.policy_size = policy_size
            self.value_head = nn.Linear(20, 1)
            self.policy_head = nn.Linear(20, policy_size)

        def forward(self, features, globals_vec):
            # Simple forward - just use globals
            value = self.value_head(globals_vec)
            policy = self.policy_head(globals_vec)
            return value, policy

    return MockModel()


@pytest.fixture
def optimizer(simple_model):
    """Create an optimizer for the model."""
    return torch.optim.Adam(simple_model.parameters(), lr=0.001)


# =============================================================================
# BatchData Tests
# =============================================================================


class TestBatchData:
    """Tests for BatchData dataclass."""

    def test_create_basic(self, batch_size, policy_size):
        """Test creating BatchData with required fields only."""
        batch = BatchData(
            features=torch.randn(batch_size, 40, 9, 9),
            globals_vec=torch.randn(batch_size, 20),
            value_targets=torch.rand(batch_size),
            policy_targets=torch.rand(batch_size, policy_size),
        )
        assert batch.features.shape[0] == batch_size
        assert batch.num_players is None
        assert batch.heuristics is None

    def test_create_with_num_players(self, batch_size, policy_size):
        """Test creating BatchData with num_players."""
        batch = BatchData(
            features=torch.randn(batch_size, 40, 9, 9),
            globals_vec=torch.randn(batch_size, 20),
            value_targets=torch.rand(batch_size),
            policy_targets=torch.rand(batch_size, policy_size),
            num_players=torch.tensor([2] * batch_size, dtype=torch.long),
        )
        assert batch.num_players is not None
        assert batch.num_players.shape == (batch_size,)

    def test_create_with_heuristics(self, batch_size, policy_size):
        """Test creating BatchData with heuristics."""
        batch = BatchData(
            features=torch.randn(batch_size, 40, 9, 9),
            globals_vec=torch.randn(batch_size, 20),
            value_targets=torch.rand(batch_size),
            policy_targets=torch.rand(batch_size, policy_size),
            heuristics=torch.randn(batch_size, 21),  # 21 fast heuristics
        )
        assert batch.heuristics is not None
        assert batch.heuristics.shape == (batch_size, 21)


# =============================================================================
# Parse Batch Tests
# =============================================================================


class TestParseBatch:
    """Tests for parse_batch function."""

    def test_extra_fields_must_be_handled_before_parsing(self, simple_batch):
        with pytest.raises(ValueError, match="after removing weights"):
            parse_batch((*simple_batch, torch.ones(1), torch.ones(1), torch.ones(1)))

    def test_streaming_multiplayer_values_and_fallback(self, simple_batch):
        features, globals_vec, targets, policy = simple_batch
        mp, counts = torch.ones(2, 4), torch.tensor([2, 3])
        for values in (mp, None):
            parsed = parse_batch(
                ((features, globals_vec), (targets, policy), values, counts),
                is_streaming=True, has_mp_values=True,
            )
            assert parsed.num_players is counts
            assert parsed.value_targets is (targets if values is None else mp)
            assert parsed.policy_targets is policy

    def test_parse_4_tuple(self, simple_batch):
        """Test parsing a 4-tuple batch."""
        batch = parse_batch(simple_batch, is_streaming=False)
        assert isinstance(batch, BatchData)
        assert batch.features.shape[0] == 8
        assert batch.globals_vec.shape[0] == 8
        assert batch.num_players is None

    def test_parse_5_tuple_with_num_players(self, batch_size, policy_size):
        """Test parsing a 5-tuple batch with num_players."""
        raw = (
            torch.randn(batch_size, 40, 9, 9),
            torch.randn(batch_size, 20),
            torch.rand(batch_size),
            torch.softmax(torch.randn(batch_size, policy_size), dim=1),
            torch.tensor([2] * batch_size, dtype=torch.long),  # num_players
        )
        batch = parse_batch(raw, is_streaming=False)
        assert batch.num_players is not None
        assert batch.heuristics is None

    def test_parse_5_tuple_with_heuristics(self, batch_size, policy_size):
        """Test parsing a 5-tuple batch with heuristics."""
        raw = (
            torch.randn(batch_size, 40, 9, 9),
            torch.randn(batch_size, 20),
            torch.rand(batch_size),
            torch.softmax(torch.randn(batch_size, policy_size), dim=1),
            torch.randn(batch_size, 21),  # heuristics (float)
        )
        batch = parse_batch(raw, is_streaming=False)
        assert batch.num_players is None
        assert batch.heuristics is not None

    def test_parse_6_tuple(self, batch_size, policy_size):
        """Test parsing a 6-tuple batch."""
        raw = (
            torch.randn(batch_size, 40, 9, 9),
            torch.randn(batch_size, 20),
            torch.rand(batch_size),
            torch.softmax(torch.randn(batch_size, policy_size), dim=1),
            torch.tensor([4] * batch_size, dtype=torch.long),  # num_players
            torch.randn(batch_size, 49),  # full heuristics
        )
        batch = parse_batch(raw, is_streaming=False)
        assert batch.num_players is not None
        assert batch.heuristics is not None
        assert batch.heuristics.shape == (batch_size, 49)

    def test_parse_streaming(self, streaming_batch):
        """Test parsing a streaming format batch."""
        batch = parse_batch(streaming_batch, is_streaming=True)
        assert isinstance(batch, BatchData)
        assert batch.features.shape[0] == 8


# =============================================================================
# Transfer Batch Tests
# =============================================================================


class TestTransferBatchToDevice:
    """Tests for transfer_batch_to_device function."""

    def test_transfer_to_same_device(self, simple_batch, device):
        """Test transferring batch when already on target device."""
        batch = parse_batch(simple_batch, is_streaming=False)
        transferred = transfer_batch_to_device(batch, device)
        assert transferred.features.device == device
        assert transferred.globals_vec.device == device

    def test_transfer_with_optional_fields(self, batch_size, policy_size, device):
        """Test transferring batch with optional fields."""
        batch = BatchData(
            features=torch.randn(batch_size, 40, 9, 9),
            globals_vec=torch.randn(batch_size, 20),
            value_targets=torch.rand(batch_size),
            policy_targets=torch.rand(batch_size, policy_size),
            num_players=torch.tensor([2] * batch_size, dtype=torch.long),
            heuristics=torch.randn(batch_size, 21),
        )
        transferred = transfer_batch_to_device(batch, device)
        assert transferred.num_players.device == device
        assert transferred.heuristics.device == device


# =============================================================================
# Policy Processing Tests
# =============================================================================


class TestPadPolicyTargets:
    """Tests for pad_policy_targets function."""

    def test_pad_when_smaller(self, batch_size):
        """Test padding when targets are smaller than model policy size."""
        targets = torch.randn(batch_size, 64)
        padded = pad_policy_targets(targets, model_policy_size=128)
        assert padded.shape == (batch_size, 128)
        # Verify padding is zeros
        assert torch.all(padded[:, 64:] == 0)

    def test_no_pad_when_same_size(self, batch_size):
        """Test no padding when sizes match."""
        targets = torch.randn(batch_size, 64)
        padded = pad_policy_targets(targets, model_policy_size=64)
        assert padded.shape == (batch_size, 64)
        assert torch.equal(padded, targets)


class TestApplyLabelSmoothing:
    """Tests for apply_label_smoothing function."""

    def test_no_smoothing_when_epsilon_zero(self, batch_size, policy_size):
        """Test no change when epsilon is 0."""
        targets = torch.softmax(torch.randn(batch_size, policy_size), dim=1)
        valid_mask = torch.ones(batch_size, dtype=torch.bool)
        smoothed = apply_label_smoothing(targets, epsilon=0.0, valid_mask=valid_mask)
        assert torch.allclose(smoothed, targets)

    def test_smoothing_stays_on_target_support(self):
        """Only supported moves can share mass, including on one-hot and value-only rows."""
        targets = torch.tensor([[0.8, 0.2, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        smoothed = apply_label_smoothing(targets, epsilon=0.1, valid_mask=targets.sum(dim=1) > 0)
        expected = torch.tensor([[0.77, 0.23, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        torch.testing.assert_close(smoothed, expected)
        torch.testing.assert_close(smoothed.sum(dim=1), targets.sum(dim=1))


class TestValidatePolicyTargets:
    """Tests for validate_policy_targets function."""

    def test_valid_normalized_targets(self, batch_size, policy_size):
        """Test validation passes for normalized targets."""
        targets = torch.softmax(torch.randn(batch_size, policy_size), dim=1)
        valid_mask = torch.ones(batch_size, dtype=torch.bool)
        result = validate_policy_targets(targets, valid_mask, batch_idx=0)
        assert result is None

    def test_severely_denormalized_raises(self, batch_size, policy_size):
        """Test validation raises for severely denormalized targets."""
        targets = torch.ones(batch_size, policy_size) * 0.1  # Sums to policy_size * 0.1
        valid_mask = torch.ones(batch_size, dtype=torch.bool)
        with pytest.raises(ValueError, match="severely denormalized"):
            validate_policy_targets(targets, valid_mask, batch_idx=0)


# =============================================================================
# Loss Computation Tests
# =============================================================================


class TestComputeValueLoss:
    """Tests for compute_value_loss function."""

    def test_scalar_value_loss(self, batch_size, device):
        """Test computing scalar value loss."""
        value_pred = torch.randn(batch_size, 1)
        value_targets = torch.rand(batch_size)
        criterion = nn.MSELoss()
        loss = compute_value_loss(
            value_pred, value_targets, num_players=None,
            use_multi_player=False, value_criterion=criterion, device=device
        )
        assert loss.ndim == 0  # Scalar
        assert loss.item() >= 0

    def test_multi_player_value_loss_fallback(self, batch_size, device):
        """Test multi-player loss falls back to MSE when module unavailable."""
        # Just ensure it doesn't crash
        value_pred = torch.randn(batch_size, 4)
        value_targets = torch.rand(batch_size, 4)
        criterion = nn.MSELoss()
        loss = compute_value_loss(
            value_pred, value_targets, num_players=4,
            use_multi_player=True, value_criterion=criterion, device=device
        )
        assert loss.ndim == 0


class TestComputePolicyLoss:
    """Tests for compute_policy_loss function."""

    def test_basic_policy_loss(self, batch_size, policy_size, device):
        """Test computing basic policy loss."""
        policy_pred = torch.randn(batch_size, policy_size)
        policy_targets = torch.softmax(torch.randn(batch_size, policy_size), dim=1)
        config = TrainStepConfig()
        value_targets = torch.rand(batch_size)

        loss, log_probs = compute_policy_loss(
            policy_pred, policy_targets, config, value_targets, device
        )
        assert loss.ndim == 0
        assert log_probs.shape == (batch_size, policy_size)


class TestComputeEntropyBonus:
    """Tests for compute_entropy_bonus function."""

    def test_no_bonus_when_weight_zero(self, batch_size, policy_size, device):
        """Test no entropy bonus when weight is 0."""
        log_probs = torch.log_softmax(torch.randn(batch_size, policy_size), dim=1)
        bonus = compute_entropy_bonus(log_probs, entropy_weight=0.0, device=device)
        assert bonus.item() == 0.0

    def test_bonus_applied_when_weight_positive(self, batch_size, policy_size, device):
        """Test entropy bonus applied when weight > 0."""
        log_probs = torch.log_softmax(torch.randn(batch_size, policy_size), dim=1)
        bonus = compute_entropy_bonus(log_probs, entropy_weight=0.01, device=device)
        assert bonus.item() != 0.0


# =============================================================================
# LossComponents Tests
# =============================================================================


class TestLossComponents:
    """Tests for LossComponents dataclass."""

    def test_total_with_basic_losses(self, device):
        """Test total computation with basic losses."""
        losses = LossComponents(
            value_loss=torch.tensor(0.5, device=device),
            policy_loss=torch.tensor(0.3, device=device),
        )
        assert torch.isclose(losses.total, torch.tensor(0.8, device=device))

    def test_total_with_all_losses(self, device):
        """Test total computation with all loss components."""
        losses = LossComponents(
            value_loss=torch.tensor(0.5, device=device),
            policy_loss=torch.tensor(0.3, device=device),
            rank_loss=torch.tensor(0.1, device=device),
            aux_loss=torch.tensor(0.05, device=device),
            entropy_bonus=torch.tensor(-0.02, device=device),
        )
        expected = 0.5 + 0.3 + 0.1 + 0.05 + (-0.02)
        assert torch.isclose(losses.total, torch.tensor(expected, device=device))

    def test_as_dict(self, device):
        """Test as_dict returns correct structure."""
        losses = LossComponents(
            value_loss=torch.tensor(0.5, device=device),
            policy_loss=torch.tensor(0.3, device=device),
            rank_loss=torch.tensor(0.1, device=device),
        )
        d = losses.as_dict()
        assert "value" in d
        assert "policy" in d
        assert "rank" in d


# =============================================================================
# Config and Context Tests
# =============================================================================


class TestTrainStepConfig:
    """Tests for TrainStepConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = TrainStepConfig()
        assert config.policy_weight == 1.0
        assert config.gradient_accumulation_steps == 1
        assert config.use_mixed_precision is False
        assert config.model_version == "v2"

    def test_custom_values(self):
        """Test custom configuration values."""
        config = TrainStepConfig(
            policy_weight=0.5,
            use_mixed_precision=True,
            gradient_accumulation_steps=4,
        )
        assert config.policy_weight == 0.5
        assert config.use_mixed_precision is True
        assert config.gradient_accumulation_steps == 4


class TestTrainStepContext:
    """Tests for TrainStepContext dataclass."""

    def test_default_value_criterion(self, simple_model, optimizer, device):
        """Test that default value criterion is created."""
        config = TrainStepConfig()
        context = TrainStepContext(
            model=simple_model,
            optimizer=optimizer,
            device=device,
            config=config,
        )
        assert context.value_criterion is not None
        assert isinstance(context.value_criterion, nn.MSELoss)


class TestTrainStepResult:
    """Tests for TrainStepResult dataclass."""

    def test_basic_result(self):
        """Test creating a basic result."""
        result = TrainStepResult(
            loss=0.5,
            value_loss=0.3,
            policy_loss=0.2,
        )
        assert result.loss == 0.5
        assert result.skipped is False
        assert result.error is None

    def test_skipped_result(self):
        """Test creating a skipped result."""
        result = TrainStepResult(
            loss=0.0,
            value_loss=0.0,
            policy_loss=0.0,
            skipped=True,
            error="Circuit breaker open",
        )
        assert result.skipped is True
        assert result.error is not None


# =============================================================================
# Integration Tests
# =============================================================================


class TestRunTrainingStep:
    """Integration tests for run_training_step function."""

    def test_basic_training_step(self, simple_batch, simple_model, optimizer, device):
        """Test a basic training step execution."""
        config = TrainStepConfig()
        context = TrainStepContext(
            model=simple_model,
            optimizer=optimizer,
            device=device,
            config=config,
        )

        result = run_training_step(
            context=context,
            raw_batch=simple_batch,
            batch_idx=0,
            is_streaming=False,
        )

        assert isinstance(result, TrainStepResult)
        assert not result.skipped
        assert result.loss > 0
        assert result.value_loss >= 0
        assert result.policy_loss >= 0

    def test_training_step_with_streaming(self, streaming_batch, simple_model, optimizer, device):
        """Test training step with streaming batch format."""
        config = TrainStepConfig()
        context = TrainStepContext(
            model=simple_model,
            optimizer=optimizer,
            device=device,
            config=config,
        )

        result = run_training_step(
            context=context,
            raw_batch=streaming_batch,
            batch_idx=0,
            is_streaming=True,
        )

        assert isinstance(result, TrainStepResult)
        assert not result.skipped


@pytest.mark.parametrize(
    ("values", "weights"),
    [
        ([1.0, -1.0], [1.5, 0.5]),
        ([[1.0], [-1.0]], [1.5, 0.5]),
        ([[1, -1], [-1, 1]], [1.0, 1.0]),
        ([[1, 0, -1, 0], [-1, 1, 0, 0]], [1.0, 1.0]),
        ([[1, 1 / 3, -1, -1 / 3], [-1, -1 / 3, 1, 1 / 3]], [1.0, 1.0]),
    ],
)
def test_outcome_weight_requires_actor_relative_targets(values, weights, device):
    # Different row losses expose opposing weight errors that would otherwise cancel.
    logits = torch.tensor([[0.0, 0.0], [2.0, -1.0]], requires_grad=True)
    loss, _ = compute_policy_loss(
        logits,
        torch.eye(2),
        TrainStepConfig(enable_outcome_weighted_policy=True),
        torch.tensor(values, dtype=torch.float32),
        device,
    )
    per_row = nn.functional.cross_entropy(logits, torch.tensor([0, 1]), reduction="none")
    expected = (per_row * torch.tensor(weights)).mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits)[0], torch.autograd.grad(expected, logits)[0]
    )


@pytest.mark.parametrize("row", [[-1.0, 2.0], [-1.0, 1.0], [-1.0, 0.0]])
def test_negative_policy_is_rejected_even_when_masked(row):
    targets = torch.tensor([[0.0, 0.0], row])
    with pytest.raises(ValueError, match="negative"):
        validate_policy_targets(targets, targets.sum(dim=1) > 0, batch_idx=7)


@pytest.mark.parametrize("last", [False, True])
def test_completed_window_releases_gradients(simple_model, optimizer, device, simple_batch, last):
    config = TrainStepConfig(gradient_accumulation_steps=3 if last else 2)
    context = TrainStepContext(simple_model, optimizer, device, config)
    first = run_training_step(context, simple_batch, batch_idx=0)
    assert first.grad_norm is None and context.accumulation_counter == 1
    assert any(p.grad is not None for p in simple_model.parameters())
    final = run_training_step(context, simple_batch, batch_idx=1, is_last_batch=last)
    assert final.grad_norm is not None and context.accumulation_counter == 0
    assert all(p.grad is None for p in simple_model.parameters())


def test_bad_loss_aborts_pending_window(simple_model, optimizer, device, simple_batch):
    context = TrainStepContext(
        simple_model, optimizer, device, TrainStepConfig(gradient_accumulation_steps=2)
    )
    run_training_step(context, simple_batch, batch_idx=0)
    assert context.accumulation_counter == 1
    x, globals_vec, values, policy = simple_batch
    bad_batch = (x, globals_vec, torch.full_like(values, float("nan")), policy)
    skipped = run_training_step(context, bad_batch, batch_idx=1)
    assert skipped.skipped and skipped.error == "Non-finite total loss"
    assert context.accumulation_counter == 0 and not optimizer.state
    assert all(p.grad is None for p in simple_model.parameters())


@pytest.mark.parametrize("masked", [False, True])
def test_extreme_policy_logits_use_shared_bounds_before_loss(masked, device):
    logits = torch.tensor([[100.0, -200.0, -1e9 if masked else 0.0]])
    targets = torch.tensor([[0.0, 1.0, 0.0]])
    loss, log_probs = compute_policy_loss(
        logits, targets, TrainStepConfig(), torch.tensor([0.0]), device
    )
    expected = torch.tensor([[30.0, -30.0, -torch.inf if masked else 0.0]]).log_softmax(dim=1)
    torch.testing.assert_close(log_probs, expected)
    torch.testing.assert_close(loss, -expected[0, 1])


@pytest.mark.parametrize(
    ("configured", "row_count", "expected"), [(2, None, 0.0), (3, None, 1 / 3), (4, None, 0.5), (4, 2, 0.0)]
)
def test_configured_seats_are_used_without_row_counts(configured, row_count, expected, device):
    class SeatModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.values = nn.Parameter(torch.tensor([[0.0, 0.0, 1.0, 1.0]]))

        def forward(self, features, globals_vec):
            return self.values, torch.zeros(1, 2)

    model = SeatModel()
    context = TrainStepContext(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        device,
        TrainStepConfig(use_multi_player_loss=True, num_players=configured),
    )
    batch = (torch.zeros(1, 1), torch.zeros(1, 1), torch.zeros(1, 4), torch.zeros(1, 2))
    if row_count is not None:
        batch += (torch.tensor([row_count]),)
    result = run_training_step(context, batch, batch_idx=0)
    assert not result.skipped
    assert result.value_loss == pytest.approx(expected)
