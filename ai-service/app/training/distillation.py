"""Model Distillation Pipeline for RingRift AI.

.. note:: Integration Complete (2025-12-20)
    This module is now re-exported from app/training/training_enhancements.py.
    All distillation classes are available from the unified training API:

        from app.training.training_enhancements import (
            DistillationConfig,
            DistillationTrainer,
            EnsembleTeacher,
            SoftTargetLoss,
            create_distillation_trainer,
            distill_checkpoint_ensemble,
        )

Knowledge distillation compresses a large teacher model (or ensemble)
into a smaller, faster student model while preserving performance.

Use cases:
1. Compress ensemble into single model for faster inference
2. Create lightweight models for edge deployment
3. Transfer knowledge from multiple training runs

Usage:
    from app.training.distillation import DistillationTrainer, DistillationConfig

    config = DistillationConfig(
        temperature=3.0,
        alpha=0.7,  # Weight of soft targets vs hard targets
    )

    trainer = DistillationTrainer(
        teacher_model=teacher,
        student_model=student,
        config=config,
    )

    for batch in dataloader:
        loss = trainer.train_step(batch)
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

from app.utils.torch_utils import get_device, safe_load_checkpoint

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None
    nn = None
    F = None


@dataclass
class DistillationConfig:
    """Configuration for knowledge distillation."""
    temperature: float = 3.0  # Softmax temperature for soft targets
    alpha: float = 0.7  # Weight of soft targets (1-alpha = hard targets)
    value_temperature: float = 1.0  # Temperature for value head
    policy_temperature: float | None = None  # Defaults to temperature when unset
    use_attention_transfer: bool = False  # Transfer attention maps
    attention_beta: float = 0.1  # Weight of attention loss
    use_hint_loss: bool = False  # Use intermediate layer hints
    hint_layers: list[str] | None = None  # Layer names for hint loss
    hint_beta: float = 0.5  # Weight of hint loss

    def __post_init__(self) -> None:
        if self.policy_temperature is None:
            self.policy_temperature = self.temperature
        for name, val in (
            ("temperature", self.temperature),
            ("value_temperature", self.value_temperature),
            ("policy_temperature", self.policy_temperature),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {val}")
        if not math.isfinite(self.alpha) or not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must be finite and in [0, 1], got {self.alpha}")


class SoftTargetLoss(nn.Module):
    """Soft target cross-entropy loss for distillation."""

    def __init__(self, temperature: float = 3.0):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        self.temperature = temperature

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Compute soft target loss.

        Args:
            student_logits: Student model logits
            teacher_logits: Teacher model logits

        Returns:
            Soft target KL divergence loss
        """
        T = self.temperature
        student_soft = F.log_softmax(student_logits / T, dim=-1)
        teacher_soft = F.softmax(teacher_logits / T, dim=-1)
        loss = F.kl_div(student_soft, teacher_soft, reduction="batchmean") * (T * T)
        return loss


class DistillationTrainer:
    """Trains a student model to mimic a teacher model.

    Combines soft targets from teacher with hard ground truth labels.
    """

    def __init__(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        config: DistillationConfig,
        optimizer: torch.optim.Optimizer | None = None,
        device: torch.device | None = None,
    ):
        """Initialize distillation trainer.

        Args:
            teacher_model: Pre-trained teacher model
            student_model: Student model to train
            config: Distillation configuration
            optimizer: Optimizer for student model
            device: Training device
        """
        if not HAS_TORCH:
            raise ImportError("PyTorch not available")

        self.teacher = teacher_model
        self.student = student_model
        self.config = config
        self.optimizer = optimizer
        self.device = device or get_device(prefer_gpu=True)

        # Move models to device
        self.teacher = self.teacher.to(self.device)
        self.student = self.student.to(self.device)

        # Teacher in eval mode (no gradients)
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

        # Loss functions
        policy_temp = (
            config.policy_temperature
            if config.policy_temperature is not None
            else config.temperature
        )
        self.soft_loss = SoftTargetLoss(policy_temp)
        self.hard_loss = nn.CrossEntropyLoss()
        self.value_loss = nn.MSELoss()

        # Statistics
        self.step_count = 0
        self.total_loss = 0.0
        self.soft_loss_sum = 0.0
        self.hard_loss_sum = 0.0

    def train_step(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor | None = None,
        value_targets: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Perform a single distillation training step.

        Args:
            inputs: Input batch
            targets: Hard targets (optional)
            value_targets: Value targets (optional)

        Returns:
            Dictionary of loss values
        """
        self.student.train()
        inputs = inputs.to(self.device)

        # Get teacher outputs (no gradients)
        with torch.no_grad():
            teacher_output = self.teacher(inputs)
            if isinstance(teacher_output, tuple):
                teacher_value, teacher_policy = teacher_output[:2]
            else:
                teacher_value = teacher_output
                teacher_policy = None

        # Get student outputs
        student_output = self.student(inputs)
        if isinstance(student_output, tuple):
            student_value, student_policy = student_output[:2]
        else:
            student_value = student_output
            student_policy = None

        # Compute losses
        losses = {}

        # Value distillation loss
        value_distill_loss = F.mse_loss(
            student_value / self.config.value_temperature,
            teacher_value / self.config.value_temperature,
        ) * (self.config.value_temperature ** 2)
        losses["value_distill"] = value_distill_loss.item()

        soft_total = value_distill_loss

        # Policy distillation loss
        if student_policy is not None and teacher_policy is not None:
            policy_distill_loss = self.soft_loss(student_policy, teacher_policy)
            losses["policy_distill"] = policy_distill_loss.item()
            soft_total = soft_total + policy_distill_loss

        def _align_value_pred(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            if pred.shape == target.shape:
                return pred
            if pred.numel() == target.numel():
                return pred.reshape_as(target)
            return pred

        hard_total: torch.Tensor | None = None

        # Hard target loss (if targets provided)
        if targets is not None:
            targets = targets.to(self.device)
            if student_policy is not None:
                hard_loss = self.hard_loss(student_policy, targets)
            else:
                target_f = targets.float()
                hard_loss = F.mse_loss(_align_value_pred(student_value, target_f), target_f)
            losses["hard"] = hard_loss.item()
            hard_total = hard_loss

        # Value hard target loss
        if value_targets is not None:
            value_targets = value_targets.to(self.device).float()
            value_hard_loss = F.mse_loss(
                _align_value_pred(student_value, value_targets),
                value_targets,
            )
            losses["value_hard"] = value_hard_loss.item()
            hard_total = value_hard_loss if hard_total is None else (hard_total + value_hard_loss)

        if hard_total is not None:
            total_loss = self.config.alpha * soft_total + (1.0 - self.config.alpha) * hard_total
        else:
            total_loss = soft_total

        losses["total"] = total_loss.item()

        # Backward pass
        if self.optimizer:
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

        self.step_count += 1
        self.total_loss += total_loss.item()
        self.soft_loss_sum += soft_total.item()
        if hard_total is not None:
            self.hard_loss_sum += hard_total.item()

        return losses

    def get_stats(self) -> dict[str, float]:
        """Get training statistics."""
        return {
            "steps": self.step_count,
            "avg_loss": self.total_loss / max(1, self.step_count),
        }


class EnsembleTeacher:
    """Combines multiple models into a single teacher for distillation."""

    def __init__(
        self,
        models: list[nn.Module],
        weights: list[float] | None = None,
        device: torch.device | None = None,
    ):
        """Initialize ensemble teacher.

        Args:
            models: List of teacher models
            weights: Optional weights for each model (default: uniform)
            device: Training device
        """
        if not HAS_TORCH:
            raise ImportError("PyTorch not available")

        if not models:
            raise ValueError("EnsembleTeacher requires at least one model")

        self.models = models
        self.device = device or get_device(prefer_gpu=True)

        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            if len(weights) != len(models):
                raise ValueError(
                    f"weights length ({len(weights)}) must match models length ({len(models)})"
                )
            if any((not math.isfinite(w)) or w < 0.0 for w in weights):
                raise ValueError("weights must be finite and non-negative")
            total = sum(weights)
            if total <= 0.0:
                raise ValueError("sum of weights must be > 0")
            self.weights = [w / total for w in weights]

        # Move models to device and set eval mode
        self.to(self.device)
        self.eval()
        for param in self.parameters():
            param.requires_grad = False

    def to(self, device: torch.device) -> EnsembleTeacher:
        """Move all member models to the specified device."""
        self.device = device
        for model in self.models:
            model.to(device)
        return self

    def eval(self) -> EnsembleTeacher:
        """Set all member models to evaluation mode."""
        for model in self.models:
            model.eval()
        return self

    def parameters(self):
        """Yield parameters from all member models."""
        for model in self.models:
            yield from model.parameters()

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Get weighted ensemble predictions."""
        inputs = inputs.to(self.device)

        values = []
        policies = []
        policy_weight_sum = 0.0

        with torch.no_grad():
            for model, weight in zip(self.models, self.weights, strict=True):
                output = model(inputs)
                if isinstance(output, tuple):
                    v, p = output[:2]
                    values.append(v * weight)
                    if p is not None:
                        policies.append(p * weight)
                        policy_weight_sum += weight
                else:
                    values.append(output * weight)

        # Weighted average
        ensemble_value = torch.stack(values, dim=0).sum(dim=0)

        if policies and policy_weight_sum > 0.0:
            ensemble_policy = torch.stack(policies, dim=0).sum(dim=0) / policy_weight_sum
        else:
            ensemble_policy = None

        return ensemble_value, ensemble_policy

    def __call__(self, inputs: torch.Tensor):
        return self.forward(inputs)


def create_distillation_trainer(
    teacher: nn.Module | list[nn.Module],
    student: nn.Module,
    temperature: float = 3.0,
    alpha: float = 0.7,
    learning_rate: float = 1e-4,
) -> DistillationTrainer:
    """Factory function to create a distillation trainer.

    Args:
        teacher: Teacher model or list of models for ensemble
        student: Student model to train
        temperature: Softmax temperature
        alpha: Weight of soft targets
        learning_rate: Learning rate for student

    Returns:
        Configured DistillationTrainer
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch not available")

    # Create ensemble if multiple teachers
    if isinstance(teacher, list):
        teacher = EnsembleTeacher(teacher)

    config = DistillationConfig(
        temperature=temperature,
        alpha=alpha,
    )

    optimizer = torch.optim.Adam(student.parameters(), lr=learning_rate)

    return DistillationTrainer(
        teacher_model=teacher,
        student_model=student,
        config=config,
        optimizer=optimizer,
    )


def distill_checkpoint_ensemble(
    checkpoint_paths: list[Path],
    student_model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    epochs: int = 10,
    temperature: float = 3.0,
    learning_rate: float = 1e-4,
) -> nn.Module:
    """Distill knowledge from multiple checkpoints into a single model.

    Args:
        checkpoint_paths: Paths to teacher model checkpoints
        student_model: Student model architecture
        dataloader: Training data
        epochs: Number of training epochs
        temperature: Distillation temperature
        learning_rate: Learning rate

    Returns:
        Trained student model
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch not available")

    if not checkpoint_paths:
        raise ValueError("checkpoint_paths must not be empty")

    # Load teacher models
    device = get_device(prefer_gpu=True)
    teachers = []

    for path in checkpoint_paths:
        checkpoint = safe_load_checkpoint(path, map_location=device, warn_on_unsafe=False)
        state_dict = (
            checkpoint.get("model_state_dict")
            or checkpoint.get("state_dict")
            or checkpoint
            if isinstance(checkpoint, dict)
            else checkpoint
        )
        # Deep-copy student architecture so parameterized models (non-empty __init__) work
        teacher = copy.deepcopy(student_model).to(device)
        teacher.load_state_dict(state_dict)
        teachers.append(teacher)

    logger.info(f"[Distillation] Loaded {len(teachers)} teacher models")

    # Create ensemble teacher
    ensemble = EnsembleTeacher(teachers, device=device)

    # Create trainer
    config = DistillationConfig(temperature=temperature)
    optimizer = torch.optim.Adam(student_model.parameters(), lr=learning_rate)

    trainer = DistillationTrainer(
        teacher_model=ensemble,
        student_model=student_model,
        config=config,
        optimizer=optimizer,
        device=device,
    )

    # Training loop
    for epoch in range(epochs):
        epoch_loss = 0.0
        num_batches = 0

        for batch in dataloader:
            if isinstance(batch, (tuple, list)):
                inputs = batch[0]
                targets = batch[1] if len(batch) > 1 else None
                value_targets = batch[2] if len(batch) > 2 else None
            else:
                inputs = batch
                targets = None
                value_targets = None

            losses = trainer.train_step(inputs, targets, value_targets)
            epoch_loss += losses["total"]
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        logger.info(f"[Distillation] Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}")

    return student_model
