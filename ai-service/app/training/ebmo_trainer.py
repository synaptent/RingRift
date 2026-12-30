"""EBMO Training Loop.

Training infrastructure for Energy-Based Move Optimization networks
using contrastive learning on game data.

Features:
- Contrastive energy loss
- Outcome-weighted loss
- Learning rate scheduling
- Checkpointing
- Validation
- Integration with existing training infrastructure

Usage:
    from app.training.ebmo_trainer import EBMOTrainer, EBMOTrainingConfig

    config = EBMOTrainingConfig(
        epochs=100,
        batch_size=64,
        learning_rate=0.001,
    )

    trainer = EBMOTrainer(config)
    trainer.train(
        train_data_dir="data/train",
        val_data_dir="data/val",
        output_dir="models/ebmo",
    )
"""

from __future__ import annotations

import contextlib
import glob
import logging
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from app.ai.feature_versions import refuse_if_version_gets_lost
from app.utils.torch_utils import get_device, safe_load_checkpoint

from ..ai.ebmo_network import (
    EBMOConfig,
    EBMONetwork,
    combined_ebmo_loss,
    save_ebmo_model,
)
from .ebmo_dataset import (
    create_ebmo_dataloader,
    generate_synthetic_ebmo_data,
)

logger = logging.getLogger(__name__)


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a finite real number (excluding bool)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class EBMOTrainingConfig:
    """Configuration for EBMO training."""

    # Training parameters
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0

    # Loss weights
    contrastive_temperature: float = 0.1
    outcome_weight: float = 0.5

    # Learning rate schedule
    lr_scheduler: str = "cosine"  # "cosine", "step", "plateau", "none"
    lr_warmup_epochs: int = 5
    lr_decay_factor: float = 0.1
    lr_decay_epochs: list[int] = field(default_factory=lambda: [60, 80])

    # Data
    num_negatives: int = 15
    hard_negative_ratio: float = 0.3
    num_workers: int = 4
    preload_data: bool = True

    # Checkpointing
    checkpoint_dir: str = "checkpoints/ebmo"
    checkpoint_every: int = 10
    keep_last_n_checkpoints: int = 5

    # Validation
    val_every: int = 5
    early_stopping_patience: int = 20

    # Hardware
    device: str = "auto"  # "auto", "cuda", "mps", "cpu"
    mixed_precision: bool = True

    # Network config (optional override)
    network_config: EBMOConfig | None = None

    # Logging
    log_every: int = 50
    wandb_project: str | None = None
    experiment_name: str = "ebmo_training"

    def __post_init__(self) -> None:
        if isinstance(self.epochs, bool) or self.epochs < 0:
            raise ValueError(f"epochs must be >= 0, got {self.epochs!r}")
        if isinstance(self.batch_size, bool) or self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size!r}")
        if not _is_finite_number(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0, got {self.learning_rate!r}")
        if not _is_finite_number(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay!r}")
        if not _is_finite_number(self.gradient_clip) or self.gradient_clip <= 0.0:
            raise ValueError(f"gradient_clip must be finite and > 0, got {self.gradient_clip!r}")
        if (
            not _is_finite_number(self.contrastive_temperature)
            or self.contrastive_temperature <= 0.0
        ):
            raise ValueError(
                f"contrastive_temperature must be finite and > 0, got {self.contrastive_temperature!r}"
            )
        if not _is_finite_number(self.outcome_weight) or self.outcome_weight < 0.0:
            raise ValueError(
                f"outcome_weight must be finite and >= 0, got {self.outcome_weight!r}"
            )
        valid_schedulers = ("cosine", "step", "plateau", "none")
        if self.lr_scheduler not in valid_schedulers:
            raise ValueError(
                f"lr_scheduler must be one of {valid_schedulers}, got {self.lr_scheduler!r}"
            )
        if isinstance(self.lr_warmup_epochs, bool) or self.lr_warmup_epochs < 0:
            raise ValueError(
                f"lr_warmup_epochs must be >= 0, got {self.lr_warmup_epochs!r}"
            )
        if isinstance(self.num_negatives, bool) or self.num_negatives <= 0:
            raise ValueError(f"num_negatives must be > 0, got {self.num_negatives!r}")
        if (
            not _is_finite_number(self.hard_negative_ratio)
            or not 0.0 <= self.hard_negative_ratio <= 1.0
        ):
            raise ValueError(
                f"hard_negative_ratio must be in [0.0, 1.0], got {self.hard_negative_ratio!r}"
            )
        if isinstance(self.checkpoint_every, bool) or self.checkpoint_every < 0:
            raise ValueError(
                f"checkpoint_every must be >= 0, got {self.checkpoint_every!r}"
            )
        if isinstance(self.keep_last_n_checkpoints, bool) or self.keep_last_n_checkpoints < 0:
            raise ValueError(
                f"keep_last_n_checkpoints must be >= 0, got {self.keep_last_n_checkpoints!r}"
            )
        if isinstance(self.val_every, bool) or self.val_every < 0:
            raise ValueError(f"val_every must be >= 0, got {self.val_every!r}")
        if isinstance(self.early_stopping_patience, bool) or self.early_stopping_patience <= 0:
            raise ValueError(
                f"early_stopping_patience must be > 0, got {self.early_stopping_patience!r}"
            )
        if isinstance(self.log_every, bool) or self.log_every <= 0:
            raise ValueError(f"log_every must be > 0, got {self.log_every!r}")


# =============================================================================
# Training Metrics
# =============================================================================


@dataclass
class TrainingMetrics:
    """Metrics tracked during training."""

    epoch: int = 0
    train_loss: float = 0.0
    train_contrastive_loss: float = 0.0
    train_outcome_loss: float = 0.0
    val_loss: float = 0.0
    val_contrastive_loss: float = 0.0
    learning_rate: float = 0.0
    samples_per_second: float = 0.0
    epoch_time: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "epoch": self.epoch,
            "train/loss": self.train_loss,
            "train/contrastive": self.train_contrastive_loss,
            "train/outcome": self.train_outcome_loss,
            "val/loss": self.val_loss,
            "val/contrastive": self.val_contrastive_loss,
            "lr": self.learning_rate,
            "throughput": self.samples_per_second,
            "epoch_time": self.epoch_time,
        }


# =============================================================================
# EBMO Trainer
# =============================================================================


class EBMOTrainer:
    """Trainer for EBMO networks.

    Handles:
    - Model initialization
    - Training loop with contrastive loss
    - Learning rate scheduling
    - Checkpointing
    - Validation
    - Early stopping
    """

    def __init__(self, config: EBMOTrainingConfig | None = None):
        """Initialize trainer.

        Args:
            config: Training configuration
        """
        self.config = config or EBMOTrainingConfig()

        # Device selection
        self.device = self._select_device()
        logger.info(f"[EBMOTrainer] Using device: {self.device}")

        # Model
        network_config = self.config.network_config or EBMOConfig()
        self.model = EBMONetwork(network_config)
        self.model.to(self.device)

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Learning rate scheduler
        self.scheduler = self._create_scheduler()

        # Mixed precision
        self.scaler = torch.amp.GradScaler("cuda") if (
            self.config.mixed_precision and self.device.type == "cuda"
        ) else None

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.history: list[TrainingMetrics] = []

    def _select_device(self) -> torch.device:
        """Select training device using canonical implementation."""
        if self.config.device == "auto":
            return get_device(prefer_gpu=True)
        return torch.device(self.config.device)

    def _create_scheduler(self) -> Any | None:
        """Create learning rate scheduler."""
        if self.config.lr_scheduler == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, self.config.epochs - self.config.lr_warmup_epochs),
            )
        elif self.config.lr_scheduler == "step":
            return optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=self.config.lr_decay_epochs,
                gamma=self.config.lr_decay_factor,
            )
        elif self.config.lr_scheduler == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=self.config.lr_decay_factor,
                patience=5,
            )
        return None

    def _warmup_lr(self, epoch: int) -> None:
        """Apply learning rate warmup."""
        if epoch < self.config.lr_warmup_epochs:
            warmup_factor = (epoch + 1) / self.config.lr_warmup_epochs
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.config.learning_rate * warmup_factor

    def train(
        self,
        train_data_dir: str = "data/train",
        val_data_dir: str | None = None,
        output_dir: str = "models/ebmo",
        train_data_paths: list[str] | None = None,
        val_data_paths: list[str] | None = None,
        resume_from: str | None = None,
    ) -> dict[str, Any]:
        """Run training loop.

        Args:
            train_data_dir: Directory with training data
            val_data_dir: Directory with validation data
            output_dir: Output directory for models
            train_data_paths: Explicit paths to training files
            val_data_paths: Explicit paths to validation files
            resume_from: Checkpoint to resume from

        Returns:
            Training results dict
        """
        # Setup output directories
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        checkpoint_path = Path(self.config.checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # Resume from checkpoint if specified
        if resume_from:
            self._load_checkpoint(resume_from)

        # Create data loaders
        train_loader = self._create_dataloader(
            train_data_dir,
            train_data_paths,
            shuffle=True,
        )
        val_loader = None
        if val_data_dir or val_data_paths:
            val_loader = self._create_dataloader(
                val_data_dir,
                val_data_paths,
                shuffle=False,
            )

        logger.info(f"[EBMOTrainer] Starting training for {self.config.epochs} epochs")
        logger.info(f"[EBMOTrainer] Training samples: ~{len(train_loader) * self.config.batch_size}")

        start_time = time.time()
        epochs_completed = 0

        try:
            for epoch in range(self.current_epoch, self.config.epochs):
                self.current_epoch = epoch

                # Warmup LR
                self._warmup_lr(epoch)

                # Train epoch
                train_metrics = self._train_epoch(train_loader, epoch)

                # Validation
                val_metrics = {}
                ran_validation = bool(
                    val_loader
                    and self.config.val_every > 0
                    and (epoch + 1) % self.config.val_every == 0
                )
                if ran_validation:
                    val_metrics = self._validate(val_loader)
                    train_metrics.val_loss = val_metrics.get("loss", 0.0)
                    train_metrics.val_contrastive_loss = val_metrics.get("contrastive", 0.0)

                current_loss = (
                    train_metrics.val_loss if ran_validation else train_metrics.train_loss
                )

                # Update learning rate
                if self.scheduler:
                    if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        if (val_loader is None or ran_validation) and math.isfinite(current_loss):
                            self.scheduler.step(current_loss)
                    elif epoch >= self.config.lr_warmup_epochs:
                        self.scheduler.step()

                train_metrics.learning_rate = self.optimizer.param_groups[0]["lr"]

                # Record history
                self.history.append(train_metrics)
                epochs_completed += 1

                # Checkpointing
                if (
                    self.config.checkpoint_every > 0
                    and (epoch + 1) % self.config.checkpoint_every == 0
                ):
                    self._save_checkpoint(checkpoint_path / f"checkpoint_epoch_{epoch+1}.pt")

                # Best model (ignore non-finite losses such as -inf/NaN)
                if math.isfinite(current_loss) and current_loss < self.best_val_loss:
                    self.best_val_loss = current_loss
                    self.patience_counter = 0
                    save_ebmo_model(
                        self.model,
                        str(output_path / "best_model.pt"),
                        self.optimizer,
                        epoch,
                        best_loss=self.best_val_loss,
                    )
                else:
                    self.patience_counter += 1

                # Log progress
                self._log_epoch(train_metrics)

                # Early stopping
                if self.patience_counter >= self.config.early_stopping_patience:
                    logger.info(f"[EBMOTrainer] Early stopping at epoch {epoch+1}")
                    break

        except KeyboardInterrupt:
            logger.info("[EBMOTrainer] Training interrupted by user")

        # Save final model
        total_time = max(0.0, time.time() - start_time)
        save_ebmo_model(
            self.model,
            str(output_path / "final_model.pt"),
            self.optimizer,
            self.current_epoch,
            training_time=total_time,
        )

        # Cleanup old checkpoints
        self._cleanup_checkpoints(checkpoint_path)

        return {
            "epochs_completed": epochs_completed,
            "best_val_loss": self.best_val_loss,
            "total_time_seconds": total_time,
            "history": [m.to_dict() for m in self.history],
        }

    def _create_dataloader(
        self,
        data_dir: str | None,
        data_paths: list[str] | None,
        shuffle: bool = True,
    ) -> DataLoader:
        """Create data loader."""
        if data_paths is None and data_dir:
            paths = [f"{glob.escape(str(data_dir))}/*.npz"]
            location_exists = Path(data_dir).exists()
        else:
            paths = data_paths or []
            location_exists = any(Path(p.replace("*", "")).parent.exists() for p in paths)

        # An existing but empty training directory is an error, never a reason to train on
        # synthetic data. Synthetic data is only used when no data location exists at all.
        files = sorted({path for pattern in paths for path in glob.glob(pattern)})
        if not files and location_exists and shuffle:
            raise FileNotFoundError(f"No EBMO training files match {paths}")
        if not files and not location_exists:
            logger.warning("[EBMOTrainer] No data found, using synthetic data")
            samples = generate_synthetic_ebmo_data(
                num_samples=1000,
                board_size=self.model.config.board_size,
                num_negatives=self.config.num_negatives,
            )

            class SyntheticDataset(torch.utils.data.Dataset):
                def __init__(self, samples):
                    self.samples = samples

                def __len__(self):
                    return len(self.samples)

                def __getitem__(self, idx):
                    s = self.samples[idx]
                    return (
                        torch.from_numpy(s.board_features),
                        torch.from_numpy(s.global_features),
                        torch.from_numpy(s.positive_action),
                        torch.from_numpy(s.negative_actions),
                        torch.tensor(s.outcome),
                    )

            return DataLoader(
                SyntheticDataset(samples),
                batch_size=self.config.batch_size,
                shuffle=shuffle,
                num_workers=0,
            )

        # EBMO checkpoints have no input version. Even a single v4 shard
        # would train or score the model against a different opponent.
        for path in files:
            refuse_if_version_gets_lost(path)

        return create_ebmo_dataloader(
            # The loader accepts patterns. Give it just the checked filenames.
            data_paths=[glob.escape(path) for path in files],
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            shuffle=shuffle,
            num_negatives=self.config.num_negatives,
            board_size=self.model.config.board_size,
            preload=self.config.preload_data,
        )

    def _train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
    ) -> TrainingMetrics:
        """Train for one epoch.

        Args:
            train_loader: Training data loader
            epoch: Current epoch number

        Returns:
            Training metrics for this epoch
        """
        self.model.train()

        total_loss = 0.0
        total_contrastive = 0.0
        total_outcome = 0.0
        num_batches = 0
        num_samples = 0

        epoch_start = time.time()

        for batch_idx, batch in enumerate(train_loader):
            # Move to device
            board_feat, global_feat, pos_action, neg_actions, outcomes = (
                x.to(self.device) for x in batch
            )

            batch_size = board_feat.shape[0]
            num_samples += batch_size

            # Forward pass
            self.optimizer.zero_grad()
            autocast_ctx = (
                torch.amp.autocast("cuda")
                if self.scaler is not None
                else contextlib.nullcontext()
            )

            with autocast_ctx:
                # Encode state
                state_embed = self.model.encode_state(board_feat, global_feat)

                # Encode positive action
                pos_embed = self.model.encode_action(pos_action)

                # Encode negative actions (reshape batch)
                num_neg = neg_actions.shape[1]
                neg_flat = neg_actions.view(-1, neg_actions.shape[-1])
                neg_embed = self.model.encode_action(neg_flat)
                neg_embed = neg_embed.view(batch_size, num_neg, -1)

                # Compute energies
                pos_energy = self.model.compute_energy(state_embed, pos_embed)

                # Negative energies (expand state for each negative)
                state_expanded = state_embed.unsqueeze(1).expand(-1, num_neg, -1)
                neg_energies = torch.stack([
                    self.model.compute_energy(state_expanded[:, i], neg_embed[:, i])
                    for i in range(num_neg)
                ], dim=1)

                # Compute loss
                loss, loss_dict = combined_ebmo_loss(
                    pos_energy,
                    neg_energies,
                    outcomes,
                    self.config.contrastive_temperature,
                    self.config.outcome_weight,
                )

            # Skip backward/optimizer step on non-finite loss to prevent NaN weight corruption
            if not torch.isfinite(loss).all():
                logger.warning(
                    f"[EBMOTrainer] Skipping batch {batch_idx} at epoch {epoch + 1}: non-finite loss"
                )
                continue

            # Backward pass
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip,
                )
                self.optimizer.step()

            # Track metrics
            total_val = float(loss_dict["total"])
            contrastive_val = float(loss_dict["contrastive"])
            outcome_val = float(loss_dict["outcome"])
            if math.isfinite(total_val):
                total_loss += total_val
            if math.isfinite(contrastive_val):
                total_contrastive += contrastive_val
            if math.isfinite(outcome_val):
                total_outcome += outcome_val
            num_batches += 1
            self.global_step += 1

            # Logging
            if (batch_idx + 1) % self.config.log_every == 0:
                avg_loss = total_loss / num_batches
                logger.debug(
                    f"[EBMOTrainer] Epoch {epoch+1}, Batch {batch_idx+1}, "
                    f"Loss: {avg_loss:.4f}"
                )

        epoch_time = max(0.0, time.time() - epoch_start)

        return TrainingMetrics(
            epoch=epoch + 1,
            train_loss=total_loss / num_batches if num_batches else float("nan"),
            train_contrastive_loss=total_contrastive / max(num_batches, 1),
            train_outcome_loss=total_outcome / max(num_batches, 1),
            samples_per_second=num_samples / max(epoch_time, 1e-6),
            epoch_time=epoch_time,
        )

    def _validate(self, val_loader: DataLoader) -> dict[str, float]:
        """Run validation.

        Args:
            val_loader: Validation data loader

        Returns:
            Validation metrics dict
        """
        was_training = self.model.training
        self.model.eval()

        total_loss = 0.0
        total_contrastive = 0.0
        num_batches = 0

        try:
            with torch.no_grad():
                for batch in val_loader:
                    board_feat, global_feat, pos_action, neg_actions, outcomes = (
                        x.to(self.device) for x in batch
                    )

                    batch_size = board_feat.shape[0]

                    # Forward pass
                    state_embed = self.model.encode_state(board_feat, global_feat)
                    pos_embed = self.model.encode_action(pos_action)

                    num_neg = neg_actions.shape[1]
                    neg_flat = neg_actions.view(-1, neg_actions.shape[-1])
                    neg_embed = self.model.encode_action(neg_flat)
                    neg_embed = neg_embed.view(batch_size, num_neg, -1)

                    pos_energy = self.model.compute_energy(state_embed, pos_embed)

                    state_expanded = state_embed.unsqueeze(1).expand(-1, num_neg, -1)
                    neg_energies = torch.stack([
                        self.model.compute_energy(state_expanded[:, i], neg_embed[:, i])
                        for i in range(num_neg)
                    ], dim=1)

                    _loss, loss_dict = combined_ebmo_loss(
                        pos_energy,
                        neg_energies,
                        outcomes,
                        self.config.contrastive_temperature,
                        self.config.outcome_weight,
                    )

                    batch_total = float(loss_dict["total"])
                    batch_contrastive = float(loss_dict["contrastive"])
                    if math.isfinite(batch_total):
                        total_loss += batch_total
                        total_contrastive += (
                            batch_contrastive if math.isfinite(batch_contrastive) else 0.0
                        )
                        num_batches += 1
        finally:
            self.model.train(was_training)

        return {
            "loss": total_loss / num_batches if num_batches else float("nan"),
            "contrastive": total_contrastive / max(num_batches, 1),
        }

    def _save_checkpoint(self, path: Path) -> None:
        """Save training checkpoint atomically."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "patience_counter": self.patience_counter,
            "config": self.config,
            "model_config": self.model.config,
        }
        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        logger.info(f"[EBMOTrainer] Saved checkpoint to {path}")

    def _load_checkpoint(self, path: str) -> None:
        """Load training checkpoint."""
        checkpoint = safe_load_checkpoint(path, map_location=self.device, warn_on_unsafe=False)
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Expected dict checkpoint, got {type(checkpoint).__name__}")

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.current_epoch = int(checkpoint["epoch"]) + 1
        self.global_step = int(checkpoint["global_step"])
        loaded_best = float(checkpoint["best_val_loss"])
        if math.isfinite(loaded_best):
            self.best_val_loss = loaded_best
        self.patience_counter = int(checkpoint.get("patience_counter", 0))

        logger.info(f"[EBMOTrainer] Resumed from {path} (epoch {self.current_epoch})")

    def _cleanup_checkpoints(self, checkpoint_dir: Path) -> None:
        """Remove old checkpoints, keeping only recent ones."""
        checkpoints = sorted(
            checkpoint_dir.glob("checkpoint_*.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        for old_ckpt in checkpoints[self.config.keep_last_n_checkpoints:]:
            old_ckpt.unlink(missing_ok=True)
            logger.debug(f"[EBMOTrainer] Removed old checkpoint: {old_ckpt}")

    def _log_epoch(self, metrics: TrainingMetrics) -> None:
        """Log epoch summary."""
        logger.info(
            f"[EBMOTrainer] Epoch {metrics.epoch:3d} | "
            f"Train Loss: {metrics.train_loss:.4f} | "
            f"Val Loss: {metrics.val_loss:.4f} | "
            f"LR: {metrics.learning_rate:.6f} | "
            f"Time: {metrics.epoch_time:.1f}s | "
            f"Throughput: {metrics.samples_per_second:.0f} samples/s"
        )


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """Command-line training entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Train EBMO network")
    parser.add_argument("--train-dir", default="data/train", help="Training data directory")
    parser.add_argument("--val-dir", default=None, help="Validation data directory")
    parser.add_argument("--output-dir", default="models/ebmo", help="Output directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data")

    args = parser.parse_args()

    config = EBMOTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )

    trainer = EBMOTrainer(config)

    if args.synthetic:
        # Use synthetic data for testing
        trainer.train(
            train_data_dir=None,
            output_dir=args.output_dir,
            resume_from=args.resume,
        )
    else:
        trainer.train(
            train_data_dir=args.train_dir,
            val_data_dir=args.val_dir,
            output_dir=args.output_dir,
            resume_from=args.resume,
        )


if __name__ == "__main__":
    main()


__all__ = [
    "EBMOTrainer",
    "EBMOTrainingConfig",
    "TrainingMetrics",
]
