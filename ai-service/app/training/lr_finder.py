"""Learning Rate Finder for RingRift AI.

Extracted from advanced_training.py (December 2025).

Implements the technique from "Cyclical Learning Rates for Training
Neural Networks" (Smith, 2017). Gradually increases LR from min to max
and records the loss at each step.

Usage:
    from app.training.lr_finder import LRFinder, LRFinderResult

    finder = LRFinder(model, optimizer, criterion)
    result = finder.range_test(train_loader, min_lr=1e-7, max_lr=10)

    # Use suggested LR
    suggested_lr = result.suggested_lr
    for param_group in optimizer.param_groups:
        param_group['lr'] = suggested_lr
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class LRFinderResult:
    """Results from learning rate finder."""
    lrs: list[float]
    losses: list[float]
    suggested_lr: float
    min_lr: float
    max_lr: float
    best_lr: float  # LR at minimum loss
    steepest_lr: float  # LR at steepest gradient


class LRFinder:
    """
    Learning Rate Finder for optimal LR range detection.

    Implements the technique from "Cyclical Learning Rates for Training
    Neural Networks" (Smith, 2017). Gradually increases LR from min to max
    and records the loss at each step.

    Usage:
        finder = LRFinder(model, optimizer, criterion)
        result = finder.range_test(train_loader, min_lr=1e-7, max_lr=10)

        # Use suggested LR
        suggested_lr = result.suggested_lr
        for param_group in optimizer.param_groups:
            param_group['lr'] = suggested_lr
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        device: torch.device | None = None,
    ):
        """
        Args:
            model: Model to find LR for
            optimizer: Optimizer to use
            criterion: Loss function
            device: Device for training
        """
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        if device is not None:
            self.device = device
        else:
            first_param = next(model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")

        # Save initial state for restoration
        self._initial_model_state = copy.deepcopy(model.state_dict())
        self._initial_optimizer_state = copy.deepcopy(optimizer.state_dict())

    def range_test(
        self,
        train_loader: DataLoader,
        min_lr: float = 1e-7,
        max_lr: float = 10.0,
        num_iter: int | None = None,
        step_mode: str = "exp",
        smooth_factor: float = 0.05,
        diverge_threshold: float = 5.0,
    ) -> LRFinderResult:
        """
        Run LR range test.

        Args:
            train_loader: Training data loader
            min_lr: Minimum learning rate to test
            max_lr: Maximum learning rate to test
            num_iter: Number of iterations (default: len(train_loader))
            step_mode: "exp" for exponential, "linear" for linear increase
            smooth_factor: Smoothing factor for loss (0-1)
            diverge_threshold: Stop if loss exceeds this multiple of min loss

        Returns:
            LRFinderResult with LRs, losses, and suggestions
        """
        # Validate inputs before mutating model/optimizer state
        if not math.isfinite(min_lr) or min_lr <= 0:
            raise ValueError(f"min_lr must be finite and > 0, got {min_lr}")
        if not math.isfinite(max_lr) or max_lr <= min_lr:
            raise ValueError(f"max_lr must be finite and > min_lr ({min_lr}), got {max_lr}")
        if step_mode not in ("exp", "linear"):
            raise ValueError(f"step_mode must be 'exp' or 'linear', got {step_mode!r}")
        if not math.isfinite(smooth_factor) or not (0.0 < smooth_factor <= 1.0):
            raise ValueError(f"smooth_factor must be in (0, 1], got {smooth_factor}")
        if not math.isfinite(diverge_threshold) or diverge_threshold <= 1.0:
            raise ValueError(f"diverge_threshold must be > 1.0, got {diverge_threshold}")

        if num_iter is None:
            try:
                num_iter = len(train_loader)
            except TypeError as exc:
                raise ValueError("num_iter must be specified when train_loader has no __len__") from exc
        if num_iter <= 0:
            raise ValueError(f"num_iter must be > 0 (and train_loader non-empty), got {num_iter}")

        was_training = self.model.training
        self.model.train()

        # Initialize tracking
        lrs: list[float] = []
        losses: list[float] = []
        best_loss = float('inf')
        smoothed_loss = 0.0

        # Calculate LR multiplier
        if step_mode == "exp":
            lr_mult = (max_lr / min_lr) ** (1.0 / num_iter)
        else:
            lr_step = (max_lr - min_lr) / num_iter

        try:
            # Set initial LR
            current_lr = float(min_lr)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = current_lr

            # Iterate through data
            data_iter = iter(train_loader)
            for i in range(num_iter):
                # Get batch
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    try:
                        batch = next(data_iter)
                    except StopIteration as exc:
                        raise ValueError("train_loader is empty") from exc

                # Forward pass
                loss = float(self._train_step(batch))
                if not math.isfinite(loss):
                    logger.info(f"LR finder stopped early at iter {i} (non-finite loss: {loss})")
                    break

                # Smooth loss
                if i == 0:
                    smoothed_loss = loss
                else:
                    smoothed_loss = smooth_factor * loss + (1.0 - smooth_factor) * smoothed_loss

                if not math.isfinite(smoothed_loss):
                    logger.info(f"LR finder stopped early at iter {i} (non-finite smoothed loss)")
                    break

                # Record
                lrs.append(current_lr)
                losses.append(smoothed_loss)

                # Track best
                if smoothed_loss < best_loss:
                    best_loss = smoothed_loss

                # Check for divergence (handles both positive and negative losses)
                if best_loss > 0:
                    diverge_limit = diverge_threshold * best_loss
                else:
                    diverge_limit = best_loss + (diverge_threshold - 1.0) * max(abs(best_loss), 1.0)
                if smoothed_loss > diverge_limit:
                    logger.info(f"LR finder stopped early at iter {i} (loss diverged)")
                    break

                # Update LR
                if step_mode == "exp":
                    current_lr *= lr_mult
                else:
                    current_lr += lr_step

                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = current_lr
        finally:
            # Always restore initial model, optimizer, and training mode
            self.model.load_state_dict(self._initial_model_state)
            self.optimizer.load_state_dict(self._initial_optimizer_state)
            self.model.train(was_training)

        # Analyze results
        result = self._analyze_results(lrs, losses, min_lr, max_lr)
        return result

    def _train_step(self, batch: Any) -> float:
        """Execute a single training step."""
        # Handle different batch formats
        if isinstance(batch, (list, tuple)):
            if len(batch) == 2:
                inputs, targets = batch
            else:
                inputs = batch[0]
                targets = batch[1] if len(batch) > 1 else None
        elif isinstance(batch, dict):
            inputs = batch.get('features', batch.get('input'))
            targets = batch.get('targets', batch.get('labels'))
        else:
            inputs = batch
            targets = None

        # Move to device
        if isinstance(inputs, torch.Tensor):
            inputs = inputs.to(self.device)
        if targets is not None and isinstance(targets, torch.Tensor):
            targets = targets.to(self.device)

        # Forward
        self.optimizer.zero_grad()
        outputs = self.model(inputs)

        # Handle tuple outputs (policy, value)
        if isinstance(outputs, tuple):
            outputs = outputs[0]  # Use policy for LR finding

        # Compute loss
        if targets is not None:
            loss = self.criterion(outputs, targets)
        else:
            # Self-supervised or unsupervised loss
            loss = outputs.mean() if hasattr(outputs, 'mean') else outputs

        # Backward
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def _analyze_results(
        self,
        lrs: list[float],
        losses: list[float],
        min_lr: float,
        max_lr: float,
    ) -> LRFinderResult:
        """Analyze LR finder results to suggest optimal LR."""
        valid_pairs = [
            (float(lr), float(loss))
            for lr, loss in zip(lrs, losses, strict=False)
            if math.isfinite(lr) and lr > 0 and math.isfinite(loss)
        ]
        if not valid_pairs:
            fallback_lr = max(float(min_lr), min(1e-3, float(max_lr)))
            return LRFinderResult(
                lrs=[], losses=[], suggested_lr=fallback_lr,
                min_lr=min_lr, max_lr=max_lr,
                best_lr=fallback_lr, steepest_lr=fallback_lr,
            )

        valid_lrs = [p[0] for p in valid_pairs]
        valid_losses = [p[1] for p in valid_pairs]

        # Find LR at minimum finite loss
        min_loss_idx = int(np.argmin(valid_losses))
        best_lr = float(valid_lrs[min_loss_idx])

        # Find steepest gradient (maximum loss decrease rate) over unique strictly-increasing LRs
        unique_lr_losses: dict[float, list[float]] = {}
        for lr, loss in valid_pairs:
            unique_lr_losses.setdefault(lr, []).append(loss)
        sorted_unique_lrs = sorted(unique_lr_losses.keys())
        sorted_unique_losses = [
            float(np.mean(unique_lr_losses[lr])) for lr in sorted_unique_lrs
        ]

        if len(sorted_unique_losses) > 5:
            log_lrs = np.log10(sorted_unique_lrs)
            gradients = np.gradient(sorted_unique_losses, log_lrs)

            # Find minimum finite gradient (steepest descent)
            # Only consider first 80% to avoid divergence region
            cutoff = max(1, int(len(gradients) * 0.8))
            candidate_grads = gradients[:cutoff]
            finite_mask = np.isfinite(candidate_grads)
            if np.any(finite_mask):
                masked_grads = np.where(finite_mask, candidate_grads, np.inf)
                steepest_idx = int(np.argmin(masked_grads))
                steepest_lr = float(sorted_unique_lrs[steepest_idx])
            else:
                steepest_lr = best_lr
        else:
            steepest_lr = best_lr

        # Suggested LR: one order of magnitude below steepest point
        # This is a safe default that usually works well
        suggested_lr = steepest_lr / 10.0

        # Clamp to valid range
        suggested_lr = float(max(min_lr, min(suggested_lr, best_lr)))

        logger.info(
            f"LR Finder: best_lr={best_lr:.2e}, steepest_lr={steepest_lr:.2e}, "
            f"suggested_lr={suggested_lr:.2e}"
        )

        return LRFinderResult(
            lrs=valid_lrs,
            losses=valid_losses,
            suggested_lr=suggested_lr,
            min_lr=min_lr,
            max_lr=max_lr,
            best_lr=best_lr,
            steepest_lr=steepest_lr,
        )

    def plot(self, result: LRFinderResult, save_path: str | None = None):
        """Plot LR finder results."""
        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(10, 6))
            try:
                ax.plot(result.lrs, result.losses, 'b-', linewidth=2)
                ax.set_xscale('log')
                ax.set_xlabel('Learning Rate')
                ax.set_ylabel('Loss')
                ax.set_title('Learning Rate Finder')

                # Mark suggested LR
                ax.axvline(x=result.suggested_lr, color='r', linestyle='--',
                          label=f'Suggested LR: {result.suggested_lr:.2e}')
                ax.axvline(x=result.best_lr, color='g', linestyle=':',
                          label=f'Best LR: {result.best_lr:.2e}')

                ax.legend()
                ax.grid(True, alpha=0.3)

                if save_path:
                    fig.savefig(save_path, dpi=150, bbox_inches='tight')
                    logger.info(f"Saved LR finder plot to {save_path}")
            finally:
                plt.close(fig)

        except ImportError:
            logger.warning("matplotlib not available for plotting")


__all__ = [
    "LRFinder",
    "LRFinderResult",
]
