"""Agree on training batch decisions before any worker enters DDP backward."""

from __future__ import annotations

import math
from enum import IntEnum
from typing import TYPE_CHECKING

import torch

from app.training.distributed import is_distributed, reduce_tensor

if TYPE_CHECKING:
    from app.training.anomaly_detection import TrainingAnomalyDetector


class _Vote(IntEnum):
    # MAX gives an error precedence over a skip, and a skip over normal work.
    OK = 0
    SPIKE = 1
    INF = 2
    NAN = 3
    HALT = 4


class LossGuard:
    """Keep local loss histories but count consecutive *shared* skips for LR changes."""

    def __init__(
        self, detector: TrainingAnomalyDetector | None, *, multi_rank: bool, device: torch.device
    ) -> None:
        self.detector = detector
        self.multi_rank = multi_rank
        self.device = device
        self.consecutive = 0
        self.total = 0

    def _maximum(self, vote: int) -> int:
        if not self.multi_rank:
            return vote
        if not is_distributed():
            raise RuntimeError("Loss guard requires an initialized process group")
        flag = torch.tensor(vote, dtype=torch.int32, device=self.device)
        return int(reduce_tensor(flag, op="max").item())

    def any_rank(self, condition: bool) -> bool:
        """Synchronize an early exit that would bypass the loss check."""
        return bool(self._maximum(int(condition)))

    def policy_mask(self, targets: torch.Tensor, step: int) -> torch.Tensor:
        """Reject broken targets together before DDP forward. All-zero rows are value-only."""
        sums = targets.sum(dim=1)
        valid = sums > 0
        severe = valid & ((sums < 0.5) | (sums > 1.5))
        # A NaN row would otherwise look like a missing policy. Also reject negative
        # entries, including those that cancel to a plausible row sum.
        invalid = bool((~torch.isfinite(sums) | severe).any() | (targets < 0).any())
        if self.any_rank(invalid):
            if not invalid:
                raise ValueError(f"Peer received invalid policy targets at batch {step}")
            raise ValueError(
                f"Policy targets severely denormalized, negative or non-finite at batch {step}. "
                "Check data export pipeline."
            )
        return valid

    def check(self, loss: torch.Tensor, step: int) -> str | None:
        """Return the shared anomaly kind or raise on every worker if a detector halts."""
        local = _Vote.OK
        error = None
        try:
            value = loss.detach().item()
            flagged = self.detector is not None and self.detector.check_loss(value, step)
            if flagged or (self.multi_rank and not math.isfinite(value)):
                if math.isnan(value):
                    local = _Vote.NAN
                elif math.isinf(value):
                    local = _Vote.INF
                else:
                    local = _Vote.SPIKE
                # Alternating bad ranks can keep each local detector below its limit.
                if self.multi_rank and self.detector is not None and (
                    self.consecutive + 1 >= self.detector.max_consecutive_anomalies
                ):
                    local = _Vote.HALT
        except Exception as exc:
            # A detector can halt on just one rank. Its peers must still reach the vote.
            if not self.multi_rank:
                raise
            error = exc
            local = _Vote.HALT

        result = _Vote(self._maximum(local))
        if result == _Vote.HALT:
            raise RuntimeError(f"Loss check halted on a distributed worker at step {step}") from error
        if result == _Vote.OK:
            self.consecutive = 0
            return None

        self.consecutive += 1
        self.total += 1
        return result.name.lower()
