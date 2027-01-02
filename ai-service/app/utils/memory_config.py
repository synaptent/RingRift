"""Memory configuration for training and inference limits."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass

import psutil

logger = logging.getLogger(__name__)

__all__ = [
    "MemoryConfig",
]

_DEFAULT_MAX_MEMORY_GB = 16.0


def _is_valid_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass
class MemoryConfig:
    """Configuration for memory limits during training and inference."""

    max_memory_gb: float = _DEFAULT_MAX_MEMORY_GB
    training_allocation: float = 0.60  # 60% for training buffers
    inference_allocation: float = 0.30  # 30% for inference (search)
    system_reserve: float = 0.10  # 10% reserved for system

    def __post_init__(self) -> None:
        if not _is_valid_number(self.max_memory_gb) or self.max_memory_gb <= 0:
            raise ValueError(
                f"max_memory_gb must be a positive finite number, got {self.max_memory_gb!r}"
            )
        for field_name in ("training_allocation", "inference_allocation", "system_reserve"):
            fraction = getattr(self, field_name)
            if not _is_valid_number(fraction) or not 0.0 <= fraction <= 1.0:
                raise ValueError(
                    f"{field_name} must be a finite number in [0.0, 1.0], got {fraction!r}"
                )

    def get_training_limit_bytes(self) -> int:
        """Get the maximum bytes available for training buffers."""
        return int(self.max_memory_gb * self.training_allocation * 1024**3)

    def get_inference_limit_bytes(self) -> int:
        """Get the maximum bytes available for inference (search)."""
        return int(self.max_memory_gb * self.inference_allocation * 1024**3)

    def get_transposition_table_limit_bytes(self) -> int:
        """Get the maximum bytes for transposition tables.

        Half of inference allocation for transposition tables.
        """
        return self.get_inference_limit_bytes() // 2

    @classmethod
    def from_env(cls) -> MemoryConfig:
        """Create config from environment variables."""
        raw = os.environ.get("RINGRIFT_MAX_MEMORY_GB")
        if raw is None or not raw.strip():
            return cls(max_memory_gb=_DEFAULT_MAX_MEMORY_GB)
        try:
            max_gb = float(raw.strip())
        except ValueError:
            logger.warning(
                "Ignoring invalid RINGRIFT_MAX_MEMORY_GB=%r; using default %.1f GB",
                raw,
                _DEFAULT_MAX_MEMORY_GB,
            )
            return cls(max_memory_gb=_DEFAULT_MAX_MEMORY_GB)
        if not math.isfinite(max_gb) or max_gb <= 0:
            logger.warning(
                "Ignoring non-positive/non-finite RINGRIFT_MAX_MEMORY_GB=%r; using default %.1f GB",
                raw,
                _DEFAULT_MAX_MEMORY_GB,
            )
            return cls(max_memory_gb=_DEFAULT_MAX_MEMORY_GB)
        return cls(max_memory_gb=max_gb)

    def check_available_memory(self) -> tuple[bool, float]:
        """Check if enough memory is available.

        Returns:
            tuple[bool, float]: (ok, available_gb) where ok is True if
                enough memory is available for the system reserve.
        """
        available = psutil.virtual_memory().available / (1024**3)
        min_required = self.max_memory_gb * self.system_reserve
        return (available >= min_required, available)
