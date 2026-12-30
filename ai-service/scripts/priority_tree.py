"""Array operations shared by the two offline prioritized replay buffers.

Leaves start at capacity - 1. The record buffer exposes tree indices and the
TD-error buffer exposes zero-based slots. Keep that conversion at their edges.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def positive_size(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def priority_for_error(error: float, alpha: float, epsilon: float) -> float:
    if isinstance(error, (bool, np.bool_)):
        raise ValueError(f"Boolean TD error is not allowed: {error!r}")
    magnitude = abs(float(error))
    if not math.isfinite(magnitude):
        raise ValueError(f"Non-finite TD error cannot update SumTree: {error!r}")
    return (magnitude + epsilon) ** alpha


def set_priorities(tree: np.ndarray, size: int, updates: Iterable[tuple[int, float]]) -> None:
    """Stage the affected paths so a bad update cannot leave half a batch applied."""
    first = len(tree) // 2
    changed: dict[int, float] = {}
    for index, priority in updates:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not first <= index < first + size:
            raise ValueError(f"Invalid SumTree leaf index: {index!r}")
        value = float(priority)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid SumTree priority: {value!r}")
        index = int(index)
        changed[index] = value
        # Recompute from children: subtracting a large old weight from a
        # rounded total can erase its smaller sibling. A lone leaf is the root.
        while index:
            sibling = index + 1 if index % 2 else index - 1
            value += changed.get(sibling, float(tree[sibling]))
            if not math.isfinite(value):
                raise ValueError("SumTree total priority overflow")
            index = (index - 1) // 2
            changed[index] = value

    for index, value in changed.items():
        tree[index] = value


def priority_leaf(tree: np.ndarray, value: float) -> int:
    """Use half-open intervals, skipping empty branches even at rounded endpoints."""
    index = 0
    while index < len(tree) // 2:
        left = 2 * index + 1
        if value < tree[left] or tree[left + 1] == 0:
            index = left
        else:
            value -= tree[left]
            index = left + 1
    return index


def sample_leaves(tree: np.ndarray, size: int, batch_size: int) -> list[int]:
    batch_size = positive_size(batch_size, "batch_size")
    if size == 0:
        raise ValueError("Cannot sample from an empty replay buffer")
    total = float(tree[0])
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"Invalid SumTree total priority: {total!r}")

    segment = total / batch_size
    indices = []
    for i in range(batch_size):
        value = np.random.uniform(segment * i, segment * (i + 1))
        index = priority_leaf(tree, value)
        # Older buffers used incremental sums. Their root can round just
        # below the only populated leaf, even when the leaf is valid.
        if index >= len(tree) // 2 + size or not math.isfinite(tree[index]) or tree[index] <= 0:
            raise ValueError("Invalid replay buffer leaf")
        indices.append(index)
    return indices
