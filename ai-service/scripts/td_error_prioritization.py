#!/usr/bin/env python3
"""TD-Error based prioritized replay for RingRift training.

Implements Prioritized Experience Replay (PER) that weights training samples
by their temporal difference error. Samples with high prediction error are
sampled more frequently, leading to more efficient learning.

Reference: Schaul et al. "Prioritized Experience Replay" (2015)

Use trusted local exports and checkpoints only. Ragged policy columns use pickle.
Write to a new path to preserve earlier datasets.

Usage:
    python scripts/td_error_prioritization.py --data training.npz --output prioritized.npz
    python scripts/td_error_prioritization.py --data training.npz --compute-only --model models/best.pth
"""
from __future__ import annotations


import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]


class PrioritizedReplayBuffer:
    """Prioritized replay buffer using TD-error priorities.

    Uses a sum-tree for efficient O(log n) sampling and updates.
    """

    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,  # Priority exponent (0 = uniform, 1 = full prioritization)
        beta: float = 0.4,   # Importance sampling exponent
        beta_increment: float = 0.001,  # Beta annealing
        epsilon: float = 1e-6,  # Small constant for numerical stability
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon

        # Sum-tree for efficient priority sampling
        self.tree_size = 2 * capacity - 1
        self.tree = np.zeros(self.tree_size, dtype=np.float64)

        # Data storage
        self.data_index = 0
        self.size = 0
        self.max_priority = 1.0

    def _propagate(self, idx: int, change: float) -> None:
        """Propagate priority change up the tree."""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent > 0:
            self._propagate(parent, change)

    def _get_leaf(self, value: float) -> int:
        """Find leaf node for given priority value."""
        idx = 0
        while idx < self.capacity - 1:
            left = 2 * idx + 1
            right = left + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right
        return idx - (self.capacity - 1)

    def add(self, priority: float | None = None) -> int:
        """Add sample with priority, return data index."""
        if priority is None:
            priority = self.max_priority

        priority = (priority + self.epsilon) ** self.alpha

        data_idx = self.data_index
        tree_idx = data_idx + self.capacity - 1

        # Update tree
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        self._propagate(tree_idx, change)

        self.data_index = (self.data_index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

        return data_idx

    def update(self, data_idx: int, priority: float) -> None:
        """Update priority for sample."""
        priority = (priority + self.epsilon) ** self.alpha
        self.max_priority = max(self.max_priority, priority)

        tree_idx = data_idx + self.capacity - 1
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        self._propagate(tree_idx, change)

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample batch with prioritized sampling.

        Returns:
            indices: Data indices
            priorities: Sample priorities
            weights: Importance sampling weights
        """
        indices = np.zeros(batch_size, dtype=np.int64)
        priorities = np.zeros(batch_size, dtype=np.float64)

        # Segment the priority range
        segment = self.tree[0] / batch_size

        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            value = np.random.uniform(low, high)
            data_idx = self._get_leaf(value)
            indices[i] = data_idx
            priorities[i] = self.tree[data_idx + self.capacity - 1]

        # Importance sampling weights
        probs = priorities / self.tree[0]
        np.min(probs)
        weights = (self.size * probs) ** (-self.beta)
        weights /= weights.max()  # Normalize

        # Anneal beta
        self.beta = min(1.0, self.beta + self.beta_increment)

        return indices, priorities, weights

    @property
    def total_priority(self) -> float:
        return self.tree[0]


def _read_export(path: str | Path) -> tuple[dict[str, np.ndarray], bool]:
    """Read a trusted training export once, including its ragged policy arrays."""
    from app.training.data_quality import take_checksums

    with np.load(path, allow_pickle=True) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Repeated training column")
        columns = dict(archive)
    checked = take_checksums(columns, path)
    values = columns["values"]
    if values.ndim not in (1, 2) or not values.size or values.size != len(values):
        raise ValueError("Expected one scalar value per sample")
    for name in ("features", "globals", "values"):
        column = columns[name]
        if column.ndim == 0 or len(column) != len(values) or column.dtype.kind not in "iuf":
            raise ValueError(f"Invalid {name} column")
        if not np.isfinite(column).all():
            raise ValueError(f"Non-finite {name}")
    return columns, checked


def _seat_errors(predicted: np.ndarray, data: dict[str, np.ndarray]) -> np.ndarray:
    """Average each sample's absolute errors over active seats only."""
    targets = data.get("values_mp")
    counts = data.get("num_players")
    n = len(predicted)
    if targets is None or targets.ndim != 2 or len(targets) != n or targets.dtype.kind not in "iuf":
        raise ValueError("A per-seat checkpoint requires values_mp for each sample")
    if counts is None or counts.shape != (n,) or counts.dtype.kind not in "iu":
        raise ValueError("A per-seat checkpoint requires num_players for each sample")
    width = min(predicted.shape[1], targets.shape[1], 4)
    if (counts < 2).any() or (counts > width).any():
        raise ValueError("Missing value predictions or targets for an active seat")
    active = np.arange(width) < counts[:, None]
    differences = np.abs(predicted[:, :width] - targets[:, :width])
    return np.where(active, differences, 0).sum(axis=1) / counts


def _score(model_path: str | Path, data: dict[str, np.ndarray], batch_size: int) -> np.ndarray:
    import torch

    from app.ai.feature_versions import refuse_feature_version_mix, supported_feature_version
    from app.ai.neural_net.constants import get_spatial_size_for_board
    from app.ai.unified_loader import ModelArchitecture, UnifiedModelLoader

    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    loaded = UnifiedModelLoader(device="cpu", cache_enabled=False).load(model_path, strict=True, allow_fresh=False)
    config = loaded.config
    if not loaded.is_multiplayer_value or config.board_type is None:
        raise ValueError("Expected a board network with value and policy outputs")
    if "board_type" in data and data["board_type"].item() != config.board_type.value:
        raise ValueError("Dataset and model board types differ")
    side = get_spatial_size_for_board(config.board_type)
    features = data["features"]
    if features.ndim != 4 or features.shape[-2:] != (side, side):
        raise ValueError("Feature dimensions do not match the checkpoint board")
    if data["globals"].shape != (len(features), config.global_features):
        raise ValueError("Incompatible global features")
    version = data.get("feature_version")
    if version is not None and (version.size != 1 or version.dtype.kind not in "iu"):
        raise ValueError("Invalid input feature version")
    refuse_feature_version_mix(
        supported_feature_version(version.item()) if version is not None else None,
        supported_feature_version(config.feature_version),
        "TD scoring",
    )

    model = loaded.model
    values = data["values"].reshape(-1)
    heuristics = data.get("heuristics")
    heavy = loaded.architecture in (ModelArchitecture.CNN_V5_HEAVY, ModelArchitecture.HEX_V5_HEAVY)
    if heavy and heuristics is not None and (
        heuristics.shape != (len(values), config.num_heuristics)
        or heuristics.dtype.kind not in "iuf"
        or not np.isfinite(heuristics).all()
    ):
        raise ValueError("Incompatible heuristic features")

    predictions = []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            rows = slice(start, start + batch_size)
            board = torch.as_tensor(features[rows], dtype=torch.float32)
            globals_vec = torch.as_tensor(data["globals"][rows], dtype=torch.float32)
            kwargs = {}
            if heavy and heuristics is not None:
                kwargs["heuristics"] = torch.as_tensor(heuristics[rows], dtype=torch.float32)
            # RingRift returns value first, policy second, sometimes also ranks.
            value = model(board, globals_vec, **kwargs)[0]
            if value.ndim != 2 or value.shape[0] != len(board) or value.shape[1] == 0:
                raise ValueError("Expected a row of value predictions per sample")
            predictions.append(value.float().numpy())

    predicted = np.concatenate(predictions)
    if model.per_player_value_heads_trained:
        errors = _seat_errors(predicted, data)
    else:
        # Scalar training uses column zero for the side to move, even on a
        # network with several output columns. Preserve singleton batches.
        errors = np.abs(predicted[:, 0] - values)
    errors = errors.astype(np.float32)
    if not np.isfinite(errors).all():
        raise ValueError("Non-finite TD errors")
    return errors


def compute_td_errors(
    model_path: str | Path,
    data_path: str | Path,
    batch_size: int = 256,
) -> np.ndarray:
    """Return one absolute prediction error per sample from a trusted training export."""
    data, _ = _read_export(data_path)
    return _score(model_path, data, batch_size)


def _write_priorities(
    data: dict[str, np.ndarray], checked: bool, td_errors: np.ndarray, output_path: str | Path, alpha: float
) -> dict:
    from app.training.data_quality import embed_checksums_in_save_kwargs, verify_npz_checksums
    from app.utils.npz_publication import publish_npz

    errors = np.asarray(td_errors)
    if errors.shape != (len(data["values"]),) or errors.dtype.kind not in "iuf":
        raise ValueError("Expected one TD error per sample")
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("TD errors must be finite and nonnegative")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")

    # Scaling first cancels out on normalization and avoids overflow.
    weights = errors.astype(np.float64) + 1e-6
    weights = (weights / weights.max()) ** alpha
    data["td_priorities"] = weights / weights.sum()
    data["td_errors"] = errors
    data.setdefault("policy_indices", np.array([]))
    data.setdefault("policy_values", np.array([]))
    if checked:
        embed_checksums_in_save_kwargs(data)

    def write(staged: Path) -> None:
        with staged.open("wb") as stream:
            np.savez_compressed(stream, **data)

    def validate(staged: Path) -> None:
        with np.load(staged, allow_pickle=False) as saved:
            if set(saved.files) != set(data) or not np.array_equal(saved["td_priorities"], data["td_priorities"]):
                raise ValueError("Incomplete prioritized dataset")
        if checked and not verify_npz_checksums(staged)[0]:
            raise ValueError("Invalid checksums in prioritized dataset")

    target = str(output_path)
    if not target.endswith(".npz"):
        target += ".npz"
    publish_npz(target, write, validate, archive_existing=False, require_absent=True)
    return {
        "n_samples": len(errors),
        "mean_td_error": float(np.mean(errors)),
        "max_td_error": float(np.max(errors)),
        "min_td_error": float(np.min(errors)),
        "std_td_error": float(np.std(errors)),
        "alpha": alpha,
    }


def create_prioritized_dataset(
    data_path: str | Path,
    td_errors: np.ndarray,
    output_path: str | Path,
    alpha: float = 0.6,
) -> dict:
    """Add normalized priorities to a new file without changing the trusted source."""
    from app.ai.feature_versions import refuse_if_version_gets_lost

    refuse_if_version_gets_lost(data_path)
    data, checked = _read_export(data_path)
    return _write_priorities(data, checked, td_errors, output_path, alpha)


def main():
    parser = argparse.ArgumentParser(description="TD-Error prioritized replay")
    parser.add_argument("--data", required=True, help="Trusted local training export (.npz)")
    parser.add_argument("--model", help="Trusted model checkpoint for computing TD-errors")
    parser.add_argument("--output", help="New path for the prioritized export")
    parser.add_argument("--alpha", type=float, default=0.6, help="Priority exponent")
    parser.add_argument("--compute-only", action="store_true",
                        help="Only compute and print TD-error stats")

    args = parser.parse_args()

    if not Path(args.data).exists():
        print(f"Data file not found: {args.data}")
        return 1

    # Find model if not specified
    if not args.model:
        # Look for best model
        best_models = list((AI_SERVICE_ROOT / "models").glob("ringrift_best_*.pth"))
        if best_models:
            args.model = str(max(best_models, key=lambda p: p.stat().st_mtime))
            print(f"Using model: {args.model}")
        else:
            print("No model found. Specify --model path.")
            return 1

    from app.ai.feature_versions import refuse_if_version_gets_lost

    if not args.compute_only:
        refuse_if_version_gets_lost(args.data)
    print("Computing TD-errors...")
    data, checked = _read_export(args.data)
    td_errors = _score(args.model, data, 256)

    print("\nTD-Error Statistics:")
    print(f"  Mean: {np.mean(td_errors):.4f}")
    print(f"  Std:  {np.std(td_errors):.4f}")
    print(f"  Min:  {np.min(td_errors):.4f}")
    print(f"  Max:  {np.max(td_errors):.4f}")

    # Distribution
    percentiles = [25, 50, 75, 90, 95, 99]
    print("\n  Percentiles:")
    for p in percentiles:
        val = np.percentile(td_errors, p)
        print(f"    P{p}: {val:.4f}")

    if args.compute_only:
        return 0

    # Create prioritized dataset
    source = Path(args.data)
    output_path = args.output or str(source.with_name(source.stem + "_prioritized.npz"))
    if not output_path.endswith(".npz"):
        output_path += ".npz"
    print(f"\nCreating prioritized dataset: {output_path}")

    stats = _write_priorities(data, checked, td_errors, output_path, args.alpha)

    print(f"Saved {stats['n_samples']} samples with TD priorities")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        sys.exit(f"Cannot score this export: {error}")
