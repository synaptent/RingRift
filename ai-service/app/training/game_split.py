"""Game-level train/validation split and per-game value-loss weighting.

Dec 2026 (value-head survey F): every position of a game carries the same
outcome label, so a per-position random split puts positions of the same game
in both train and validation. A network that memorises game -> result then
scores well on "validation", and early stopping / best-checkpoint selection
cannot see value overfitting. The production 2-player value heads ended up
predicting nothing on unseen games (held-out value AUC ~0.5).

This module provides:

- ``holdout_mask_by_game`` / ``split_indices_by_game``: deterministic split that
  keeps every position of a game on the same side (hash of game id + seed, so
  the same game lands on the same side in every file and every run).
- ``per_game_value_weights``: per-sample weights ``(N / G) / n_g`` so that each
  game contributes the same total weight to the value loss, whatever its length
  (mean weight over the samples is 1).
- ``weighted_value_loss``: the train.py value loss (MSE on column 0 for scalar
  training, masked MSE over active players for multi-player training) with
  per-sample weights.
- ``load_game_ids``: reads the ``game_ids`` array of an npz training file.
"""

from __future__ import annotations

import logging
import zlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

logger = logging.getLogger(__name__)

DEFAULT_VAL_FRACTION = 0.2


def _game_keys(game_ids: Sequence[Any] | np.ndarray) -> np.ndarray:
    return np.asarray([str(g) for g in np.asarray(game_ids).reshape(-1)], dtype=object)


def game_buckets(game_ids: Sequence[Any] | np.ndarray, seed: int = 0) -> np.ndarray:
    """Deterministic value in [0, 1) per sample, identical for all samples of a game."""
    keys = _game_keys(game_ids)
    cache: dict[str, float] = {}
    out = np.empty(len(keys), dtype=np.float64)
    for i, k in enumerate(keys):
        b = cache.get(k)
        if b is None:
            b = zlib.crc32(f"{seed}:{k}".encode()) / 4294967296.0
            cache[k] = b
        out[i] = b
    return out


def holdout_mask_by_game(
    game_ids: Sequence[Any] | np.ndarray,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = 0,
) -> np.ndarray:
    """Boolean mask, True for samples whose game is held out for validation."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    return game_buckets(game_ids, seed) < val_fraction


def split_indices_by_game(
    game_ids: Sequence[Any] | np.ndarray,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_indices, val_indices) with no game on both sides.

    If the hash split leaves one side empty (tiny datasets), the game with the
    smallest bucket is moved to validation / the largest to train so that both
    sides are non-empty whenever there are at least two games.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    keys = _game_keys(game_ids)
    buckets = game_buckets(keys, seed)
    val = buckets < val_fraction
    uniq = np.unique(keys)
    if len(uniq) >= 2:
        if not val.any():
            val = keys == keys[int(np.argmin(buckets))]
        elif val.all():
            val = keys != keys[int(np.argmax(buckets))]
    idx = np.arange(len(keys))
    return idx[~val], idx[val]


def per_game_value_weights(game_ids: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Weight ``(N / G) / n_g`` per sample: equal total weight per game, mean 1."""
    keys = _game_keys(game_ids)
    if len(keys) == 0:
        return np.zeros(0, dtype=np.float32)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_samples, n_games = len(keys), len(counts)
    return ((n_samples / n_games) / counts[inverse]).astype(np.float32)


def load_game_ids(path: str) -> np.ndarray | None:
    """Load the ``game_ids`` array of an npz file, or None if absent/unreadable."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if "game_ids" not in data.files:
                return None
            try:
                return np.asarray(data["game_ids"])
            except ValueError:
                pass  # object array: needs pickle
        # Same trust level as the dataset loaders, which already reload these
        # training files with allow_pickle=True for object policy arrays.
        with np.load(path, allow_pickle=True) as data:
            return np.asarray(data["game_ids"])
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("Could not read game_ids from %s: %s", path, exc)
        return None


class ValueWeightedSubset(Subset):
    """Subset whose items carry a trailing per-sample value-loss weight.

    Stays a ``torch.utils.data.Subset`` (``.dataset`` / ``.indices`` unchanged)
    so sampler-weighting code that inspects subsets keeps working.
    """

    def __init__(self, dataset: Dataset, indices: Sequence[int], value_weights: np.ndarray):
        super().__init__(dataset, list(indices))
        if len(value_weights) != len(self.indices):
            raise ValueError("value_weights must align with subset indices")
        self.value_weights = np.asarray(value_weights, dtype=np.float32)

    def __getitem__(self, idx):  # type: ignore[override]
        item = super().__getitem__(idx)
        w = torch.tensor(float(self.value_weights[idx]), dtype=torch.float32)
        return (*item, w)

    def __getitems__(self, indices):  # type: ignore[override]
        # DataLoader prefers Subset.__getitems__ (batched fetch), which would
        # bypass __getitem__ and drop the weights.
        return [self[i] for i in indices]


def weighted_value_loss(
    value_pred: torch.Tensor,
    value_targets: torch.Tensor,
    weights: torch.Tensor,
    *,
    multi_player: bool = False,
    num_players: int | torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample weighted version of train.py's value loss.

    Scalar mode: weighted MSE of ``value_pred[:, 0]`` against the scalar target
    (same column/target convention as the unweighted loss).
    Multi-player mode: weighted MSE over the active player slots.
    Normalised by the weight sum, so uniform weights give the unweighted loss.
    """
    w = weights.reshape(-1).to(device=value_pred.device, dtype=value_pred.dtype)
    if not multi_player:
        pred = value_pred[:, 0] if value_pred.ndim == 2 else value_pred.reshape(-1)
        target = value_targets.reshape(-1).to(pred.dtype)
        if target.shape[0] != pred.shape[0]:
            raise ValueError(
                f"scalar value loss expects one target per sample; got pred {tuple(pred.shape)} "
                f"targets {tuple(value_targets.shape)}"
            )
        if w.shape[0] != pred.shape[0]:
            raise ValueError(
                f"weights length ({w.shape[0]}) must match batch size ({pred.shape[0]})"
            )
        se = (pred.reshape(-1) - target) ** 2
        return (se * w).sum() / w.sum().clamp_min(1e-12)

    width = min(int(value_pred.shape[1]), int(value_targets.shape[1]))
    pred = value_pred[:, :width]
    target = value_targets[:, :width].to(pred.dtype)
    if w.shape[0] != pred.shape[0]:
        raise ValueError(
            f"weights length ({w.shape[0]}) must match batch size ({pred.shape[0]})"
        )
    if num_players is None:
        num_players = 2
    if isinstance(num_players, int):
        n = torch.full((pred.shape[0],), int(num_players), device=pred.device)
    else:
        n = num_players.to(device=pred.device).reshape(-1)
        if n.numel() == 1:
            n = n.expand(pred.shape[0])
    mask = (torch.arange(width, device=pred.device).unsqueeze(0) < n.unsqueeze(1)).to(pred.dtype)
    mw = mask * w.unsqueeze(1)
    return (((pred - target) ** 2) * mw).sum() / mw.sum().clamp_min(1e-12)


def dataset_row_game_ids(dataset: Any, data_path: str | None) -> np.ndarray | None:
    """Game id of every item of an in-memory training dataset (None if unknown).

    RingRiftDataset does not keep ``game_ids`` in memory, so they are re-read
    from the npz and mapped through the dataset's ``valid_indices``.
    """
    if not data_path:
        return None
    gids = load_game_ids(data_path)
    if gids is None:
        return None
    valid = getattr(dataset, "valid_indices", None)
    rows = np.arange(len(gids)) if valid is None else np.asarray(valid, dtype=np.int64)
    if len(rows) != len(dataset) or (
        len(rows) and (rows.min() < 0 or rows.max() >= len(gids))
    ):
        logger.warning(
            "game_ids of %s do not line up with the dataset (%d ids, %d items); ignoring them",
            data_path, len(gids), len(dataset),
        )
        return None
    return gids[rows]


def build_train_val_subsets(
    dataset: Dataset,
    data_path: str | None,
    *,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = 0,
    split_by_game: bool = True,
    per_game_value_weighting: bool = True,
) -> tuple[Subset, Subset, bool]:
    """Train/validation subsets for an in-memory dataset.

    Returns ``(train_subset, val_subset, value_weights_in_batch)``. With
    ``split_by_game`` no game has positions on both sides (falls back to a
    contiguous tail split when the file has no game ids). With
    ``per_game_value_weighting`` both subsets yield a trailing per-sample
    value-loss weight and ``value_weights_in_batch`` is True.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    n = len(dataset)
    gids = dataset_row_game_ids(dataset, data_path) if (split_by_game or per_game_value_weighting) else None
    if split_by_game:
        if gids is not None:
            train_idx, val_idx = split_indices_by_game(gids, val_fraction, seed)
        else:
            logger.warning(
                "No usable game_ids for %s; holding out the last %.0f%% of rows as validation "
                "(games are stored contiguously)", data_path, val_fraction * 100,
            )
            cut = round(n * (1.0 - val_fraction))
            train_idx, val_idx = np.arange(cut), np.arange(cut, n)
    else:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).numpy()
        cut = int((1.0 - val_fraction) * n)
        train_idx, val_idx = np.sort(perm[:cut]), np.sort(perm[cut:])

    if per_game_value_weighting and gids is not None:
        train = ValueWeightedSubset(dataset, train_idx.tolist(), per_game_value_weights(gids[train_idx]))
        val = ValueWeightedSubset(dataset, val_idx.tolist(), per_game_value_weights(gids[val_idx]))
        return train, val, True
    return Subset(dataset, train_idx.tolist()), Subset(dataset, val_idx.tolist()), False
