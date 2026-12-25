"""Validation must hold out whole games; value loss weighted per game.

Dec 2026 (value-head survey F): the training pipeline split train/validation
per position (in-memory) or not at all (streaming: the validation loader read
the training files). Since every position of a game has the same value label,
value memorisation looked like validation progress. These tests pin the fix:

- in-memory and streaming pipelines never put one game on both sides;
- batches carry per-sample value-loss weights that give every game the same
  total weight (``per_game_value_weighting``, default on);
- the flags default on and can be switched off.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.models import BoardType
from app.training.data_pipeline import prepare_training_data_pipeline
from app.training.replay_filter import REPLAY_FILTER_VERSION

GAME_SLOT = 19  # globals column used to tag each row with its game number


def _write_npz(path, n_games: int = 40, seed: int = 0) -> np.ndarray:
    """Square8 2p dataset, games stored contiguously, unequal game lengths."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(3, 25, size=n_games)
    game_no = np.repeat(np.arange(n_games), lengths)
    n = len(game_no)
    globals_ = rng.normal(size=(n, 20)).astype(np.float32)
    globals_[:, GAME_SLOT] = game_no
    winner_side = rng.choice([-1.0, 1.0], size=n_games)
    values = (winner_side[game_no] * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)).astype(np.float32)
    pol_idx = np.empty(n, dtype=object)
    pol_val = np.empty(n, dtype=object)
    for i in range(n):
        pol_idx[i] = np.array([i % 50, 50 + i % 7], dtype=np.int32)
        pol_val[i] = np.array([0.75, 0.25], dtype=np.float32)
    np.savez(
        path,
        features=rng.normal(size=(n, 56, 8, 8)).astype(np.float32),
        globals=globals_,
        values=values,
        policy_indices=pol_idx,
        policy_values=pol_val,
        game_ids=np.array([f"game-{g:04d}" for g in game_no]),
        move_numbers=np.concatenate([np.arange(k) for k in lengths]).astype(np.int32),
        feature_version=np.array(2),
        history_length=np.array(3),
        replay_filter_version=np.array(REPLAY_FILTER_VERSION),
    )
    return lengths


def _config(**overrides):
    cfg = SimpleNamespace(
        board_type=BoardType.SQUARE8,
        num_players=2,
        batch_size=16,
        seed=7,
        history_length=3,
        policy_weight=1.0,
        allow_empty_policies=False,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _pipeline(path, *, use_streaming: bool, config, data_dir=None, is_main=True, **options):
    return prepare_training_data_pipeline(
        config=config,
        data_path=str(path),
        data_path_str=str(path),
        data_dir=data_dir,
        augment_hex_symmetry=False,
        use_streaming=use_streaming,
        sampling_weights="uniform",
        multi_player=False,
        enable_elo_weighting=False,
        min_quality_score=0.0,
        discover_synced_data=False,
        distributed=False,
        is_main=is_main,
        policy_size=100,
        use_hex_model=False,
        use_hex_v3=False,
        model_version="v2",
        config_feature_version=2,
        auto_streaming_threshold_bytes=1 << 40,
        has_data_catalog=False,
        get_data_catalog=None,
        **options,
    )


def _globals_of(batch):
    """Globals tensor of a batch in either the streaming or the in-memory layout."""
    first = batch[0]
    if isinstance(first, (tuple, list)):  # streaming: ((features, globals), (values, policy), ...)
        return first[1]
    return batch[1]  # in-memory: (features, globals, value, policy, ...)


def _games_and_weights(loader, expect_weights: bool):
    games, weights = [], []
    for batch in loader:
        games.append(_globals_of(batch)[:, GAME_SLOT].numpy().round().astype(int))
        if expect_weights:
            weights.append(batch[-1].numpy().reshape(-1))
    g = np.concatenate(games) if games else np.zeros(0, int)
    w = np.concatenate(weights) if weights else None
    return g, w


@pytest.mark.parametrize("use_streaming", [False, True])
def test_validation_holds_out_whole_games(tmp_path, use_streaming):
    path = tmp_path / "sq8.npz"
    _write_npz(path)
    ctx = _pipeline(path, use_streaming=use_streaming, config=_config())
    assert ctx is not None and ctx.use_streaming == use_streaming
    train = ctx.train_streaming_loader if use_streaming else ctx.train_loader
    val = ctx.val_streaming_loader if use_streaming else ctx.val_loader
    expect_w = bool(getattr(ctx, "value_weights_in_batch", False))
    train_games, _ = _games_and_weights(train, expect_w)
    val_games, _ = _games_and_weights(val, expect_w)

    assert len(val_games) > 0
    assert set(train_games).isdisjoint(set(val_games)), "a game appears in both train and validation"
    # every row is used exactly once across the two sides
    assert len(train_games) + len(val_games) == ctx.train_size + ctx.val_size


@pytest.mark.parametrize("use_streaming", [False, True])
def test_the_number_of_games_is_not_the_number_of_files(tmp_path, use_streaming):
    path = tmp_path / "sq8.npz"
    _write_npz(path, n_games=40)
    assert _pipeline(path, use_streaming=use_streaming, config=_config()).num_games == 40


@pytest.mark.parametrize("use_streaming", [False, True])
def test_value_weights_give_each_game_equal_total_weight(tmp_path, use_streaming):
    path = tmp_path / "sq8.npz"
    lengths = _write_npz(path)
    ctx = _pipeline(path, use_streaming=use_streaming, config=_config())
    assert getattr(ctx, "value_weights_in_batch", False) is True
    train = ctx.train_streaming_loader if use_streaming else ctx.train_loader
    games, weights = _games_and_weights(train, expect_weights=True)
    assert weights is not None and len(weights) == len(games)

    totals = {g: weights[games == g].sum() for g in np.unique(games)}
    vals = np.array(list(totals.values()))
    np.testing.assert_allclose(vals, vals.mean(), rtol=1e-5)
    # mean weight 1 keeps the loss scale; long games are down-weighted
    np.testing.assert_allclose(weights.mean(), 1.0, rtol=1e-5)
    long_g = max(totals, key=lambda g: lengths[g])
    short_g = min(totals, key=lambda g: lengths[g])
    assert weights[games == long_g][0] < weights[games == short_g][0]


def test_flags_default_on_and_can_be_disabled(tmp_path):
    from app.training.config import TrainConfig

    fields = TrainConfig.__dataclass_fields__
    assert fields["val_split_by_game"].default is True
    assert fields["per_game_value_weighting"].default is True

    path = tmp_path / "sq8.npz"
    _write_npz(path)
    ctx = _pipeline(
        path,
        use_streaming=False,
        config=_config(val_split_by_game=False, per_game_value_weighting=False),
    )
    assert ctx.value_weights_in_batch is False
    batch = next(iter(ctx.train_loader))
    assert len(batch) == 4  # (features, globals, value, policy): old layout, no weights


def test_weighted_value_loss_matches_train_loss_conventions():
    from app.training.game_split import weighted_value_loss

    torch.manual_seed(0)
    pred = torch.tanh(torch.randn(32, 2))
    target = torch.sign(torch.randn(32, 1))
    ones = torch.ones(32)
    # uniform weights == the scalar loss train.py uses (MSE on column 0)
    expected = torch.nn.functional.mse_loss(pred[:, 0], target.reshape(-1))
    torch.testing.assert_close(weighted_value_loss(pred, target, ones), expected)
    # zero weight removes a sample
    w = ones.clone()
    w[0] = 0.0
    expected_drop = torch.nn.functional.mse_loss(pred[1:, 0], target[1:].reshape(-1))
    torch.testing.assert_close(weighted_value_loss(pred, target, w), expected_drop)
    # multi-player: masked to active players
    mp_target = torch.sign(torch.randn(32, 4))
    nplayers = torch.full((32,), 2)
    mp = weighted_value_loss(torch.tanh(torch.randn(32, 4)), mp_target, ones, multi_player=True, num_players=nplayers)
    assert torch.isfinite(mp)


def test_game_split_is_deterministic_and_never_divides_a_game():
    from app.training.game_split import per_game_value_weights, split_indices_by_game

    gids = np.repeat([f"g{i}" for i in range(200)], 7)
    tr1, va1 = split_indices_by_game(gids, 0.2, seed=3)
    _, va2 = split_indices_by_game(gids, 0.2, seed=3)
    np.testing.assert_array_equal(va1, va2)
    assert set(gids[tr1]).isdisjoint(set(gids[va1]))
    assert 0.1 < len(va1) / len(gids) < 0.3
    w = per_game_value_weights(np.array(["a", "a", "a", "b"]))
    np.testing.assert_allclose(w, [2 / 3, 2 / 3, 2 / 3, 2.0])
