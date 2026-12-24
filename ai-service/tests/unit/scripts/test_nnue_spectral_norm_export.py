"""A network trained with spectral norm is saved so that every player can load it."""

from __future__ import annotations

import pytest
import torch

from app.ai.nnue import (
    MultiPlayerNNUE,
    RingRiftNNUE,
    _read_verified_nnue,
    get_feature_dim,
    nnue_checkpoint_metadata,
    without_spectral_norm,
)
from app.ai.serving_checkpoint import checkpoint_digest
from app.ai.unified_loader import UnifiedModelLoader
from app.models import BoardType
from scripts.train_nnue import ModelEMA, exported_states, prepare_model_for_qat, transfer_source_name

BOARD = BoardType.HEX8


def _trained(num_players: int = 2, **options):
    """A tiny network whose weights and spectral vectors have moved, as in training."""
    torch.manual_seed(5)
    options = {"board_type": BOARD, "hidden_dim": 16, "use_spectral_norm": True, **options}
    model = RingRiftNNUE(**options) if num_players == 2 else MultiPlayerNNUE(num_players=num_players, **options)
    ema = ModelEMA(model, decay=0.5)
    model.train()
    for _ in range(3):
        model(torch.rand(4, get_feature_dim(BOARD)))
        with torch.no_grad():
            for param in model.parameters():
                param.add_(0.05 * torch.randn_like(param))
        ema.update(model)
    return model.eval(), ema


def _save(path, state, num_players: int = 2, **extra):
    torch.save({
        "model_state_dict": state,
        "architecture_version": RingRiftNNUE.ARCHITECTURE_VERSION,
        **nnue_checkpoint_metadata(BOARD, num_players),
        **extra,
    }, path)
    return path


def _scores(model, features):
    with torch.no_grad():
        return model(features)


@pytest.fixture
def features():
    return torch.rand(32, get_feature_dim(BOARD), generator=torch.Generator().manual_seed(9))


def test_saved_network_loads_and_scores_the_same(tmp_path, features):
    model, _ = _trained()
    state, _ = exported_states(model)
    path = _save(tmp_path / "net.pt", state, hidden_dim=16)
    loaded = UnifiedModelLoader(device="cpu").load(path, board_type=BOARD, num_players=2, allow_fresh=False)
    assert torch.equal(_scores(loaded.model.eval(), features), _scores(model, features))


def test_averaged_network_scores_as_it_did_in_validation(tmp_path, features):
    model, ema = _trained()
    _, state = exported_states(model, ema)
    ema.apply_shadow(model)
    validated = _scores(model, features)
    ema.restore(model)
    assert not torch.equal(validated, _scores(model, features))
    path = _save(tmp_path / "net_ema.pt", state, hidden_dim=16)
    loaded = UnifiedModelLoader(device="cpu").load(path, board_type=BOARD, num_players=2, allow_fresh=False)
    assert torch.equal(_scores(loaded.model.eval(), features), validated)


@pytest.mark.parametrize("num_players", [2, 4])
def test_the_service_loader_reads_it(tmp_path, features, num_players):
    model, _ = _trained(num_players, hidden_dim=256)
    state, _ = exported_states(model)
    path = _save(tmp_path / "net.pt", state, num_players)
    loaded = _read_verified_nnue(path, BOARD, num_players, checkpoint_digest(path)).eval()
    plain = type(model)(board_type=BOARD, **({} if num_players == 2 else {"num_players": num_players}))
    plain.load_state_dict(state, strict=True)
    assert torch.equal(_scores(plain.eval(), features), _scores(model, features))
    if num_players == 2:
        assert torch.equal(_scores(loaded, features), _scores(model, features))
    else:  # The service folds one output per player into one, on the effective weights.
        assert torch.equal(loaded.output.weight, state["output.weight"].mean(dim=0, keepdim=True))


def test_every_layer_type_is_converted(features):
    model, _ = _trained(num_heads=4, use_batch_norm=True)
    plain = RingRiftNNUE(board_type=BOARD, hidden_dim=16, num_heads=4, use_batch_norm=True)
    plain.load_state_dict(exported_states(model)[0], strict=True)
    assert torch.equal(_scores(plain.eval(), features), _scores(model, features))


def test_networks_without_spectral_norm_are_saved_as_before():
    model, ema = _trained(use_spectral_norm=False, use_batch_norm=True)
    state, averaged = exported_states(model, ema)
    # The averaged network takes its batch-norm statistics from the trained one.
    for saved, original in ((state, model.state_dict()), (averaged, {**model.state_dict(), **ema.shadow})):
        assert list(saved) == list(original)
        assert all(torch.equal(saved[key], original[key]) for key in original)


def test_weights_averaged_on_the_multi_gpu_wrapper():
    model, ema = _trained()
    expected = exported_states(model, ema)[1]
    ema.shadow = {f"module.{key}": value for key, value in ema.shadow.items()}
    averaged = exported_states(model, ema)[1]
    assert list(averaged) == list(expected)
    assert all(torch.equal(averaged[key], expected[key]) for key in expected)


def test_a_saved_network_can_still_start_a_spectral_norm_run():
    model, _ = _trained()
    for source in (exported_states(model)[0], model.state_dict()):  # new files, and files saved before
        assert all(transfer_source_name(name, source) in source for name, _ in model.named_parameters())


def test_an_averaged_batch_norm_network_loads_and_scores_as_in_validation(features):
    model, ema = _trained(use_batch_norm=True)
    averaged = exported_states(model, ema)[1]
    ema.apply_shadow(model)
    plain = RingRiftNNUE(board_type=BOARD, hidden_dim=16, use_batch_norm=True)
    plain.load_state_dict(averaged, strict=True)
    assert torch.equal(_scores(plain.eval(), features), _scores(model, features))


@pytest.mark.parametrize("use_batch_norm", [False, True])
def test_files_saved_during_quantization_aware_training_load(use_batch_norm):
    model, ema = _trained(use_spectral_norm=False, use_batch_norm=use_batch_norm)
    model = prepare_model_for_qat(model)
    model(torch.rand(4, get_feature_dim(BOARD)))
    before = ema.shadow["output.weight"].clone()
    with torch.no_grad():
        model.output.weight.add_(1)
    ema.update(model)
    assert not torch.equal(ema.shadow["output.weight"], before)
    assert any("fake_quant" in key for key in model.state_dict())
    for state in exported_states(model, ema):
        plain = RingRiftNNUE(board_type=BOARD, hidden_dim=16, use_batch_norm=use_batch_norm)
        plain.load_state_dict(state, strict=True)


def test_unrelated_names_are_kept():
    state = {"layer.weight_u": torch.ones(2), "bias": torch.zeros(1)}
    assert without_spectral_norm(state) == state
