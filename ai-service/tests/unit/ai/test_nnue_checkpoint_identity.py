"""A cached evaluator must still belong to the requested bytes and seats."""

import os

import pytest
import torch

from app.ai import nnue
from app.ai.serving_checkpoint import checkpoint_digest
from app.models import BoardType

BOARD = BoardType.SQUARE8


@pytest.fixture
def artifact(tmp_path, monkeypatch):
    path = tmp_path / "test-only.pt"
    monkeypatch.setattr(nnue, "_NNUE_CACHE", {})
    monkeypatch.setattr(nnue, "get_nnue_model_path", lambda *a, **kw: path)
    return path


def save(path, bias=1.0, **metadata):
    state = nnue.RingRiftNNUE(board_type=BOARD).state_dict()
    state["output.bias"].fill_(bias)
    with path.open("wb") as stream:
        torch.save({"model_state_dict": state, **metadata}, stream)


def load(fresh=False):
    return nnue.load_nnue_model(BOARD, device="cpu", allow_fresh=fresh)


def test_same_size_timestamp_replacement_refreshes_cached_module(artifact):
    save(artifact)
    first = load()
    assert first is load()
    before = artifact.stat()
    replacement = artifact.with_name("replacement.pt")
    save(replacement, bias=-1)
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(artifact)
    assert artifact.stat().st_mtime_ns == before.st_mtime_ns
    assert artifact.stat().st_size == before.st_size

    second = load()
    assert second is not first and second is load()
    assert first.output.bias.item() == 1 and second.output.bias.item() == -1
    assert second.loaded_checkpoint_sha256 == checkpoint_digest(artifact)
    assert len(nnue._NNUE_CACHE) == 1


def test_strict_load_cannot_inherit_fresh_weights(artifact):
    assert load(fresh=True).used_fresh_weights
    assert load() is None
    save(artifact)
    assert load().used_fresh_weights is False


def test_deleted_weights_do_not_survive_in_cache(artifact):
    save(artifact)
    assert load() is not None
    artifact.unlink()
    assert load() is None


def test_replacement_during_deserialization_is_rejected(artifact, monkeypatch):
    save(artifact)
    original_load = nnue.safe_load_checkpoint

    def replace(*args, **kwargs):
        data = original_load(*args, **kwargs)
        save(artifact, bias=-1)
        return data

    monkeypatch.setattr(nnue, "safe_load_checkpoint", replace)
    assert load() is None
    assert not nnue._NNUE_CACHE


@pytest.mark.parametrize("fault", ["empty", "foreign", "missing", "nonfinite", "board", "seats"])
@pytest.mark.parametrize("batch", [False, True])
def test_incomplete_or_mismatched_weights_never_count_as_loaded(artifact, fault, batch):
    if fault == "empty":
        torch.save({}, artifact)
    elif fault == "foreign":
        torch.save({"conv.weight": torch.ones(1)}, artifact)
    elif fault == "missing":
        state = nnue.RingRiftNNUE(board_type=BOARD).state_dict()
        del state["output.weight"]
        torch.save({"model_state_dict": state}, artifact)
    elif fault == "nonfinite":
        save(artifact, bias=float("nan"))
    elif fault == "board":
        save(artifact, board_type="hex8")
    else:
        save(artifact, num_players=3)
    if batch:
        evaluator = nnue.BatchNNUEEvaluator(BOARD, model_path=artifact)
        assert not evaluator.available and evaluator.model is None
    else:
        assert load() is None


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("fault", ["wrong-board", "unknown-width", "version", "dimension", "fractional-seats"])
def test_checkpoint_must_describe_a_known_layout_for_the_board(artifact, batch, fault):
    state = nnue.RingRiftNNUE(board_type=BOARD).state_dict()
    requested = BOARD
    metadata = {}
    if fault == "wrong-board":
        # An old header without board_type is still identifiable by tensor width.
        requested = BoardType.HEX8
    elif fault == "unknown-width":
        state["accumulator.weight"] = state["accumulator.weight"][:, :-1]
    elif fault == "version":
        metadata["feature_version"] = nnue.NNUE_FEATURE_V2
    elif fault == "dimension":
        metadata["input_dim"] = nnue.FEATURE_DIMS[BoardType.HEX8]
    else:
        metadata["num_players"] = 2.0
    torch.save({"model_state_dict": state, **metadata}, artifact)
    if batch:
        assert not nnue.BatchNNUEEvaluator(requested, model_path=artifact).available
    else:
        assert nnue.load_nnue_model(requested, device="cpu", allow_fresh=False) is None


@pytest.mark.parametrize("board", list(nnue.BOARD_SIZES))
@pytest.mark.parametrize("legacy", [1, 2])
def test_migration_preserves_old_linear_response_in_v3_layout(board, legacy):
    spatial = nnue.SPATIAL_DIMS_V1[board]
    globals_count = nnue.GLOBAL_FEATURES_V2 if legacy == 2 else 0
    width = spatial + globals_count
    weights = torch.arange(1, width + 1, dtype=torch.float64).reshape(1, -1)
    migrated, version = nnue._migrate_legacy_state_dict(
        {"accumulator.weight": weights}, "v1.3.0", nnue.FEATURE_DIMS[board], board,
    )
    assert version == legacy
    # Make unused V3 channels nonzero to catch accidental weights on marker planes.
    sample = torch.full((nnue.FEATURE_DIMS[board],), -3.0, dtype=weights.dtype)
    sample[:spatial] = 2
    start = len(sample) - nnue.GLOBAL_FEATURES
    sample[start:start + globals_count] = 7
    old = torch.cat([sample[:spatial], sample[start:start + globals_count]])
    assert (migrated["accumulator.weight"] @ sample).item() == (weights @ old).item()


@pytest.mark.parametrize("device", [None, "mps", "cuda:0"])
def test_force_cpu_takes_precedence_over_accelerator_requests(artifact, monkeypatch, device):
    save(artifact)
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    targets = []

    def observe_transfer(model, target):
        targets.append(torch.device(target).type)
        return model

    monkeypatch.setattr(nnue.RingRiftNNUE, "to", observe_transfer)
    assert nnue.load_nnue_model(BOARD, device=device, allow_fresh=False) is not None
    assert nnue.BatchNNUEEvaluator(BOARD, device=device).available
    assert targets == ["cpu", "cpu"]


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("declaration", ["bad", "alias", "quarantined"])
def test_direct_loads_respect_withdrawal_after_cache_fill(artifact, monkeypatch, batch, declaration):
    import app.ai.serving_checkpoint as identity

    target = artifact.with_name("target.pt")
    save(target)
    artifact.symlink_to(target)
    sha = checkpoint_digest(artifact)
    note = target.with_suffix(".pt.sha256")
    note.write_text(sha)
    assert load() is not None
    if declaration == "quarantined":
        monkeypatch.setattr(identity, "QUARANTINED", {sha})
    elif declaration == "alias":
        artifact.with_suffix(".pt.sha256").write_text("1" * 64)
    else:
        note.write_text("0" * 64)
    if batch:
        assert not nnue.BatchNNUEEvaluator(BOARD, model_path=artifact).available
    else:
        assert load() is None


@pytest.mark.parametrize("requested", ["experiment", "canonical_hex8_2p", "canonical_square8_4p"])
def test_missing_explicit_ids_do_not_borrow_the_default(artifact, monkeypatch, requested):
    save(artifact)

    def path(board_type, num_players=2, model_id=None):
        return artifact.with_name(model_id + ".pt") if model_id else artifact

    monkeypatch.setattr(nnue, "get_nnue_model_path", path)
    assert nnue.load_nnue_model(BOARD, 2, requested, "cpu", allow_fresh=False) is None
    assert load() is not None


def test_model_root_and_suffix_for_private_qualification(tmp_path):
    from types import SimpleNamespace

    from app.ai.serving_checkpoint import serving_path
    from app.models import AIType

    root = tmp_path / "models"
    directory = root / "nnue"
    directory.mkdir(parents=True)
    tier = SimpleNamespace(use_neural_net=True, ai_type=AIType.MINIMAX, board_type=BOARD,
                           num_players=2, model_id=None)
    legacy = directory / "nnue_square8.pt"
    legacy.touch()
    assert serving_path(root, tier) == legacy
    primary = directory / "nnue_square8_2p.pt"
    primary.touch()
    assert serving_path(root, tier) == primary
    tier.num_players = 3
    assert serving_path(root, tier) == directory / "nnue_square8_3p.pt"
    tier.model_id = "requested.pt"
    assert serving_path(root, tier) == directory / "requested.pt"


@pytest.mark.parametrize("seats", [2, 3, 4])
def test_future_checkpoint_headers_disambiguate_seats(artifact, seats):
    header = nnue.nnue_checkpoint_metadata(BOARD, seats)
    assert header == {"board_type": BOARD.value, "num_players": seats,
                      "feature_version": nnue.CURRENT_NNUE_FEATURE_VERSION,
                      "input_dim": nnue.FEATURE_DIMS[BOARD]}
    save(artifact, **header)
    assert nnue.load_nnue_model(BOARD, seats, device="cpu", allow_fresh=False) is not None
    assert nnue.load_nnue_model(BOARD, 3 if seats == 2 else 2, device="cpu", allow_fresh=False) is None
