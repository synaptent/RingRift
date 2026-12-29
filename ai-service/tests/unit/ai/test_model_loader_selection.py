"""The public loader must return the checkpoint it says it selected."""

from pathlib import Path

import pytest
import torch

from app.ai import nnue
from app.ai.nnue_policy import RingRiftNNUEWithPolicy
from app.models import (
    BoardType,
    loader as api,
)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    monkeypatch.setattr(api.ModelCache, "_instance", None)
    monkeypatch.setattr(api.ModelLoader, "registry", None)
    monkeypatch.setattr(api, "_default_loader", api.ModelLoader(tmp_path, device="cpu"))
    # No test may read a real install's weights, even on the old second lookup.
    original = nnue.get_nnue_model_path
    monkeypatch.setattr(
        nnue,
        "get_nnue_model_path",
        lambda *args, **kw: original(*args, **{"models_root": tmp_path / "other", **kw}),
    )
    yield
    api.clear_model_cache()


def save(path: Path, *, policy=False, board=BoardType.SQUARE8, players=2, bias=0.5, raw=False):
    model = (
        RingRiftNNUEWithPolicy(board, hidden_dim=24, num_hidden_layers=1)
        if policy
        else nnue.RingRiftNNUE(board_type=board)
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(bias)
    weights = model.state_dict()
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        weights
        if raw
        else {
            "model_state_dict": weights,
            "board_type": board.value,
            "num_players": players,
            "architecture_version": model.ARCHITECTURE_VERSION,
        },
        path,
    )
    return model.eval()


@pytest.mark.parametrize("policy", [True, False])
def test_loader_uses_the_file_it_reports(tmp_path, policy):
    root = tmp_path / "models"
    path = root / ("policy/policy_square8_2p.pth" if policy else "nnue/nnue_square8_2p_production.pth")
    expected = save(path, policy=policy)
    if not policy:
        save(tmp_path / "other/nnue/nnue_square8_2p.pt", bias=-0.5)
    kind = "policy" if policy else "nnue"
    model, info = api.get_latest_model(model_type=kind)
    assert info.path == str(path)
    assert not model.training
    assert torch.equal(model.accumulator.weight, expected.accumulator.weight)
    if policy:
        features = torch.zeros(1, nnue.get_feature_dim(BoardType.SQUARE8))
        with torch.inference_mode():
            for actual, target in zip(
                model(features, return_policy=True), expected(features, return_policy=True), strict=True
            ):
                torch.testing.assert_close(actual, target)


@pytest.mark.parametrize("policy", [True, False])
def test_primary_training_names_and_model_listing_agree(tmp_path, policy):
    kind = "policy" if policy else "nnue"
    path = tmp_path / "models/nnue" / ("nnue_policy_hex8_4p.pt" if policy else "nnue_hex8_4p.pt")
    save(path, policy=policy, board=BoardType.HEX8, players=4)
    loader = api.ModelLoader(tmp_path, device="cpu")
    model, info = api.get_latest_model("hex8", 4, kind)
    assert info.path == str(path)
    assert model.board_type == BoardType.HEX8
    again, _ = api.get_model(info.model_id, kind, "hex8", 4)
    assert again is model
    found = loader.get_available_models(board_type="hex8")
    assert [row["path"] for row in found[kind]] == [str(path)]
    assert sum(map(len, found.values())) == 1


@pytest.mark.parametrize("kind", ["nnue", "policy"])
def test_requested_weights_and_cache_stay_local_to_the_selection(tmp_path, kind):
    policy = kind == "policy"
    first = tmp_path / "models" / kind / "named.pth"
    second = tmp_path / "second/models" / kind / "named.pth"
    save(first, policy=policy, bias=0.25)
    save(second, policy=policy, bias=-0.25)
    model, original = api.get_model("named", kind)
    cached, info = api.get_model("named", kind)
    assert cached is model
    assert info.loaded_from_cache and not original.loaded_from_cache
    peer = api.ModelLoader(tmp_path / "second", device="cpu")
    other, other_info = getattr(peer, "load_" + kind)("square8", 2, "named")
    assert other_info.path == str(second)
    assert other.accumulator.weight[0, 0].item() == -0.25
    save(first, policy=policy, bias=0.75)
    updated, fresh = api.get_model("named", kind)
    assert not fresh.loaded_from_cache
    assert updated.accumulator.weight[0, 0].item() == 0.75
    first.with_suffix(".pth.sha256").write_text("0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        api.get_model("named", kind)


def test_stage_changes_and_missing_ids_do_not_borrow_the_production_checkpoint(tmp_path):
    root = tmp_path / "models/nnue"
    save(root / "nnue_square8_2p_production.pth")
    save(root / "nnue_square8_2p_staging.pth", bias=0.25)
    api.get_latest_model()
    model, info = api.get_latest_model(stage="staging")
    assert model.accumulator.weight[0, 0].item() == 0.25
    assert info.stage == "staging"
    with pytest.raises(FileNotFoundError):
        api.get_model("missing")


def test_legacy_policy_filename_and_bare_weights_still_work(tmp_path):
    path = tmp_path / "models/policy/square8_2p_policy.pth"
    save(path, policy=True, raw=True)
    model, info = api.ModelLoader(tmp_path, use_cache=False, device="cpu").load_policy(BoardType.SQUARE8, 2)
    assert isinstance(model, RingRiftNNUEWithPolicy)
    assert info.path == str(path)
    with pytest.raises(FileNotFoundError):
        api.get_model("missing", "policy")


@pytest.mark.parametrize("fault", ["board", "seats", "incomplete", "nonfinite", "nested", "metadata"])
def test_bad_policy_never_enters_cache(tmp_path, fault):
    path = tmp_path / "models/policy/policy_square8_2p.pth"
    save(path, policy=True)
    checkpoint = torch.load(path, weights_only=True)
    if fault == "board":
        checkpoint["board_type"] = "hex8"
    elif fault == "seats":
        checkpoint["num_players"] = 4
    elif fault == "nested":
        checkpoint["_versioning_metadata"] = {"config": {"board_type": "hex8"}}
    elif fault == "metadata":
        checkpoint["_versioning_metadata"] = "not a mapping"
    elif fault == "incomplete":
        del checkpoint["model_state_dict"]["to_head.bias"]
    else:
        checkpoint["model_state_dict"]["to_head.bias"].fill_(float("nan"))
    torch.save(checkpoint, path)
    with pytest.raises((RuntimeError, ValueError)):
        api.get_latest_model(model_type="policy")
    assert api.ModelCache().stats()["policy_models"] == 0


def test_eviction_releases_only_the_cache_reference(tmp_path, monkeypatch):
    root = tmp_path / "models/policy"
    for name in ("one", "two", "three"):
        save(root / f"{name}.pth", policy=True)
    borrowed, _ = api.get_model("one", "policy")
    moved = []
    monkeypatch.setattr(borrowed, "cpu", lambda: moved.append(True))
    api.get_model("two", "policy")
    api.get_model("three", "policy")
    assert api.ModelCache().stats()["policy_models"] == 2
    assert moved == []


def test_replacement_while_loading_policy_fails_without_caching(tmp_path, monkeypatch):
    path = tmp_path / "models/nnue/nnue_policy_square8_2p.pt"
    save(path, policy=True)
    original = torch.load

    def replace_after_read(*args, **kwargs):
        state = original(*args, **kwargs)
        save(path, policy=True, bias=0.25)
        return state

    monkeypatch.setattr(torch, "load", replace_after_read)
    with pytest.raises(ValueError, match="changed during load"):
        api.get_latest_model(model_type="policy")
    assert api.ModelCache().stats()["policy_models"] == 0


def test_historical_two_player_alias_never_supplies_another_seat_count(tmp_path):
    path = tmp_path / "models/nnue/nnue_square8.pt"
    save(path)
    model, info = api.get_model("canonical_square8_2p")
    assert info.path == str(path)
    assert model.loaded_checkpoint_path == str(path)
    with pytest.raises(FileNotFoundError):
        api.get_latest_model(num_players=3)


def test_an_unqualified_default_is_never_labelled_staging(tmp_path):
    path = tmp_path / "models/nnue/nnue_square8_2p.pt"
    save(path)
    _, info = api.get_latest_model(stage="staging")
    assert info.path == str(path)
    assert info.stage is None


def test_named_stage_and_pt_stage_match_the_actual_file(tmp_path):
    directory = tmp_path / "models/nnue"
    save(directory / "nnue_square8_2p.pt")
    staging = directory / "nnue_square8_2p_staging.pt"
    save(staging, bias=0.125)
    _, named = api.get_model(staging.stem)
    assert named.stage == "staging"
    model, picked = api.get_latest_model(stage="staging")
    assert model.accumulator.weight[0, 0].item() == 0.125
    assert picked.path == str(staging)
    assert picked.stage == "staging"


@pytest.mark.parametrize(
    "filename",
    [
        "nnue_policy_hex8_4p.pt",
        "nnue_policy_hex8_4p_2026-12-29.pt",
        "nnue_policy_hex8_4p-best.pt",
        "canonical_hex8_4p.pt",
    ],
)
def test_trainer_filename_keeps_its_seat_count_even_without_checkpoint_metadata(tmp_path, filename):
    path = tmp_path / "models/nnue" / filename
    save(path, policy=True, board=BoardType.HEX8, raw=True)
    with pytest.raises(ValueError, match="player count"):
        api.get_model(path.stem, "policy", "hex8", 2)
    model, _ = api.get_model(path.stem, "policy", "hex8", 4)
    assert model.board_type == BoardType.HEX8


def test_optional_metadata_can_change_without_reloading_weights(tmp_path):
    path = tmp_path / "models/nnue/nnue_square8_2p.pt"
    save(path)
    sidecar = path.with_suffix(".pt.json")
    sidecar.write_text("broken")
    model, before = api.get_latest_model()
    assert before.elo is None
    sidecar.write_text('{"elo": 1372}')
    again, after = api.get_latest_model()
    assert again is model and after.loaded_from_cache
    assert after.elo == 1372
    assert before.elo is None
