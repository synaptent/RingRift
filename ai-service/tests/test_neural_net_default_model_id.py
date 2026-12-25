from __future__ import annotations

import os
from functools import partial
from pathlib import Path

import pytest
import torch

from app.ai import neural_net as neural_net_mod
from app.ai.neural_net import NeuralNetAI, RingRiftCNN_v2, RingRiftCNN_v3
from app.ai.serving_checkpoint import checkpoint_digest
from app.models import AIConfig, BoardType
from app.training.model_versioning import ModelVersionManager


def _write_versioned_checkpoint(
    models_dir: Path,
    filename: str,
    *,
    board_size: int,
) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    manager = ModelVersionManager()

    model = RingRiftCNN_v2(
        board_size=board_size,
        in_channels=14,
        global_features=20,
        num_res_blocks=2,
        num_filters=24,
        history_length=3,
        policy_size=123,
    )
    metadata = manager.create_metadata(model)
    manager.save_checkpoint(model, metadata, str(models_dir / filename))


def _write_v3_versioned_checkpoint(
    models_dir: Path,
    filename: str,
    *,
    board_size: int,
    num_players: int,
) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    manager = ModelVersionManager()

    model = RingRiftCNN_v3(
        board_size=board_size,
        in_channels=14,
        global_features=20,
        num_res_blocks=2,
        num_filters=24,
        history_length=3,
        num_players=num_players,
    )
    metadata = manager.create_metadata(model)
    manager.save_checkpoint(model, metadata, str(models_dir / filename))


def test_neural_netai_defaults_to_v5_sq8_model_id_when_available(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When nn_model_id is unset, square8 should prefer v5/v3-family checkpoints."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")

    base_dir = tmp_path / "ai-service"
    models_dir = base_dir / "models"

    _write_v3_versioned_checkpoint(
        models_dir,
        "ringrift_v5_sq8_2p_2xh100.pth",
        board_size=8,
        num_players=2,
    )

    neural_net_mod._MODEL_CACHE.clear()

    cfg = AIConfig(
        difficulty=6,
        rng_seed=1,
        use_neural_net=True,
        allow_fresh_weights=False,
    )
    nn = NeuralNetAI(player_number=1, config=cfg)
    nn._base_dir = str(base_dir)
    nn._ensure_model_initialized(BoardType.SQUARE8)

    assert nn.model is not None
    model = getattr(nn.model, "_orig_mod", nn.model)
    assert isinstance(model, RingRiftCNN_v3)


def test_neural_netai_does_not_append_square19_suffix_when_model_id_includes_board_hint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Square19 defaults should not double-suffix ids like *_sq19_2p_19x19."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")

    base_dir = tmp_path / "ai-service"
    models_dir = base_dir / "models"

    _write_versioned_checkpoint(
        models_dir,
        "ringrift_v4_sq19_2p.pth",
        board_size=19,
    )

    neural_net_mod._MODEL_CACHE.clear()

    cfg = AIConfig(
        difficulty=6,
        rng_seed=1,
        use_neural_net=True,
        allow_fresh_weights=False,
    )
    nn = NeuralNetAI(player_number=1, config=cfg)
    nn._base_dir = str(base_dir)
    nn._ensure_model_initialized(BoardType.SQUARE19)

    assert nn.model is not None
    model = getattr(nn.model, "_orig_mod", nn.model)
    assert isinstance(model, RingRiftCNN_v2)


def test_neural_netai_infers_architecture_from_bare_state_dict_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Legacy checkpoints without metadata should still load via shape inference."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")

    base_dir = tmp_path / "ai-service"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Use non-default shapes so the test fails unless NeuralNetAI infers the
    # correct num_filters/policy_size from the state_dict.
    legacy_model = RingRiftCNN_v2(
        board_size=8,
        in_channels=14,
        global_features=20,
        num_res_blocks=2,
        num_filters=24,
        history_length=3,
        policy_size=123,
    )
    torch.save(legacy_model.state_dict(), models_dir / "legacy_bare_state_dict.pth")

    neural_net_mod._MODEL_CACHE.clear()

    cfg = AIConfig(
        difficulty=6,
        rng_seed=1,
        use_neural_net=True,
        allow_fresh_weights=False,
        nn_model_id="legacy_bare_state_dict",
    )
    nn = NeuralNetAI(player_number=1, config=cfg)
    nn._base_dir = str(base_dir)
    nn._ensure_model_initialized(BoardType.SQUARE8)

    assert nn.model is not None
    model = getattr(nn.model, "_orig_mod", nn.model)
    assert isinstance(model, RingRiftCNN_v2)
    assert model.num_filters == 24
    assert model.policy_size == 123


def test_neural_netai_repairs_value_fc1_shape_mismatch_by_rebuilding_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """NeuralNetAI should self-heal when instantiated with stale hyperparams.

    This regression test covers the failure mode observed in tournaments:
    a checkpoint trained with 192 filters (value_fc1 in_features=212) loaded
    into a runtime model built with 128 filters (expected in_features=148),
    which caused neural tiers to silently fall back to heuristic rollouts.
    """
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")

    base_dir = tmp_path / "ai-service"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save a small versioned checkpoint with non-default shapes so the test is fast
    # but still exercises the repair logic.
    manager = ModelVersionManager()
    checkpoint_filters = 24
    checkpoint_policy_size = 123
    checkpoint_model = RingRiftCNN_v2(
        board_size=8,
        in_channels=14,
        global_features=20,
        num_res_blocks=2,
        num_filters=checkpoint_filters,
        history_length=3,
        policy_size=checkpoint_policy_size,
    )
    metadata = manager.create_metadata(checkpoint_model)
    ckpt_path = models_dir / "repair_test.pth"
    manager.save_checkpoint(checkpoint_model, metadata, str(ckpt_path))

    neural_net_mod._MODEL_CACHE.clear()

    cfg = AIConfig(
        difficulty=6,
        rng_seed=1,
        use_neural_net=True,
        allow_fresh_weights=False,
        nn_model_id="repair_test",
    )
    nn = NeuralNetAI(player_number=1, config=cfg)
    nn._base_dir = str(base_dir)

    # Force an incorrect model shape (simulates stale defaults).
    nn.model = RingRiftCNN_v2(
        board_size=8,
        in_channels=14,
        global_features=20,
        num_res_blocks=2,
        num_filters=16,  # wrong on purpose
        history_length=3,
        policy_size=checkpoint_policy_size,
    )
    nn.model.to(nn.device)

    nn._load_model_checkpoint(str(ckpt_path))

    assert nn.model is not None
    assert nn.model.num_filters == checkpoint_filters
    assert nn.model.value_fc1.in_features == checkpoint_filters + 20


def test_neural_netai_infers_num_players_for_v3_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """V3 checkpoints may be trained with num_players=2/3/4; infer from weights."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")

    base_dir = tmp_path / "ai-service"
    models_dir = base_dir / "models"

    _write_v3_versioned_checkpoint(
        models_dir,
        "v3_num_players_2.pth",
        board_size=8,
        num_players=2,
    )

    neural_net_mod._MODEL_CACHE.clear()

    cfg = AIConfig(
        difficulty=6,
        rng_seed=1,
        use_neural_net=True,
        allow_fresh_weights=False,
        nn_model_id="v3_num_players_2",
    )
    nn = NeuralNetAI(player_number=1, config=cfg)
    nn._base_dir = str(base_dir)
    nn._ensure_model_initialized(BoardType.SQUARE8)

    assert nn.model is not None
    model = getattr(nn.model, "_orig_mod", nn.model)
    assert isinstance(model, RingRiftCNN_v3)
    assert model.num_players == 2
    assert model.num_filters == 24


@pytest.mark.parametrize("filename", ["canonical_square8_2p.pth", "ringrift_best_square8_2p.pth"])
def test_neural_netai_finds_promoted_square8_model_under_ladder_alias(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    filename: str,
) -> None:
    """The ladder asks for ``ringrift_best_sq8_2p`` but promotion writes the
    full-board names. The promoted checkpoint must still be found instead of
    silently running without a network."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")

    base_dir = tmp_path / "ai-service"
    models_dir = base_dir / "models"
    _write_v3_versioned_checkpoint(models_dir, filename, board_size=8, num_players=2)

    neural_net_mod._MODEL_CACHE.clear()

    cfg = AIConfig(
        difficulty=6,
        rng_seed=1,
        nn_model_id="ringrift_best_sq8_2p",
        use_neural_net=True,
        allow_fresh_weights=False,
    )
    nn = NeuralNetAI(player_number=1, config=cfg)
    nn._base_dir = str(base_dir)
    nn._ensure_model_initialized(BoardType.SQUARE8)

    assert nn.model is not None
    model = getattr(nn.model, "_orig_mod", nn.model)
    assert isinstance(model, RingRiftCNN_v3)


@pytest.mark.parametrize("num_heuristics", [21, 49])
def test_neural_netai_loads_v5_heavy_checkpoint_without_explicit_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    num_heuristics: int,
) -> None:
    """The live play path never sets nn_model_version. A v5-heavy checkpoint
    used to be built as v2 and refused by the strict version check, so the AI
    silently fell back to heuristic search."""
    from app.ai.neural_net.v5_heavy import HexNeuralNet_v5_Heavy, create_v5_heavy_model

    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    models_dir = tmp_path / "ai-service" / "models"
    models_dir.mkdir(parents=True)
    model = create_v5_heavy_model(board_type="hex8", num_players=2, in_channels=40, num_heuristics=num_heuristics)
    manager = ModelVersionManager()
    metadata = manager.create_metadata(model)
    path = models_dir / "frontier_hex8_2p.pth"
    manager.save_checkpoint(model, metadata, str(path))

    neural_net_mod._MODEL_CACHE.clear()
    cfg = AIConfig(difficulty=9, rng_seed=1, nn_model_id=str(path), use_neural_net=True, allow_fresh_weights=False)
    nn = NeuralNetAI(player_number=1, config=cfg)
    nn._base_dir = str(tmp_path / "ai-service")
    nn._ensure_model_initialized(BoardType.HEX8)

    loaded = getattr(nn.model, "_orig_mod", nn.model)
    assert isinstance(loaded, HexNeuralNet_v5_Heavy)
    assert nn.loaded_checkpoint_path == str(path)
    assert nn.loaded_checkpoint_sha256 == checkpoint_digest(path)

    from app.training.initial_state import create_initial_state

    values, _ = nn.evaluate_batch([create_initial_state(BoardType.HEX8, 2)])
    assert len(values) == 1


def test_v5_heavy_21_feature_model_gets_fast_heuristic_features(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """21-wide models are trained on the fast extractor; inference used to
    feed them the first 21 *full* features, which are different quantities."""
    import app.training.fast_heuristic_features as fhf
    from app.ai.neural_net.v5_heavy import create_v5_heavy_model
    from app.training.initial_state import create_initial_state

    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    calls: list[str] = []
    real_fast, real_full = fhf.extract_heuristic_features, fhf.extract_full_heuristic_features

    def fast(*a, **k):
        calls.append("fast")
        return real_fast(*a, **k)

    def full(*a, **k):
        calls.append("full")
        return real_full(*a, **k)

    monkeypatch.setattr(fhf, "extract_heuristic_features", fast)
    monkeypatch.setattr(fhf, "extract_full_heuristic_features", full)

    models_dir = tmp_path / "ai-service" / "models"
    models_dir.mkdir(parents=True)
    model = create_v5_heavy_model(board_type="hex8", num_players=2, in_channels=40, num_heuristics=21)
    manager = ModelVersionManager()
    path = models_dir / "fast21_hex8_2p.pth"
    manager.save_checkpoint(model, manager.create_metadata(model), str(path))

    neural_net_mod._MODEL_CACHE.clear()
    cfg = AIConfig(difficulty=9, rng_seed=1, nn_model_id=str(path), use_neural_net=True, allow_fresh_weights=False)
    nn = NeuralNetAI(player_number=1, config=cfg)
    nn._base_dir = str(tmp_path / "ai-service")
    nn._ensure_model_initialized(BoardType.HEX8)
    nn.evaluate_batch([create_initial_state(BoardType.HEX8, 2)])

    assert calls and set(calls) == {"fast"}


@pytest.fixture
def replaceable_model(monkeypatch, tmp_path):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    path = tmp_path / "square8_2p.pth"
    model = RingRiftCNN_v2(
        board_size=8, in_channels=14, global_features=20,
        num_res_blocks=2, num_filters=24, history_length=3, policy_size=123,
    )

    def publish(value):
        state = model.state_dict()
        state["conv1.weight"].fill_(value)
        replacement = path.with_name("next.pth")
        with replacement.open("wb") as f:
            torch.save(state, f)
        if path.exists():
            before = path.stat()
            os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
            assert replacement.stat().st_size == before.st_size
            assert replacement.stat().st_mtime_ns == before.st_mtime_ns
        replacement.replace(path)

    def load(fresh=False):
        cfg = AIConfig(
            difficulty=6, rng_seed=1, use_neural_net=True, nn_model_id=str(path),
            allow_fresh_weights=fresh,
        )
        ai = NeuralNetAI(player_number=1, config=cfg)
        ai._base_dir = str(tmp_path)
        ai._ensure_model_initialized(BoardType.SQUARE8)
        return ai

    neural_net_mod._MODEL_CACHE.clear()
    publish(1)
    yield path, publish, load
    neural_net_mod._MODEL_CACHE.clear()


def test_cached_cnn_tracks_contents_when_timestamp_and_size_match(replaceable_model):
    path, publish, load = replaceable_model
    initial = load()
    assert initial.model is load().model
    publish(2)
    updated = load()
    assert initial.model is not updated.model
    assert initial.model.conv1.weight.flatten()[0].item() == 1
    assert updated.model.conv1.weight.flatten()[0].item() == 2
    assert initial.loaded_checkpoint_sha256 != checkpoint_digest(path)
    assert updated.loaded_checkpoint_sha256 == checkpoint_digest(path)
    assert load().loaded_checkpoint_sha256 == checkpoint_digest(path)


def test_ignore_random_cnn_after_an_offline_load_error(replaceable_model, monkeypatch):
    _, _, load = replaceable_model

    def reject(*args):
        raise RuntimeError("injected incompatible weights")

    monkeypatch.setattr(NeuralNetAI, "_load_model_checkpoint", reject)
    offline = load(fresh=True)
    assert offline.loaded_checkpoint_path is None
    assert offline.loaded_checkpoint_sha256 is None
    with pytest.raises(RuntimeError, match="injected incompatible"):
        load()


def _wrong_output(name, model, state, metadata):
    """Make the file's layer give one value more than the model's."""
    if not hasattr(model, name):  # Only v3 networks have rank_dist_fc2
        setattr(model, name, torch.nn.Linear(2, 4))
        state[f"{name}.weight"] = torch.zeros(4, 2)
    weight = state[f"{name}.weight"]
    state[f"{name}.weight"] = torch.zeros(weight.shape[0] + 1, *weight.shape[1:])


def _wrong_input(name, model, state, metadata):
    weight = state[f"{name}.weight"]
    state[f"{name}.weight"] = torch.zeros(weight.shape[0], weight.shape[1] + 1, *weight.shape[2:])


def _wrong_globals(model, state, metadata):
    metadata.global_features = 7


@pytest.mark.parametrize(("spoil", "reason"), [
    (_wrong_globals, "global_features"),
    (partial(_wrong_input, "value_fc1"), "value_fc1"),
    (partial(_wrong_output, "value_fc2"), "value_fc2"),
    (partial(_wrong_output, "rank_dist_fc2"), "rank_dist_fc2"),
    (partial(_wrong_input, "conv1"), "conv1"),
], ids=["globals", "value input", "value output", "ranks", "channels"])
def test_a_file_that_does_not_fit_is_never_taken_as_loaded(replaceable_model, monkeypatch, spoil, reason):
    path, _, load = replaceable_model
    model = RingRiftCNN_v2(
        board_size=8, in_channels=14, global_features=20,
        num_res_blocks=2, num_filters=24, history_length=3, policy_size=123,
    )
    torch.nn.init.ones_(model.conv1.weight)
    manager = ModelVersionManager()
    manager.save_checkpoint(model, manager.create_metadata(model), str(path))
    rebuild = NeuralNetAI._maybe_rebuild_model_to_match_checkpoint

    def spoiled(self, state, metadata):
        result = rebuild(self, state, metadata)
        spoil(self.model, state, metadata)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(NeuralNetAI, "_maybe_rebuild_model_to_match_checkpoint", spoiled)
        offline = load(fresh=True)
        assert (offline.loaded_checkpoint_path, offline.loaded_checkpoint_sha256) == (None, None)
        assert not torch.all(offline.model.conv1.weight == 1)
        assert not offline.model.training
        # The random network must not wait in the cache for a load that forbids it
        assert not neural_net_mod._MODEL_CACHE
        with pytest.raises(RuntimeError, match=reason):
            load()

    # The same file, when it fits, is loaded whether or not fresh weights are allowed
    for fresh in (True, False):
        good = load(fresh=fresh)
        assert good.loaded_checkpoint_sha256 == checkpoint_digest(path)
        assert torch.all(good.model.conv1.weight == 1)


def test_cnn_replaced_during_load_cannot_enter_cache(replaceable_model, monkeypatch):
    _, publish, load = replaceable_model
    original = NeuralNetAI._load_model_checkpoint

    def replace(*args):
        original(*args)
        publish(2)

    monkeypatch.setattr(NeuralNetAI, "_load_model_checkpoint", replace)
    with pytest.raises(RuntimeError, match="changed during load"):
        load()
    assert not neural_net_mod._MODEL_CACHE


@pytest.mark.parametrize("num_players, expected", [
    (2, "canonical_square8_2p.pth"),
    (3, "ringrift_best_square8_3p.pth"),
])
def test_the_default_network_is_the_one_for_the_number_of_players(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    num_players: int,
    expected: str,
) -> None:
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    models_dir = tmp_path / "models"
    _write_v3_versioned_checkpoint(models_dir, "canonical_square8_2p.pth", board_size=8, num_players=2)
    _write_v3_versioned_checkpoint(models_dir, "ringrift_best_square8_3p.pth", board_size=8, num_players=3)

    neural_net_mod._MODEL_CACHE.clear()
    cfg = AIConfig(difficulty=9, rng_seed=1, use_neural_net=True, allow_fresh_weights=False, num_players=num_players)
    nn = NeuralNetAI(player_number=1, config=cfg)
    nn._base_dir = str(tmp_path)
    nn._ensure_model_initialized(BoardType.SQUARE8, cfg.num_players)

    assert Path(nn.loaded_checkpoint_path).name == expected
