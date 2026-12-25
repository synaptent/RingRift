"""Networks and files of feature version 4 are never mixed with older ones by mistake.

The arrays have the same shape in all versions, so only the recorded number shows a mix.
"""

from __future__ import annotations

import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import app.ai._neural_net_legacy as legacy_nn
import app.ai.neural_net.hex_architectures as hex_architectures
import scripts.minimal_alphazero_loop as loop
from app.ai.feature_versions import (
    VERSION_IN_WEIGHTS,
    refuse_feature_version_mix,
    refuse_mixed_files,
    set_network_feature_version,
    weights_feature_version,
)
from app.ai.neural_net import HexNeuralNet_v3, NeuralNetAI, RingRiftCNN_v2, RingRiftCNN_v4, v5_heavy
from app.ai.unified_loader import UnifiedModelLoader
from app.models import AIConfig, BoardType
from app.training import checkpointing, generate_data, model_factory, train_model_init
from app.training.checkpointing import AsyncCheckpointer, load_weights_only, save_checkpoint
from app.training.config import TrainConfig
from app.training.data_loader import StreamingDataLoader, merge_data_files
from app.training.encoder_registry import get_encoder_for_model
from app.training.encoding import get_encoder_for_board_type
from app.training.enhancements.checkpoint_averaging import CheckpointAverager, average_checkpoints
from app.training.export_cache import merge_npz_files
from app.training.game_gauntlet import create_neural_ai
from app.training.initial_state import create_initial_state
from app.training.model_factory import _refuse_weights_of_other_version
from app.training.model_initializer import ModelConfig, ModelInitializer
from app.training.model_versioning import ModelVersionManager, save_model_checkpoint
from app.training.npz_combiner import NPZCombinerConfig, combine_npz_files
from app.training.player_count_transfer import transfer_model_players
from app.training.reanalysis import ReanalysisEngine
from app.training.train_checkpointing import load_checkpoint as load_training_checkpoint
from app.training.train_cnn_policy import PolicyDataset
from app.training.train_gnn_policy import GraphPolicyDataset
from app.training.train_hybrid import HybridPolicyDataset
from app.training.train_model_factory import create_training_model
from app.training.train_model_init import load_initial_weights
from scripts.ensemble_models import average_weights
from scripts.generate_blended_selfplay import merge_npz_files as merge_blended
from scripts.merge_training_datasets import merge_datasets
from scripts.migrate_checkpoints import migrate_checkpoint
from scripts.p2p.work_executors.training_executor import _partial_architecture_transfer
from scripts.td_error_prioritization import create_prioritized_dataset
from scripts.transfer_learning import ConfigSpec, create_transfer_checkpoint, load_and_adapt_model

MIX = "can't be mixed"


def training_file(folder, version, name=None):
    path = folder / (name or f"square8_3p_version_{version}.npz")
    policies = np.empty(2, dtype=object)
    policies[:] = [np.array([1, 2], dtype=np.int32), np.array([3], dtype=np.int32)]
    weights = np.empty(2, dtype=object)
    weights[:] = [np.array([0.5, 0.5], dtype=np.float32), np.array([1.0], dtype=np.float32)]
    np.savez(
        path, features=np.zeros((2, 56, 8, 8), np.float32), globals=np.zeros((2, 20), np.float32),
        values=np.array([1, -1], np.float32), policy_indices=policies, policy_values=weights,
        board_type=np.asarray("square8"), board_size=np.asarray(8),
        **({} if version is None else {"feature_version": np.asarray(version)}))
    return path


@pytest.mark.parametrize("first, second, refused", [
    (4, 4, False), (4, 3, True), (2, 4, True), (4, None, True), (None, 4, True),
    (1, 2, False), (3, None, False), (None, None, False),  # Each program has its own rules for these
])
def test_only_mixes_with_version_4_are_refused(tmp_path, first, second, refused):
    paths = [training_file(tmp_path, first, "a.npz"), training_file(tmp_path, second, "b.npz")]
    for check in (
        lambda: refuse_feature_version_mix(first, second, "test"),
        lambda: refuse_mixed_files(paths),
        lambda: refuse_mixed_files(paths[1:], first or 1),
    ):
        if refused:
            with pytest.raises(ValueError, match=MIX):
                check()
        else:
            check()


PROGRAMS = {
    "streaming loader": lambda paths, out: StreamingDataLoader([str(p) for p in paths], batch_size=1),
    "append": lambda paths, out: merge_npz_files(*paths, out),
    "merge script": lambda paths, out: merge_datasets(paths, out, verbose=False),
    "minimal loop": lambda paths, out: loop._combine_npz_files(paths, out),
    "blended script": lambda paths, out: merge_blended([str(p) for p in paths], str(out)),
    "merge data files": lambda paths, out: merge_data_files([str(p) for p in paths], str(out)),
}


@pytest.mark.parametrize("program", PROGRAMS)
@pytest.mark.parametrize("versions", [(4, 2), (2, 4), (None, 4)])
def test_programs_that_join_files_refuse_a_mix(tmp_path, program, versions):
    paths = [training_file(tmp_path, v, f"{i}.npz") for i, v in enumerate(versions)]
    with pytest.raises(ValueError, match=MIX):
        PROGRAMS[program](paths, tmp_path / "out.npz")
    assert not (tmp_path / "out.npz").exists()


@pytest.mark.parametrize("program", ["append", "merge script", "minimal loop"])
@pytest.mark.parametrize("version", [2, 4])
def test_joined_files_keep_their_version(tmp_path, program, version):
    paths = [training_file(tmp_path, version, f"{i}.npz") for i in range(2)]
    PROGRAMS[program](paths, tmp_path / "out.npz")
    with np.load(tmp_path / "out.npz", allow_pickle=True) as joined:
        assert (len(joined["features"]), int(joined["feature_version"])) == (4, version)


def test_the_combiner_reports_a_mix(tmp_path):
    paths = [training_file(tmp_path, 4, "square8_3p_a.npz"), training_file(tmp_path, 2, "square8_3p_b.npz")]
    result = combine_npz_files(paths, tmp_path / "out.npz", NPZCombinerConfig(require_matching_encoder=False))
    assert not result.success and MIX in result.error


@pytest.mark.parametrize("program", [
    PolicyDataset,
    GraphPolicyDataset,
    HybridPolicyDataset,
    lambda path: ReanalysisEngine.reanalyze_npz(SimpleNamespace(), path),
    lambda path: merge_blended([path], path + ".out.npz"),
    lambda path: merge_data_files([path], path + ".out.npz"),
    lambda path: create_prioritized_dataset(path, np.ones(2), path + ".out.npz"),
], ids=["cnn policy", "gnn policy", "hybrid", "reanalysis", "blended", "merge data files", "priorities"])
def test_programs_that_lose_the_version_refuse_version_4(tmp_path, program):
    with pytest.raises(ValueError, match=MIX):
        program(str(training_file(tmp_path, 4)))


def checkpoint(folder, version):
    path = folder / f"network_{version}.pth"
    config = {} if version is None else {"feature_version": version}
    weights = {VERSION_IN_WEIGHTS: torch.tensor(4.0)} if version == 4 else {}
    torch.save({"model_state_dict": weights, "_versioning_metadata": {"config": config}}, path)
    return path


@pytest.mark.parametrize("training, weights, refused", [(4, 2, True), (2, 4, True), (4, None, True), (4, 4, False), (2, 1, False)])
def test_training_refuses_start_weights_of_the_other_kind(tmp_path, training, weights, refused):
    path = str(checkpoint(tmp_path, weights))
    if refused:
        with pytest.raises(ValueError, match=MIX):
            _refuse_weights_of_other_version(path, training)
    else:
        _refuse_weights_of_other_version(path, training)


class FakeNetwork(torch.nn.Module):
    def __init__(self, **_):
        super().__init__()


@pytest.mark.parametrize("architecture", ["v3", "v4"])
@pytest.mark.parametrize("trained, used", [(None, 2), (1, 2), (2, 2), (3, 2), (4, 4)])
def test_hex_networks_get_the_inputs_they_learned(monkeypatch, tmp_path, architecture, trained, used):
    """Before version 4 these two loaders always used version 2. That stays."""
    monkeypatch.setattr(hex_architectures, f"HexNeuralNet_{architecture}", FakeNetwork)
    ai = NeuralNetAI.__new__(NeuralNetAI)
    ai.config = SimpleNamespace(nn_model_id=str(checkpoint(tmp_path, trained)), allow_fresh_weights=False)
    ai._base_dir, ai.device, ai.model = str(tmp_path), "cpu", None
    getattr(ai, f"_init_{architecture}_model")(BoardType.HEX8)
    assert (ai.feature_version, ai._hex_encoder.feature_version, ai.inputs_feature_version) == (used,) * 3
    ai._extract_features(create_initial_state(BoardType.HEX8, num_players=3))


def small_network(version=None):
    network = RingRiftCNN_v2(
        board_size=8, in_channels=14, global_features=20, history_length=3, num_players=3,
        num_res_blocks=1, num_filters=8)
    if version is not None:
        set_network_feature_version(network, version)
    return network


@pytest.mark.parametrize("trained, used", [(None, 2), (2, 2), (4, 4)])
def test_v5_heavy_networks_get_the_inputs_they_learned(monkeypatch, tmp_path, trained, used):
    network = FakeNetwork()
    network.conv1 = SimpleNamespace(weight=np.zeros((1, 40, 1, 1)), in_channels=40)
    monkeypatch.setattr(v5_heavy, "create_v5_heavy_model", lambda **_kwargs: network)
    ai = NeuralNetAI(1, AIConfig(difficulty=5))
    ai.config = SimpleNamespace(nn_model_id=str(checkpoint(tmp_path, trained)), allow_fresh_weights=False)
    ai._base_dir, ai.device = str(tmp_path), "cpu"
    ai._init_v5_heavy_model(BoardType.HEX8, 3)
    assert (ai.feature_version, ai.inputs_feature_version) == (used, used)


@pytest.fixture(scope="module")
def square_networks(tmp_path_factory):
    folder, network = tmp_path_factory.mktemp("networks"), small_network()
    paths = {}
    for version in (None, 2, 4):
        if version is not None:
            set_network_feature_version(network, version)  # As training does; saving records it
        paths[version] = folder / f"network_{version}.pth"
        save_model_checkpoint(network, str(paths[version]))
    return paths


@pytest.fixture(scope="module")
def epoch_networks(tmp_path_factory):
    """Networks saved the way training saves each epoch: in the background, without the full record."""
    folder, saver, network = tmp_path_factory.mktemp("epochs"), AsyncCheckpointer(), small_network()
    paths = {}
    for version in (2, 4):
        set_network_feature_version(network, version)
        paths[version] = folder / f"epoch_{version}.pth"
        saver.save_async(network, torch.optim.SGD(network.parameters(), lr=0.1), 1, 0.5, str(paths[version]))
    saver.shutdown()
    return paths


@pytest.mark.parametrize("version", [2, 4])
def test_saving_without_the_full_record_keeps_version_4(monkeypatch, tmp_path, version):
    monkeypatch.setattr(checkpointing, "check_disk_space", lambda **_kwargs: True)  # Not what is tested here
    network = torch.nn.Linear(2, 2)
    set_network_feature_version(network, version)
    path = tmp_path / "network.pth"
    save_checkpoint(
        network, torch.optim.SGD(network.parameters(), lr=0.1), 1, 0.5, str(path), use_versioning=False)
    saved = torch.load(path, weights_only=False)["model_state_dict"]
    assert weights_feature_version(saved) == (4 if version == 4 else None)


def test_networks_saved_each_epoch_record_version_4(monkeypatch, epoch_networks):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    older = torch.load(epoch_networks[2], weights_only=False)["model_state_dict"]
    assert set(older) == set(small_network().state_dict())  # As before
    _refuse_weights_of_other_version(str(epoch_networks[4]), 4)  # Training can go on from it
    with pytest.raises(ValueError, match=MIX):
        _refuse_weights_of_other_version(str(epoch_networks[4]), 2)
    assert get_encoder_for_model(epoch_networks[4], BoardType.SQUARE8).feature_version == 4
    loaded = UnifiedModelLoader().load(epoch_networks[4], BoardType.SQUARE8, 3)
    assert loaded.config.feature_version == 4
    ai = load(epoch_networks[4])
    ai._ensure_model_initialized(BoardType.SQUARE8, 3)
    assert ai.inputs_feature_version == 4


def test_a_program_that_does_not_know_the_version_cannot_load_the_weights():
    with pytest.raises(RuntimeError, match=VERSION_IN_WEIGHTS):
        small_network(2).load_state_dict(small_network(4).state_dict())
    with pytest.raises(RuntimeError, match=VERSION_IN_WEIGHTS):
        small_network(4).load_state_dict(small_network(2).state_dict())
    network = small_network(4)
    set_network_feature_version(network, 3)
    small_network().load_state_dict(network.state_dict())


@pytest.mark.parametrize("version", [None, 2, 4])
@pytest.mark.parametrize("form", [
    lambda network: network,
    lambda network: {"state_dict": network.state_dict()},
    lambda network: {"model_state_dict": network.state_dict()},
    lambda network: {f"module.{name}": value for name, value in network.state_dict().items()},
], ids=["network", "state_dict", "model_state_dict", "several cards"])
def test_a_network_handed_over_in_memory_keeps_version_4(monkeypatch, form, version):
    """Training rates its network this way while it runs."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    player = create_neural_ai(1, BoardType.SQUARE8, model_getter=lambda: form(small_network(version)), num_players=3)
    player.neural_net._ensure_model_initialized(BoardType.SQUARE8, 3)
    assert (player.neural_net.inputs_feature_version == 4) == (version == 4)
    state = create_initial_state(BoardType.SQUARE8, num_players=3)
    player.neural_net._extract_features(state)
    player.neural_net.feature_version = 2 if version == 4 else 4  # A program changes the version afterwards
    with pytest.raises(ValueError, match=MIX):
        player.neural_net._extract_features(state)


def test_a_network_in_memory_is_refused_if_another_version_is_asked_for(monkeypatch):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    config = AIConfig(difficulty=5, nn_state_dict=small_network(4).state_dict(), feature_version=2)
    with pytest.raises(ValueError, match=MIX):
        NeuralNetAI(1, config, board_type=BoardType.SQUARE8)._ensure_model_initialized(BoardType.SQUARE8, 3)


def hex_network(version):
    network = HexNeuralNet_v3(board_size=9, num_players=3, num_res_blocks=1, num_filters=16)
    set_network_feature_version(network, version)
    return network


@pytest.mark.parametrize("asked", [None, 4])
def test_a_hex_network_in_memory_gets_the_inputs_of_version_4(monkeypatch, asked):
    """Its weights say so, also when nobody passes the version on."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    config = AIConfig(difficulty=5, nn_state_dict=hex_network(4).state_dict(), feature_version=asked)
    ai = NeuralNetAI(1, config, board_type=BoardType.HEX8)
    ai._ensure_model_initialized(BoardType.HEX8, 3)
    assert ai.inputs_feature_version == ai.feature_version == 4
    state = create_initial_state(BoardType.HEX8, num_players=3)
    expected = get_encoder_for_board_type(BoardType.HEX8, "v3", 4).encode_state(state)
    for found, part in zip(ai._extract_features(state), expected, strict=True):
        np.testing.assert_array_equal(found, part)


@pytest.mark.parametrize("recorded, asked, reason", [
    (4, 2, MIX), (2, 4, MIX), (2, None, "needs its feature version"), (None, None, "needs its feature version")])
def test_a_hex_network_in_memory_is_refused_without_its_own_version(monkeypatch, recorded, asked, reason):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    config = AIConfig(difficulty=5, nn_state_dict=hex_network(recorded).state_dict(), feature_version=asked)
    with pytest.raises(ValueError, match=reason):
        NeuralNetAI(1, config, board_type=BoardType.HEX8)._ensure_model_initialized(BoardType.HEX8, 3)


@pytest.mark.parametrize("load_weights", [
    lambda path, network: load_weights_only(path, network),
    lambda path, network: load_initial_weights(network, path),
    lambda path, network: load_training_checkpoint(path, network, strict=False),
], ids=["weights only", "initial weights", "training checkpoint"])
@pytest.mark.parametrize("saved, loading, refused", [(4, 2, True), (2, 4, True), (4, 4, False), (2, 2, False)])
def test_loading_only_the_matching_weights_refuses_a_mix(epoch_networks, load_weights, saved, loading, refused):
    network = small_network(loading)
    if refused:
        with pytest.raises(ValueError, match=MIX):
            load_weights(str(epoch_networks[saved]), network)
    else:
        load_weights(str(epoch_networks[saved]), network)


def averager(paths):
    averaged = CheckpointAverager(num_checkpoints=len(paths))
    for path in paths:
        averaged.add_checkpoint(torch.load(path, weights_only=False)["model_state_dict"])
    return averaged.get_averaged_state_dict()


@pytest.mark.parametrize("average", [averager, average_checkpoints, average_weights])
def test_averaging_keeps_version_4_and_refuses_a_mix(epoch_networks, average):
    old, new = str(epoch_networks[2]), str(epoch_networks[4])
    assert weights_feature_version(average([new] * 3)) == 4
    assert weights_feature_version(average([old] * 2)) is None
    many = average_weights([new] * 12)  # Gives 3.9999995
    network = small_network(4)
    network.load_state_dict(many)
    assert weights_feature_version(network.state_dict()) == 4
    for mix in ([old, new], [new, old]):
        with pytest.raises(ValueError, match=MIX):
            average(mix)


@pytest.mark.parametrize("version", [2, 4])
def test_programs_that_rewrite_a_network_keep_version_4(monkeypatch, tmp_path, epoch_networks, version):
    source = tmp_path / "source.pth"
    source.write_bytes(epoch_networks[version].read_bytes())
    transfer_model_players(str(source), str(tmp_path / "players.pth"), "square8", 4, source_players=3)
    monkeypatch.setattr("app.ai.neural_net.model_factory.create_model_for_board", lambda **_kwargs: small_network())
    architecture = _partial_architecture_transfer(source, "v2", "square8_3p", "square8", 3)
    migrated = migrate_checkpoint(
        source, tmp_path / "migrated.pth", "RingRiftCNN_v2", None, ModelVersionManager())
    assert migrated.success, migrated
    three, two = ConfigSpec("square8", 3, 8, 7000), ConfigSpec("square8", 2, 8, 7000)
    weights, info = load_and_adapt_model(source, three, two)
    torch.save(create_transfer_checkpoint(weights, source, three, two, info), tmp_path / "learning.pth")
    for path in (tmp_path / "players.pth", architecture, tmp_path / "migrated.pth", tmp_path / "learning.pth"):
        contract = legacy_nn._inspect_runtime_checkpoint_contract(path)
        assert contract.get("feature_version") == (4 if version == 4 else None), path


@pytest.mark.parametrize("version", [2, 4])
def test_a_verified_transfer_to_more_players_keeps_version_4(tmp_path, version):
    network = RingRiftCNN_v4(
        board_size=8, in_channels=14, global_features=20, history_length=3, num_players=3,
        num_res_blocks=1, num_filters=32)
    set_network_feature_version(network, version)
    save_model_checkpoint(network, str(tmp_path / "source.pth"))
    transfer_model_players(str(tmp_path / "source.pth"), str(tmp_path / "players.pth"), "square8", 4, source_players=3)
    contract = legacy_nn._inspect_runtime_checkpoint_contract(tmp_path / "players.pth")
    assert contract == {**contract, "num_players": 4, "feature_version": version}


SIZE = {"num_res_blocks": 1, "num_filters": 8, "num_players": 3, "multi_player": True}
CREATORS = {
    "training": lambda version: create_training_model(
        config=TrainConfig(history_length=3), model_version="v2", model_type="cnn", board_size=8, policy_size=7000,
        num_players=3, encoding_channels=14, hex_radius=0, hex_num_players=3, use_hex_model=False, use_hex_v3=False,
        use_hex_v4=False, use_hex_v5=False, use_hex_v5_large=False, detected_num_heuristics=None, effective_blocks=1,
        effective_filters=8, multi_player=True, dropout=0.0, config_feature_version=version,
        RingRiftCNN_v2=RingRiftCNN_v2),
    "model factory": lambda version: model_factory.create_model(model_factory.ModelConfig(
        board_type=BoardType.SQUARE8, board_size=8, in_channels=14, policy_size=7000, feature_version=version, **SIZE)),
    "initializer": lambda version: ModelInitializer(
        ModelConfig(BoardType.SQUARE8, feature_version=version, **SIZE), torch.device("cpu")).create_model().model,
    "train_model_init": lambda version: train_model_init.create_model(train_model_init.ModelInitConfig(
        board_size=8, policy_size=7000, model_version="v2", model_type="cnn", dropout=0.0, history_length=3,
        board_type="square8", feature_version=version, **SIZE)).model,
    "player": lambda version: fresh_player_network(version),
}


def fresh_player_network(version):
    legacy_nn.clear_model_cache()
    config = AIConfig(difficulty=5, allow_fresh_weights=True, nn_model_id="no such network", feature_version=version)
    ai = NeuralNetAI(1, config, board_type=BoardType.SQUARE8)
    ai._ensure_model_initialized(BoardType.SQUARE8, 3)
    return ai.model


@pytest.mark.parametrize("creator", CREATORS)
@pytest.mark.parametrize("version", [2, 4])
def test_new_networks_carry_version_4_in_their_weights(monkeypatch, creator, version):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    network = CREATORS[creator](version)
    assert network.feature_version == version
    assert weights_feature_version(network.state_dict()) == (4 if version == 4 else None)


@pytest.mark.parametrize("value", [2.0, 4.5, float("nan")])
def test_an_unusable_version_in_the_weights_is_refused(value):
    with pytest.raises(ValueError):
        weights_feature_version({VERSION_IN_WEIGHTS: torch.tensor(value)})


def load(path, **config):
    legacy_nn.clear_model_cache()
    return NeuralNetAI(1, AIConfig(difficulty=5, nn_model_id=str(path), **config), board_type=BoardType.SQUARE8)


@pytest.mark.parametrize("trained, used", [(None, 1), (2, 2), (4, 4)])
def test_a_square_network_brings_its_version(monkeypatch, square_networks, trained, used):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    ai = load(square_networks[trained])
    state = create_initial_state(BoardType.SQUARE8, num_players=3)
    ai._ensure_model_initialized(BoardType.SQUARE8, 3)
    assert ai.inputs_feature_version == used
    ai._extract_features(state)
    ai.feature_version = 2 if trained == 4 else 4  # A program changes the version afterwards
    with pytest.raises(ValueError, match=MIX):
        ai._extract_features(state)


@pytest.mark.parametrize("trained, asked", [(None, 4), (2, 4), (4, 2)])
def test_a_network_of_another_version_than_asked_for_does_not_load(monkeypatch, square_networks, trained, asked):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    with pytest.raises(ValueError, match=MIX):
        load(square_networks[trained], feature_version=asked)._ensure_model_initialized(BoardType.SQUARE8, 3)


def test_generated_files_never_get_the_wrong_label(tmp_path):
    network = SimpleNamespace(inputs_feature_version=4, _extract_features=lambda state: "inputs")
    assert generate_data._labelled_inputs(network, None, 4) == "inputs"
    with pytest.raises(ValueError, match=MIX):
        generate_data._labelled_inputs(network, None, 2)
    with pytest.raises(ValueError, match=MIX):  # Before the first game, not when saving
        generate_data.generate_dataset(
            num_games=1, output_file=str(training_file(tmp_path, 2)), board_type=BoardType.SQUARE8, feature_version=4)


def test_no_default_uses_version_4():
    import inspect

    from app.training.encoding import get_encoder_for_board_type
    from scripts import export_replay_dataset, jsonl_to_npz

    defaults = [TrainConfig().feature_version, AIConfig(difficulty=5).feature_version or 1, loop.FEATURE_VERSION] + [
        inspect.signature(f).parameters["feature_version"].default for f in (
            get_encoder_for_board_type, generate_data.generate_dataset, generate_data.generate_dataset_gpu_parallel,
            export_replay_dataset.build_encoder, jsonl_to_npz.build_encoder)]
    assert max(defaults) < 4


def start_training(monkeypatch, tmp_path, paths, version, **options):
    """train_model up to the point where it would load weights or read samples. Nothing is trained."""
    import app.training.train as trainer

    def reached(*_, **__):
        raise AssertionError("training went on")

    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    monkeypatch.setattr("app.training.checkpointing.load_weights_only", reached)
    monkeypatch.setattr("app.training.model_factory.safe_load_checkpoint", reached)
    monkeypatch.setattr("app.training.model_factory.load_checkpoint", reached)
    monkeypatch.setattr("app.training.data_pipeline.StreamingDataLoader", reached)
    # Not looked at here: the age of the games, and that there are at least 100 samples
    monkeypatch.setattr(trainer, "run_pre_training_validation", lambda *_, **__: None)
    monkeypatch.setattr(trainer, "validate_training_data", lambda *_: None)
    if not options.get("use_streaming"):
        monkeypatch.setattr(trainer, "prepare_training_data_pipeline", reached)
    config = TrainConfig(board_type=BoardType.SQUARE8, feature_version=version, epochs_per_iter=1, batch_size=1)
    trainer.train_model(
        config, paths, str(options.pop("save_path", tmp_path / "new.pth")), num_players=3, **options)


def test_training_compares_every_file_with_its_version(monkeypatch, tmp_path):
    paths = [str(training_file(tmp_path, v, f"{i}.npz")) for i, v in enumerate((4, 4, 2))]
    with pytest.raises(ValueError, match=MIX):
        start_training(monkeypatch, tmp_path, paths, 4)


@pytest.mark.parametrize("version", [2, 4])
def test_training_compares_every_file_in_a_folder(monkeypatch, tmp_path, version):
    """The first file fits, the second doesn't."""
    training_file(tmp_path, version, "a.npz")
    training_file(tmp_path, 6 - version, "b.npz")
    with pytest.raises(ValueError, match=MIX):
        start_training(monkeypatch, tmp_path, "", version, use_streaming=True, data_dir=str(tmp_path))


@pytest.mark.parametrize("option", ["init_weights_path", "resume_path", "save_path"])
def test_training_does_not_load_weights_of_the_other_kind(monkeypatch, tmp_path, square_networks, option):
    with pytest.raises(ValueError, match=MIX):
        start_training(
            monkeypatch, tmp_path, str(training_file(tmp_path, 4)), 4, **{option: str(square_networks[2])})


@pytest.mark.parametrize("trained, used", [(None, 2), (2, 2), (4, 4)])
def test_encoders_chosen_from_a_loaded_network(trained, used):
    from app.ai.neural_net import architecture_registry

    network = RingRiftCNN_v2(board_size=8, in_channels=14, history_length=3, num_res_blocks=1, num_filters=8)
    if trained:
        set_network_feature_version(network, trained)
    assert architecture_registry.get_encoder_for_model(network).feature_version == used


def test_parallel_generation_refuses_version_4(monkeypatch):
    monkeypatch.setattr("sys.argv", ["generate_data", "--parallel", "--feature-version", "4"])
    with pytest.raises(ValueError, match="can't be used with feature version 4"):
        generate_data.main()


def test_an_unreadable_file_is_left_to_the_program_that_reads_it(tmp_path):
    (tmp_path / "empty.npz").write_bytes(b"")
    (tmp_path / "broken.npz").write_bytes(b"PK broken")
    refuse_mixed_files([tmp_path / "empty.npz", tmp_path / "broken.npz", tmp_path / "missing.npz"], 4)


def write_hdf5(path, version):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as data:
        data["features"] = np.zeros((1, 2))
        data["feature_version"] = version


@pytest.mark.parametrize("name", ["rows.h5", "rows.H5", "rows.HDF5", "rows.data"])
def test_hdf5_files_are_recognised_under_any_name(tmp_path, name):
    write_hdf5(tmp_path / name, 4)
    with pytest.raises(ValueError, match=MIX):
        refuse_mixed_files([tmp_path / name], 2)
    refuse_mixed_files([tmp_path / name], 4)


@pytest.mark.parametrize("version", [np.array(4, dtype=object), np.array([4, 2]), np.array([]), 4.5, "4", True])
def test_a_readable_file_with_an_unusable_version_is_refused(tmp_path, version):
    np.savez(tmp_path / "rows.npz", features=np.zeros((1, 2)), feature_version=version)
    for asked in (None, 2, 4):
        with pytest.raises(ValueError, match="recorded feature version"):
            refuse_mixed_files([tmp_path / "rows.npz"], asked)


def test_an_hdf5_file_with_two_versions_is_refused(tmp_path):
    write_hdf5(tmp_path / "rows.h5", [4, 2])
    with pytest.raises(ValueError, match="recorded feature version"):
        refuse_mixed_files([tmp_path / "rows.h5"], 4)


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_a_file_that_records_the_version_twice_is_refused(tmp_path):
    path = tmp_path / "rows.npz"
    np.savez(path, features=np.zeros((1, 2)), feature_version=2)
    np.save(tmp_path / "four.npy", np.asarray(4))
    with zipfile.ZipFile(path, "a") as archive:
        archive.write(tmp_path / "four.npy", "feature_version.npy")
    with pytest.raises(ValueError, match="more than one feature version"):
        refuse_mixed_files([path], 2)


def test_a_damaged_version_field_is_refused(tmp_path):
    path = tmp_path / "rows.npz"
    np.savez(path, features=np.zeros((1, 2)), feature_version=np.asarray(4))
    with zipfile.ZipFile(path) as archive:
        start = archive.getinfo("feature_version.npy").header_offset
    content = bytearray(path.read_bytes())
    content[content.index(b"NUMPY", start) + 125] ^= 255  # In the number, so its checksum no longer fits
    path.write_bytes(bytes(content))
    with pytest.raises(ValueError, match="recorded feature version"):
        refuse_mixed_files([path], 4)


def test_a_single_array_counts_as_older(tmp_path):
    np.save(tmp_path / "rows.npy", np.zeros((1, 2)))
    refuse_mixed_files([tmp_path / "rows.npy"], 2)
    with pytest.raises(ValueError, match=MIX):
        refuse_mixed_files([tmp_path / "rows.npy"], 4)


@pytest.mark.parametrize("name", ["four.h5", "four.HDF5", "four.data"])
@pytest.mark.parametrize("version_4_first", [True, False])
def test_the_merge_program_looks_at_the_content_not_the_name(tmp_path, name, version_4_first):
    from scripts.merge_training_datasets import merge_datasets

    paths = [tmp_path / name, tmp_path / "two.npz"]
    for path, version in zip(paths, (4, 2), strict=True):
        with open(path, "wb") as stream:  # savez would add .npz to a name
            np.savez(stream, features=np.zeros((1, 2)), feature_version=version)
    if not version_4_first:
        paths.reverse()
    with pytest.raises(ValueError, match=MIX):
        merge_datasets(paths, tmp_path / "out.npz")
    assert not (tmp_path / "out.npz").exists()


def test_the_merge_program_refuses_an_unusable_version(tmp_path):
    from scripts.merge_training_datasets import merge_datasets

    good, bad = tmp_path / "good.npz", tmp_path / "bad.npz"
    np.savez(good, features=np.zeros((1, 2)), feature_version=2)
    np.savez(bad, features=np.zeros((1, 2)), feature_version=np.array(4, dtype=object))
    with pytest.raises(ValueError, match="recorded feature version"):
        merge_datasets([str(good), str(bad)], str(tmp_path / "out.npz"))
    assert not (tmp_path / "out.npz").exists()


def test_the_combiner_stops_at_an_unusable_version(tmp_path):
    good, bad = tmp_path / "good.npz", tmp_path / "bad.npz"
    np.savez(good, features=np.zeros((1, 2)), feature_version=2)
    np.savez(bad, features=np.zeros((1, 2)), feature_version=np.array(4, dtype=object))
    result = combine_npz_files([good, bad], tmp_path / "out.npz", NPZCombinerConfig(require_matching_encoder=False))
    assert not result.success
    assert "recorded feature version" in result.error
