"""A player whose network fails its checksum stops instead of playing without it.

The live service checks a level's network before building the player. These
tests also hold what it answers, so that stricter players do not change it.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from app import main
from app.ai.descent_ai import DescentAI
from app.ai.mcts_ai import MCTSAI
from app.ai.neural_net import NeuralNetAI
from app.ai.neural_net.constants import get_policy_size_for_board
from app.ai.neural_net.hex_architectures import HexNeuralNet_v2
from app.ai.serving_checkpoint import checkpoint_digest
from app.ai.unified_loader import UnifiedModelLoader
from app.models import AIConfig, AIType, BoardType
from app.training.initial_state import create_initial_state
from app.training.model_versioning import ChecksumMismatchError, save_model_checkpoint
from app.utils import torch_utils
from app.utils.torch_utils import ModelCorruptionError, write_checksum_file

WRONG = "0" * 64 + "  canonical_hex8_2p.pth\n"


@pytest.fixture
def network(tmp_path, monkeypatch) -> Path:
    """A small hex8 network with a correct checksum file."""
    monkeypatch.delenv("RINGRIFT_REQUIRE_NEURAL_NET", raising=False)
    monkeypatch.delenv("RINGRIFT_DISABLE_NEURAL_NET", raising=False)
    monkeypatch.setattr(torch_utils, "_WARNED_NO_CHECKSUM", set())
    torch.manual_seed(0)
    model = HexNeuralNet_v2(
        in_channels=40, global_features=20, num_res_blocks=1, num_filters=16,
        board_size=9, hex_radius=4, policy_size=get_policy_size_for_board(BoardType.HEX8),
        num_players=2,
    )
    path = tmp_path / "models" / "canonical_hex8_2p.pth"
    path.parent.mkdir()
    save_model_checkpoint(model, str(path), board_type=BoardType.HEX8, num_players=2)
    write_checksum_file(path)
    # Look network names up in the temporary models folder.
    monkeypatch.setattr(
        NeuralNetAI, "_base_dir", property(lambda _: str(tmp_path), lambda *_: None), raising=False
    )
    return path


def _sidecar(path: Path) -> Path:
    return Path(f"{path}.sha256")


def _best(network: Path) -> Path:
    link = network.with_name("ringrift_best_hex8_2p.pth")
    if not link.is_symlink():
        link.symlink_to(network.name)
    return link


NAMES = ["canonical path", "link path", "ringrift_best name"]


def _named(network: Path, name: str) -> str:
    """The ways a player can be told which network to use."""
    return {
        "canonical path": str(network), "link path": str(_best(network)),
        "ringrift_best name": _best(network).stem,
    }[name]


def _play(player: type, path: Path | str, **config):
    ai = player(1, AIConfig(
        difficulty=6, think_time=50, rng_seed=1, use_neural_net=True, nn_model_id=str(path),
        board_type="hex8", num_players=2, **config,
    ))
    assert ai.select_move(create_initial_state(BoardType.HEX8, 2)) is not None
    return ai


@pytest.mark.parametrize("player", [MCTSAI, DescentAI])
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("fresh", [False, True])
def test_a_wrong_checksum_stops_a_directly_built_player(network, player, name, fresh) -> None:
    _sidecar(network).write_text(WRONG)
    path = _named(network, name)
    with pytest.raises(ModelCorruptionError):
        _play(player, path, allow_fresh_weights=fresh)


@pytest.mark.parametrize("player", [MCTSAI, DescentAI])
def test_a_link_with_its_own_correct_checksum_still_answers_for_its_target(network, player) -> None:
    link = _best(network)
    write_checksum_file(link)
    _sidecar(network).write_text(WRONG)
    with pytest.raises(ModelCorruptionError):
        _play(player, link.stem)


def test_a_wrong_checksum_inside_the_file_stops_mcts_too(network) -> None:
    saved = torch.load(network, weights_only=False)
    saved["_versioning_metadata"]["checksum"] = "0" * 64
    torch.save(saved, network)
    write_checksum_file(network)
    with pytest.raises(ChecksumMismatchError):
        _play(MCTSAI, network)


@pytest.mark.parametrize("player", [MCTSAI, DescentAI])
@pytest.mark.parametrize("name", NAMES)
def test_a_correct_checksum_plays_with_the_network(network, player, name) -> None:
    ai = _play(player, _named(network, name))
    assert ai.neural_net.loaded_checkpoint_sha256 == checkpoint_digest(network)


@pytest.mark.parametrize("name", NAMES)
def test_a_network_without_a_checksum_plays_and_warns_once(network, name, caplog) -> None:
    _sidecar(network).unlink()
    path = _named(network, name)
    with caplog.at_level(logging.WARNING):
        for player in (MCTSAI, DescentAI):
            assert _play(player, path).neural_net.loaded_checkpoint_sha256 == checkpoint_digest(network)
    assert sum("No checksum file" in r.getMessage() for r in caplog.records) == 1


def test_mcts_still_plays_without_a_missing_network(tmp_path) -> None:
    assert _play(MCTSAI, tmp_path / "missing.pth").neural_net is None


def test_the_shared_loader_checks_the_file_a_link_points_to(network) -> None:
    _sidecar(network).write_text(WRONG)
    with pytest.raises(ModelCorruptionError):
        UnifiedModelLoader(device="cpu").load(
            _best(network), board_type=BoardType.HEX8, num_players=2, allow_fresh=False
        )


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("ai_type", [AIType.MCTS, AIType.DESCENT])
def test_scripts_that_build_players_as_the_service_does_stop(network, linked, ai_type) -> None:
    """Gauntlets and self-play import this function; only live requests may go on without a network."""
    _sidecar(network).write_text(WRONG)
    config = AIConfig(difficulty=9, use_neural_net=True, nn_model_id=str(_best(network) if linked else network))
    with pytest.raises(ModelCorruptionError):
        player = main._create_ai_instance(ai_type, 1, config, board_type=BoardType.HEX8)
        player.select_move(create_initial_state(BoardType.HEX8, 2))  # Descent loads it here


@pytest.fixture
def ask(network, monkeypatch):
    """Ask the live service for a move whose network is the given file."""
    monkeypatch.setattr(main, "_should_cache_ai", lambda *_: False)
    build = main._create_ai_instance

    def move(path: Path, ai_type: AIType | None = None):
        monkeypatch.setattr(main, "serving_path", lambda *_: path)
        # A request that names its own AI type gets a network by name, unchecked.
        network = {"nn_model_id": path.stem} if ai_type else {}
        monkeypatch.setattr(main, "_create_ai_instance", lambda kind, player, config, **kw: build(
            kind, player, config.model_copy(update={"think_time": 50, **network}), **kw
        ))
        body = {
            "game_state": create_initial_state(BoardType.HEX8, 2).model_dump(mode="json", by_alias=True),
            "player_number": 1, "difficulty": 10, "seed": 1,
        }
        return TestClient(main.app).post("/ai/move", json=body | ({"ai_type": ai_type.value} if ai_type else {}))

    return move


@pytest.mark.parametrize("linked", [False, True])
def test_live_level_refuses_a_wrong_checksum(network, ask, linked) -> None:
    _sidecar(network).write_text(WRONG)
    reply = ask(_best(network) if linked else network)
    assert (reply.status_code, reply.json()["detail"]) == (503, "checkpoint_checksum_mismatch")


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("ai_type", [None, AIType.MCTS])
def test_live_service_plays_with_a_correct_checksum(network, ask, linked, ai_type) -> None:
    reply = ask(_best(network) if linked else network, ai_type)
    assert reply.status_code == 200, reply.text
    assert reply.json()["use_neural_net"] is True
    assert reply.json()["model_sha256"] == checkpoint_digest(network)
    assert reply.json()["fallback_reason"] is None


def test_live_request_naming_mcts_still_gets_a_move_and_the_reason(network, ask) -> None:
    _sidecar(network).write_text(WRONG)
    reply = ask(network, AIType.MCTS)
    assert reply.status_code == 200, reply.text
    assert reply.json()["move"] is not None
    assert reply.json()["use_neural_net"] is False
    assert reply.json()["fallback_reason"] == "requested_neural_net_unavailable"


@pytest.mark.parametrize("ai_type", [AIType.MCTS, AIType.DESCENT, AIType.GUMBEL_MCTS])
def test_live_request_naming_an_ai_type_refuses_a_link_to_a_wrong_file(network, ask, ai_type) -> None:
    _sidecar(network).write_text(WRONG)
    reply = ask(_best(network), ai_type)
    assert (reply.status_code, reply.json()["detail"]) == (503, "checkpoint_checksum_mismatch")
