"""A checkpoint on disk or an attached model cannot certify a failed search."""

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.ai.canonical_move_encoding import get_encoder_for_board
from app.ai.inference_evidence import record_cnn_forward
from app.ai.serving_checkpoint import checkpoint_digest
from app.ai.tensor_gumbel_tree import GPUGumbelMCTS, GPUGumbelMCTSConfig
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


class _Network:
    def __init__(self, path, error):
        self.loaded_checkpoint_path = path
        if error != "unattested":
            self.loaded_checkpoint_sha256 = "a" * 64 if error == "stale" else checkpoint_digest(path)
        self.error = error

    def evaluate_batch(self, states, **kwargs):
        if self.error in {"root", "leaf"}:
            raise RuntimeError("injected inference failure")
        value = float("nan") if self.error == "nonfinite" else 0.2
        size = 1 if self.error == "narrow" else get_encoder_for_board(BoardType.HEX8).policy_size
        policy = np.zeros((len(states), size))
        policy[:, 0] = 1.0
        record_cnn_forward(len(states))
        return [value] * len(states), policy

    def encode_move(self, move, board):
        return 0


class _AI:
    def __init__(self, path, fault):
        self.player_number = 1
        self.config = AIConfig(difficulty=10, turn_guard="full")
        self.neural_net = _Network(path, fault)
        self.tree = GPUGumbelMCTS(GPUGumbelMCTSConfig(device="cpu", eval_mode="nn"))
        self.tree.heuristic_fn = lambda _: 0.0

    def get_valid_moves(self, state):
        return GameEngine.get_valid_moves(state, 1)

    def select_move(self, state):
        legal = GameEngine.get_valid_moves(state, 1)
        if self.neural_net.error == "leaf":
            self.tree._values_root_view([state], self.neural_net, 1)
        else:
            self.tree._evaluate_position(state, self.neural_net, legal)
        if self.neural_net.error == "illegal_count":
            return legal[0].model_copy(update={"placement_count": 0})
        return legal[0]

    def evaluate_position(self, state):
        return 0.0


@pytest.fixture
def probe(monkeypatch, tmp_path):
    path = tmp_path / "canonical_hex8_2p.pth"
    path.write_bytes(b"test-only mock checkpoint")
    monkeypatch.setattr(main, "serving_path", lambda *args: path)
    monkeypatch.setattr(main, "_should_cache_ai", lambda *args: False)
    choice = SimpleNamespace(fault=None)
    monkeypatch.setattr(
        main, "_create_ai_instance", lambda *args, **kwargs: _AI(path, choice.fault)
    )
    state = create_initial_state(BoardType.HEX8, 2)
    client = TestClient(main.app)
    payload = {
        "game_state": state.model_dump(mode="json", by_alias=True),
        "player_number": 1,
        "difficulty": 10,
    }

    def play():
        return client.post("/ai/move", json=payload)

    def ready():
        response = client.get(
            "/internal/ladder/health",
            params={
                "board_type": "hex8",
                "num_players": 2,
                "difficulty": 10,
            },
        )
        return response.json()["tiers"][0]["availability"]

    return choice, path, ready, play


@pytest.mark.parametrize("fault", ["leaf", "root", "nonfinite"])
def test_fallback_inside_tensor_tree_is_visible_to_probe_and_host(probe, fault):
    choice, _, ready, play = probe
    choice.fault = fault
    response = play()
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["fallback_reason"] == "neural_inference_failed"
    assert "X-RingRift-Model-Checkpoint" not in response.headers
    assert data["use_neural_net"] is False
    assert data["model_id"] is None and data["nn_checkpoint"] is None
    assert data.get("model_sha256") is None
    assert ready() == "load_failed"


def test_single_slot_policy_cannot_claim_a_healthy_hex8_model(probe):
    choice, _, ready, play = probe
    choice.fault = "narrow"
    data = play().json()
    assert data["fallback_reason"] == "policy_shape_mismatch"
    assert data["use_neural_net"] is False
    assert data["model_id"] is None and data.get("model_sha256") is None
    assert ready() == "load_failed"


def test_healthy_network_reports_the_verified_digest(probe):
    _, path, ready, play = probe
    assert ready() == "available"
    response = play()
    assert response.headers["X-RingRift-Model-Checkpoint"] == path.name
    data = response.json()
    assert data["fallback_reason"] is None
    assert data["model_sha256"] == checkpoint_digest(path)
    assert data["model_id"] == path.name
    assert data["cnn_forward_passes"] == data["cnn_positions"] == 1


def test_readiness_validates_every_part_of_an_opening_move(probe):
    choice, _, ready, _ = probe
    choice.fault = "illegal_count"
    assert ready() == "load_failed"


@pytest.mark.parametrize("contents", ["0" * 64, "", "bad-hash", "é", "0" * 64 + "\n" + "a" * 64])
def test_invalid_checksum_refuses_loading_even_before_search(probe, monkeypatch, contents):
    _, path, ready, play = probe
    path.with_suffix(".pth.sha256").write_text(contents)
    monkeypatch.setattr(main, "_create_ai_instance", lambda *a, **kw: pytest.fail("loaded suspect bytes"))
    assert ready() == "checksum_mismatch"
    response = play()
    assert response.status_code == 503
    assert response.json()["detail"] == "checkpoint_checksum_mismatch"


def test_changed_sidecar_overrides_cached_readiness_and_checks_real_path(probe):
    _, path, ready, play = probe
    real = path.rename(path.with_name("real.pth"))
    path.symlink_to(real)
    digest = checkpoint_digest(path)
    target = real.with_suffix(".pth.sha256")
    target.write_text(f"{digest}  {real.name}\n")
    assert ready() == "available"
    assert play().json()["model_sha256"] == digest
    target.write_text("f" * 64)
    assert ready() == "checksum_mismatch"
    assert play().status_code == 503
    target.write_text(digest)
    assert ready() == "available"
    path.with_suffix(".pth.sha256").write_text("a" * 64)
    assert ready() == "checksum_mismatch"


def test_checksum_changed_during_search_suppresses_result(probe, monkeypatch):
    _, path, _, play = probe
    orig = _AI.select_move

    def select(ai, state):
        path.with_suffix(".pth.sha256").write_text("a" * 64)
        return orig(ai, state)

    monkeypatch.setattr(_AI, "select_move", select)
    response = play()
    assert response.status_code == 503
    assert response.json()["detail"] == "checkpoint_checksum_mismatch"


@pytest.mark.parametrize("fault", ["stale", "unattested"])
def test_disk_hash_cannot_certify_another_module(probe, fault):
    choice, _, ready, play = probe
    choice.fault = fault
    assert ready() == "load_failed"
    response = play()
    assert response.status_code == 503
    assert response.json()["detail"] == "unexpected_checkpoint"


@pytest.mark.parametrize("fault", ["illegal_count", "wrong_actor", "missing"])
def test_live_move_rejects_malformed_selections_even_with_verified_weights(probe, monkeypatch, fault):
    choice, _, _, play = probe
    choice.fault = fault
    if fault == "wrong_actor":
        monkeypatch.setattr(_AI, "select_move", lambda _, state: GameEngine.get_valid_moves(
            state, 1
        )[0].model_copy(update={"player": 2}))
    if fault == "missing":
        monkeypatch.setattr(_AI, "select_move", lambda *_: None)
    response = play()
    assert response.status_code == 503
    assert response.json() == {"detail": "invalid_ai_move"}


@pytest.mark.parametrize("score", [float("inf"), float("nan"), "NaN", "broken", True, None, RuntimeError()])
def test_failed_optional_score_preserves_verified_move(probe, monkeypatch, score):
    _, path, _, play = probe

    def evaluate(*_):
        if isinstance(score, Exception):
            raise score
        return score

    monkeypatch.setattr(_AI, "evaluate_position", evaluate)
    response = play()
    assert response.status_code == 200
    data = response.json()
    assert data["evaluation"] is None
    assert data["model_sha256"] == checkpoint_digest(path)
    assert data["move"] is not None
    assert data["fallback_reason"] is None


@pytest.mark.parametrize("fault", [
    {"total_simulations": float("inf")}, {"total_simulations": True}, {"root_value": float("nan")},
    {"visit_counts": {"a": 10, "b": -1}}, {"visit_counts": {"a": 1, "b": float("nan")}},
    {"visit_counts": {"a": 1, "b": None}}, {"visit_counts": {"a": 1, "b": 0.5}},
    {"nodes_explored": -1}, {"search_mode": ["legacy"]},
])
def test_invalid_counters_and_nonfinite_stats_cannot_break_a_valid_move(probe, monkeypatch, fault):
    _, _, _, play = probe
    stats = {"search_depth": 3, **fault}
    monkeypatch.setattr(_AI, "get_search_stats", lambda *_: stats, raising=False)
    response = play()
    assert response.status_code == 200
    assert response.json()["search_stats_summary"] == {"search_depth": 3}
    assert response.json()["move"]


def test_exceptions_in_optional_statistics_do_not_discard_a_move(probe, monkeypatch):
    _, _, _, play = probe

    def broken(*_):
        raise RuntimeError("statistics unavailable")

    monkeypatch.setattr(_AI, "get_search_stats", broken, raising=False)
    response = play()
    assert response.status_code == 200
    assert response.json()["search_stats_summary"] is None
    assert response.json()["move"]


def test_unused_model_and_diagnostic_cannot_certify_a_neural_opening(probe, monkeypatch):
    _, _, ready, play = probe
    monkeypatch.setattr(_AI, "select_move", lambda _, state: GameEngine.get_valid_moves(state, 1)[0])
    monkeypatch.setattr(_AI, "evaluate_position", lambda ai, state: ai.neural_net.evaluate_batch([state])[0][0])
    assert ready() == "load_failed"
    reply = play().json()
    assert reply["cnn_forward_passes"] == 0
    assert reply["cnn_positions"] == 0
