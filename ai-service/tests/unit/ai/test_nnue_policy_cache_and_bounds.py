"""Tests for verified NNUE policy caching, reload clearing, and bounded LRU NNUE caches."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from app.ai import nnue, serving_checkpoint
from app.ai.minimax_ai import MinimaxAI
from app.ai.nnue_policy import RingRiftNNUEWithPolicy
from app.ai.policy_only_ai import PolicyOnlyAI
from app.models import AIConfig, BoardType
from app.utils import torch_utils

BOARD = BoardType.SQUARE8


def _save_policy(path: Path, *, bias: float = 0.25, **metadata) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = RingRiftNNUEWithPolicy(
        board_type=BOARD,
        hidden_dim=32,
        num_hidden_layers=1,
    )
    state = model.state_dict()
    state["value_head.bias"].fill_(bias)
    with path.open("wb") as stream:
        torch.save(
            {
                "model_state_dict": state,
                "hidden_dim": 32,
                "num_hidden_layers": 1,
                **metadata,
            },
            stream,
        )
    return path


def _save_value(path: Path, *, bias: float = 0.5) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = nnue.RingRiftNNUE(board_type=BOARD).state_dict()
    state["output.bias"].fill_(bias)
    with path.open("wb") as stream:
        torch.save({"model_state_dict": state}, stream)
    return path


@pytest.fixture
def isolated_nnue_caches(monkeypatch):
    monkeypatch.setattr(nnue, "_NNUE_CACHE", {})
    if hasattr(nnue, "_NNUE_POLICY_CACHE"):
        monkeypatch.setattr(nnue, "_NNUE_POLICY_CACHE", {})


def test_minimax_and_policy_only_share_cached_nnue_policy_without_reloading(
    tmp_path, monkeypatch, isolated_nnue_caches
):
    policy_path = _save_policy(tmp_path / "models" / "nnue" / "nnue_policy_square8_2p.pt")
    monkeypatch.setattr(
        nnue,
        "get_nnue_policy_model_path",
        lambda board_type, num_players=2, **kw: policy_path,
    )

    calls = 0
    real_load = torch_utils.safe_load_checkpoint

    def counting_load(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch_utils, "safe_load_checkpoint", counting_load)

    ai1 = MinimaxAI(player_number=1, config=AIConfig(difficulty=5, use_neural_net=True))
    ai1._pending_policy_init = True
    ai1._init_policy_model(BOARD, 2)

    ai2 = MinimaxAI(player_number=2, config=AIConfig(difficulty=5, use_neural_net=True))
    ai2._pending_policy_init = True
    ai2._init_policy_model(BOARD, 2)

    policy_ai = PolicyOnlyAI(
        player_number=1,
        config=AIConfig(difficulty=5, use_neural_net=False, allow_fresh_weights=True),
        board_type=BOARD,
    )
    policy_ai._load_nnue_policy(AIConfig(difficulty=5, use_neural_net=False, allow_fresh_weights=True))

    assert calls == 1
    assert ai1.use_policy_ordering is True
    assert ai2.use_policy_ordering is True
    assert ai1.optional_network_missing is None
    assert ai1.policy_model is not None
    assert ai2.policy_model is ai1.policy_model
    assert policy_ai.nnue_policy is ai1.policy_model


def test_clear_reload_model_caches_clears_policy_cache_without_moving_active_models(
    tmp_path, monkeypatch, isolated_nnue_caches
):
    policy_path = _save_policy(tmp_path / "nnue_policy_square8_2p.pt")
    calls = 0
    real_load = torch_utils.safe_load_checkpoint

    def counting_load(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch_utils, "safe_load_checkpoint", counting_load)

    first = nnue.load_nnue_policy_model(BOARD, 2, model_path=policy_path, device="cpu")
    assert first is not None
    assert len(nnue._NNUE_POLICY_CACHE) == 1

    cpu_called = False
    original_cpu = first.cpu

    def spy_cpu(*args, **kwargs):
        nonlocal cpu_called
        cpu_called = True
        return original_cpu(*args, **kwargs)

    monkeypatch.setattr(first, "cpu", spy_cpu)

    nnue.clear_reload_model_caches()

    assert len(nnue._NNUE_POLICY_CACHE) == 0
    assert cpu_called is False

    second = nnue.load_nnue_policy_model(BOARD, 2, model_path=policy_path, device="cpu")
    assert second is not None
    assert second is not first
    assert calls == 2


def test_policy_cache_respects_replacement_deletion_and_withdrawal(
    tmp_path, monkeypatch, isolated_nnue_caches
):
    policy_path = _save_policy(tmp_path / "nnue_policy_square8_2p.pt", bias=0.25)
    monkeypatch.setattr(
        nnue,
        "get_nnue_policy_model_path",
        lambda board_type, num_players=2, **kw: policy_path,
    )

    first = nnue.load_nnue_policy_model(BOARD, 2, model_path=policy_path, device="cpu")
    assert first is not None
    assert first.value_head.bias.item() == pytest.approx(0.25)

    # Same-size, same-mtime atomic replacement must refresh cache.
    before = policy_path.stat()
    replacement = _save_policy(tmp_path / "replacement.pt", bias=-0.75)
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(policy_path)
    assert policy_path.stat().st_mtime_ns == before.st_mtime_ns
    assert policy_path.stat().st_size == before.st_size

    second = nnue.load_nnue_policy_model(BOARD, 2, model_path=policy_path, device="cpu")
    assert second is not None
    assert second is not first
    assert second.value_head.bias.item() == pytest.approx(-0.75)

    # Bad .sha256 sidecar must evict cached policy and disable Minimax policy ordering.
    sidecar = policy_path.with_suffix(".pt.sha256")
    sidecar.write_text("0" * 64, encoding="utf-8")
    ai = MinimaxAI(player_number=1, config=AIConfig(difficulty=5, use_neural_net=True))
    ai._pending_policy_init = True
    ai._init_policy_model(BOARD, 2)
    assert ai.policy_model is None
    assert ai.use_policy_ordering is False
    assert ai.optional_network_missing == "nnue_policy_square8_2p.pt"
    assert len(nnue._NNUE_POLICY_CACHE) == 0

    # Valid sidecar allows load; quarantining digest evicts immediately.
    digest = serving_checkpoint.checkpoint_digest(policy_path)
    assert digest is not None
    sidecar.write_text(digest, encoding="utf-8")
    reloaded = nnue.load_nnue_policy_model(BOARD, 2, model_path=policy_path, device="cpu")
    assert reloaded is not None
    monkeypatch.setattr(serving_checkpoint, "QUARANTINED", frozenset({digest}))
    assert nnue.load_nnue_policy_model(BOARD, 2, model_path=policy_path, device="cpu") is None
    assert len(nnue._NNUE_POLICY_CACHE) == 0

    # Deleting the file evicts cached entry cleanly.
    monkeypatch.setattr(serving_checkpoint, "QUARANTINED", frozenset())
    assert nnue.load_nnue_policy_model(BOARD, 2, model_path=policy_path, device="cpu") is not None
    policy_path.unlink()
    assert nnue.load_nnue_policy_model(BOARD, 2, model_path=policy_path, device="cpu") is None
    assert len(nnue._NNUE_POLICY_CACHE) == 0


def test_policy_loader_rejects_nonfinite_mismatched_metadata_and_toctou(
    tmp_path, monkeypatch, isolated_nnue_caches
):
    bad_nan = _save_policy(tmp_path / "nan.pt", bias=float("nan"))
    assert nnue.load_nnue_policy_model(BOARD, 2, model_path=bad_nan, device="cpu") is None

    wrong_board = _save_policy(tmp_path / "wrong_board.pt", board_type="hex8")
    assert nnue.load_nnue_policy_model(BOARD, 2, model_path=wrong_board, device="cpu") is None

    wrong_seats = _save_policy(tmp_path / "wrong_seats.pt", num_players=4)
    assert nnue.load_nnue_policy_model(BOARD, 2, model_path=wrong_seats, device="cpu") is None

    toctou_path = _save_policy(tmp_path / "toctou.pt", bias=0.1)
    real_load = torch_utils.safe_load_checkpoint

    def replace_mid_load(*args, **kwargs):
        data = real_load(*args, **kwargs)
        _save_policy(toctou_path, bias=-0.9)
        return data

    monkeypatch.setattr(torch_utils, "safe_load_checkpoint", replace_mid_load)
    assert nnue.load_nnue_policy_model(BOARD, 2, model_path=toctou_path, device="cpu") is None
    assert len(nnue._NNUE_POLICY_CACHE) == 0


def test_nnue_value_and_policy_caches_enforce_lru_bounds_on_plain_dict(
    tmp_path, monkeypatch, isolated_nnue_caches
):
    monkeypatch.setenv("RINGRIFT_NNUE_CACHE_MAX_SIZE", "2")

    # Value cache LRU test with plain dict.
    val_paths = {
        f"m{i}": _save_value(tmp_path / f"val_{i}.pt", bias=float(i))
        for i in (1, 2, 3)
    }
    monkeypatch.setattr(
        nnue,
        "get_nnue_model_path",
        lambda board_type, num_players=2, model_id=None, **kw: val_paths[model_id],
    )

    m1 = nnue.load_nnue_model(BOARD, 2, model_id="m1", device="cpu", allow_fresh=False)
    m2 = nnue.load_nnue_model(BOARD, 2, model_id="m2", device="cpu", allow_fresh=False)
    assert m1 is not None and m2 is not None
    # Touch m1 so m2 becomes least-recently-used.
    assert nnue.load_nnue_model(BOARD, 2, model_id="m1", device="cpu", allow_fresh=False) is m1
    m3 = nnue.load_nnue_model(BOARD, 2, model_id="m3", device="cpu", allow_fresh=False)
    assert m3 is not None

    assert len(nnue._NNUE_CACHE) == 2
    assert (BOARD.value, 2, "m1", "cpu") in nnue._NNUE_CACHE
    assert (BOARD.value, 2, "m3", "cpu") in nnue._NNUE_CACHE
    assert (BOARD.value, 2, "m2", "cpu") not in nnue._NNUE_CACHE

    # Policy cache LRU test with plain dict.
    p1 = _save_policy(tmp_path / "p1.pt", bias=0.1)
    p2 = _save_policy(tmp_path / "p2.pt", bias=0.2)
    p3 = _save_policy(tmp_path / "p3.pt", bias=0.3)

    pm1 = nnue.load_nnue_policy_model(BOARD, 2, model_path=p1, device="cpu")
    pm2 = nnue.load_nnue_policy_model(BOARD, 2, model_path=p2, device="cpu")
    assert pm1 is not None and pm2 is not None
    # Touch p1 so p2 becomes least-recently-used.
    assert nnue.load_nnue_policy_model(BOARD, 2, model_path=p1, device="cpu") is pm1
    pm3 = nnue.load_nnue_policy_model(BOARD, 2, model_path=p3, device="cpu")
    assert pm3 is not None

    assert len(nnue._NNUE_POLICY_CACHE) == 2
    assert (BOARD.value, 2, str(p1), "cpu") in nnue._NNUE_POLICY_CACHE
    assert (BOARD.value, 2, str(p3), "cpu") in nnue._NNUE_POLICY_CACHE
    assert (BOARD.value, 2, str(p2), "cpu") not in nnue._NNUE_POLICY_CACHE

    # Invalid / non-positive RINGRIFT_NNUE_CACHE_MAX_SIZE must fall back safely.
    for bad in ("0", "-3", "not-an-int"):
        monkeypatch.setenv("RINGRIFT_NNUE_CACHE_MAX_SIZE", bad)
        assert nnue._get_nnue_cache_max_size() == nnue._DEFAULT_NNUE_CACHE_MAX_SIZE


def test_load_nnue_policy_model_respects_force_cpu_inference(
    tmp_path, monkeypatch, isolated_nnue_caches
):
    policy_path = _save_policy(tmp_path / "cpu_only.pt")
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    targets: list[str] = []

    def observe_transfer(model, target):
        targets.append(torch.device(target).type)
        return model

    monkeypatch.setattr(RingRiftNNUEWithPolicy, "to", observe_transfer)
    loaded = nnue.load_nnue_policy_model(BOARD, 2, model_path=policy_path, device="cuda:0")
    assert loaded is not None
    assert targets == ["cpu"]


def test_reload_models_endpoint_clears_nnue_policy_cache(
    tmp_path, monkeypatch, isolated_nnue_caches
):
    from fastapi.testclient import TestClient

    from app import main as app_main

    policy_path = _save_policy(tmp_path / "reload_policy.pt")
    loaded = nnue.load_nnue_policy_model(BOARD, 2, model_path=policy_path, device="cpu")
    assert loaded is not None
    assert len(nnue._NNUE_POLICY_CACHE) == 1

    monkeypatch.setattr(app_main, "ADMIN_API_KEY", "test-reload-key")
    client = TestClient(app_main.app)
    response = client.post(
        "/ai/reload_models",
        headers={"X-Admin-Key": "test-reload-key"},
    )

    assert response.status_code == 200
    assert len(nnue._NNUE_POLICY_CACHE) == 0
