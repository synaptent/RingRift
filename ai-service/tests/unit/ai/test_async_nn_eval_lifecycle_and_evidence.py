"""Regression tests for AsyncNeuralBatcher lifecycle cleanup and search-evidence propagation.

Covers live AI service paths (DescentAI, MCTSAI, release_player, /ai/move,
verify_checkpoint) across both CPU ThreadPoolExecutor.submit() and the CUDA /
RINGRIFT_NN_EVAL_QUEUE=1 _GlobalNNMicroBatcher worker thread.
"""

from __future__ import annotations

import gc
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app import main
from app.ai import async_nn_eval
from app.ai.async_nn_eval import AsyncNeuralBatcher
from app.ai.descent_ai import DescentAI
from app.ai.finished_trees import release_player
from app.ai.inference_evidence import observe_search, record_cnn_forward, record_fallback
from app.ai.neural_net.constants import get_policy_size_for_board
from app.ai.neural_net.hex_architectures import HexNeuralNet_v2
from app.ai.serving_checkpoint import checkpoint_digest
from app.config.ladder_config import get_effective_ladder_config
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, Move
from app.training.initial_state import create_initial_state
from app.training.model_versioning import save_model_checkpoint
from app.utils import torch_utils
from app.utils.torch_utils import write_checksum_file


def _dummy_state(tag: int, board_type: BoardType = BoardType.SQUARE8, board_size: int = 8) -> Any:
    board = type("Board", (), {"type": board_type, "size": board_size})()
    return type("State", (), {"board": board, "tag": tag})()


class _FakeNet:
    def __init__(
        self,
        *,
        device: str = "cpu",
        model: object | None = None,
        record_failure: str | None = None,
        raise_after_failure: bool = False,
    ) -> None:
        self.device = device
        self.model = model if model is not None else object()
        self.history_length = 0
        self.game_history: dict[str, Any] = {}
        self._record_failure = record_failure
        self._raise_after_failure = raise_after_failure
        self.call_sizes: list[int] = []

    def _ensure_model_initialized(self, _board_type: BoardType) -> None:
        return None

    def evaluate_batch(self, states: list[Any], value_head: int | None = None):
        _ = value_head
        self.call_sizes.append(len(states))
        if self._record_failure is not None:
            record_fallback(self._record_failure)
            if self._raise_after_failure:
                raise RuntimeError("simulated eval failure")
        else:
            record_cnn_forward(len(states))
        values = [float(getattr(s, "tag", 0.25)) for s in states]
        policies = np.zeros((len(states), 4), dtype=np.float32)
        return values, policies


@pytest.fixture
def clean_global_batcher(monkeypatch: pytest.MonkeyPatch):
    """Isolate _GLOBAL_BATCHER state for tests that enable the microbatcher."""
    with async_nn_eval._GLOBAL_BATCHER_LOCK:
        orig_batcher = async_nn_eval._GLOBAL_BATCHER
        orig_refs = async_nn_eval._GLOBAL_BATCHER_REFS
        async_nn_eval._GLOBAL_BATCHER = None
        async_nn_eval._GLOBAL_BATCHER_REFS = 0
    try:
        yield
    finally:
        with async_nn_eval._GLOBAL_BATCHER_LOCK:
            if async_nn_eval._GLOBAL_BATCHER is not None:
                async_nn_eval._GLOBAL_BATCHER.shutdown()
            async_nn_eval._GLOBAL_BATCHER = orig_batcher
            async_nn_eval._GLOBAL_BATCHER_REFS = orig_refs
    monkeypatch.undo()


def test_cpu_submit_propagates_search_evidence_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU ThreadPoolExecutor.submit() must preserve observe_search() counters and failure reason."""
    monkeypatch.setenv("RINGRIFT_NN_EVAL_QUEUE", "0")
    net = _FakeNet(device="cpu")
    batcher = AsyncNeuralBatcher(net)  # type: ignore[arg-type]
    try:
        with observe_search() as evidence:
            values, _ = batcher.submit([_dummy_state(1), _dummy_state(2)]).result(timeout=2.0)
        assert values == [1.0, 2.0]
        assert evidence.cnn_forward_passes == 1
        assert evidence.cnn_positions == 2
        assert evidence.failure is None
    finally:
        batcher.shutdown()

    failing_net = _FakeNet(device="cpu", record_failure="neural_inference_failed")
    failing_batcher = AsyncNeuralBatcher(failing_net)  # type: ignore[arg-type]
    try:
        with observe_search() as fail_evidence:
            failing_batcher.submit([_dummy_state(1)]).result(timeout=2.0)
        assert fail_evidence.failure == "neural_inference_failed"
    finally:
        failing_batcher.shutdown()


def test_microbatcher_propagates_per_request_positions_and_failure_in_coalesced_batch(
    monkeypatch: pytest.MonkeyPatch,
    clean_global_batcher,
) -> None:
    """Coalesced microbatch requests must each receive their own position count and any failure."""
    monkeypatch.setenv("RINGRIFT_NN_EVAL_QUEUE", "1")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_BATCH_TIMEOUT_MS", "50")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_MAX_BATCH", "256")

    shared_model = object()
    nn1 = _FakeNet(device="cuda", model=shared_model)
    nn2 = _FakeNet(device="cuda", model=shared_model)
    b1 = AsyncNeuralBatcher(nn1)  # type: ignore[arg-type]
    b2 = AsyncNeuralBatcher(nn2)  # type: ignore[arg-type]
    try:
        with observe_search() as ev1:
            fut1 = b1.submit([_dummy_state(1), _dummy_state(2)])
        with observe_search() as ev2:
            fut2 = b2.submit([_dummy_state(3), _dummy_state(4), _dummy_state(5)])

        vals1, _ = fut1.result(timeout=2.0)
        vals2, _ = fut2.result(timeout=2.0)

        assert vals1 == [1.0, 2.0]
        assert vals2 == [3.0, 4.0, 5.0]
        # Both requests coalesced into one 5-state batch, but each request only gets its own slice count.
        assert nn1.call_sizes == [5]
        assert (ev1.cnn_forward_passes, ev1.cnn_positions, ev1.failure) == (1, 2, None)
        assert (ev2.cnn_forward_passes, ev2.cnn_positions, ev2.failure) == (1, 3, None)
    finally:
        b1.shutdown()
        b2.shutdown()

    # Failure recorded before raising must also propagate to the caller's SearchEvidence.
    err_nn = _FakeNet(
        device="cuda",
        record_failure="neural_inference_failed",
        raise_after_failure=True,
    )
    b_err = AsyncNeuralBatcher(err_nn)  # type: ignore[arg-type]
    try:
        with observe_search() as ev_err, pytest.raises(RuntimeError, match="simulated eval failure"):
            b_err.evaluate([_dummy_state(1)])
        assert ev_err.failure == "neural_inference_failed"
    finally:
        b_err.shutdown()


def test_shutdown_is_idempotent_under_concurrency_and_finalizer_releases_refs(
    monkeypatch: pytest.MonkeyPatch,
    clean_global_batcher,
) -> None:
    """Concurrent shutdown() decrements global refcount once; GC finalizer also releases unclosed batchers."""
    monkeypatch.setenv("RINGRIFT_NN_EVAL_QUEUE", "1")

    keeper = AsyncNeuralBatcher(_FakeNet(device="cuda"))  # type: ignore[arg-type]
    target = AsyncNeuralBatcher(_FakeNet(device="cuda"))  # type: ignore[arg-type]
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 2

    barrier = threading.Barrier(4)
    threads = [
        threading.Thread(target=lambda: (barrier.wait(), target.shutdown()))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)

    # Four concurrent shutdowns on `target` must decrement refcount exactly once (2 -> 1).
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 1
    assert async_nn_eval._GLOBAL_BATCHER is not None

    # Unclosed batcher must still release its refcount on GC via weakref.finalize.
    def _create_and_drop() -> None:
        temp = AsyncNeuralBatcher(_FakeNet(device="cuda"))  # type: ignore[arg-type]
        assert async_nn_eval._GLOBAL_BATCHER_REFS == 2
        del temp

    _create_and_drop()
    gc.collect()
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 1

    keeper.shutdown()
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 0
    assert async_nn_eval._GLOBAL_BATCHER is None


def test_release_player_shuts_down_nn_batcher_and_still_cleans_trees(
    monkeypatch: pytest.MonkeyPatch,
    clean_global_batcher,
) -> None:
    """release_player() must shut down player.nn_batcher immediately and remain resilient to shutdown errors."""
    monkeypatch.setenv("RINGRIFT_NN_EVAL_QUEUE", "1")

    class _FakePlayer:
        def __init__(self) -> None:
            self.nn_batcher = AsyncNeuralBatcher(_FakeNet(device="cuda"))  # type: ignore[arg-type]

    player = _FakePlayer()
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 1

    release_player(player)
    assert player.nn_batcher is None
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 0
    assert async_nn_eval._GLOBAL_BATCHER is None

    # If nn_batcher.shutdown() raises, tree cleanup must still run.
    cleaned: list[tuple[list[Any], list[Any]]] = []

    class _BrokenBatcher:
        def shutdown(self) -> None:
            raise RuntimeError("boom")

    class _TreeNode:
        def __init__(self) -> None:
            self.children: list[Any] = []
            self.parent = None

    root = _TreeNode()
    broken_player = type("BrokenPlayer", (), {"nn_batcher": _BrokenBatcher(), "last_root": root})()
    monkeypatch.setattr("app.ai.finished_trees.tree_cleaner.add", lambda roots, keep: cleaned.append((roots, keep)))
    release_player(broken_player)
    assert broken_player.nn_batcher is None
    assert cleaned and root in cleaned[0][0]


def test_descent_fallback_paths_shut_down_nn_batcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clean_global_batcher,
) -> None:
    """DescentAI fallback paths must shut down self.nn_batcher instead of leaking global batcher refs."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_QUEUE", "1")
    monkeypatch.delenv("RINGRIFT_REQUIRE_NEURAL_NET", raising=False)
    monkeypatch.delenv("RINGRIFT_DISABLE_NEURAL_NET", raising=False)
    state = create_initial_state(BoardType.HEX8, 2, rules="standard")
    missing = str(tmp_path / "missing_descent_model.pth")

    def _make_descent() -> DescentAI:
        return DescentAI(
            1,
            AIConfig(
                difficulty=6,
                think_time=40,
                rng_seed=1,
                use_neural_net=True,
                nn_model_id=missing,
                board_type="hex8",
                num_players=2,
            ),
        )

    # 1. _warm_network path (via select_move)
    ai1 = _make_descent()
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 1
    assert ai1.select_move(state) is not None
    assert ai1.nn_batcher is None
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 0

    # 2. evaluate_position path
    ai2 = _make_descent()
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 1
    ai2.evaluate_position(state)
    assert ai2.nn_batcher is None
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 0

    # 3. _batch_evaluate_positions path
    ai3 = _make_descent()
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 1
    ai3._batch_evaluate_positions([state])
    assert ai3.nn_batcher is None
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 0


def test_live_service_cached_move_and_verify_checkpoint_with_microbatcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clean_global_batcher,
) -> None:
    """Live /ai/move cached hit reports real cnn_forward_passes under microbatcher and cache clear releases refs."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_QUEUE", "1")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_BATCH_TIMEOUT_MS", "2")
    monkeypatch.delenv("RINGRIFT_REQUIRE_NEURAL_NET", raising=False)
    monkeypatch.delenv("RINGRIFT_DISABLE_NEURAL_NET", raising=False)
    monkeypatch.setattr(torch_utils, "_WARNED_NO_CHECKSUM", set())

    torch.manual_seed(0)
    model = HexNeuralNet_v2(
        in_channels=40,
        global_features=20,
        num_res_blocks=1,
        num_filters=16,
        board_size=9,
        hex_radius=4,
        policy_size=get_policy_size_for_board(BoardType.HEX8),
        num_players=2,
    )
    mpath = tmp_path / "models" / "canonical_hex8_2p.pth"
    mpath.parent.mkdir()
    save_model_checkpoint(model, str(mpath), board_type=BoardType.HEX8, num_players=2)
    write_checksum_file(mpath)
    digest = checkpoint_digest(mpath)
    assert digest is not None

    orig_get_tier = main.get_ladder_tier_config
    monkeypatch.setattr(
        main,
        "get_ladder_tier_config",
        lambda d, b, n: replace(
            orig_get_tier(d, b, n),
            think_time_ms=min(orig_get_tier(d, b, n).think_time_ms, 250),
        ),
    )
    monkeypatch.setattr(main, "serving_path", lambda *_: mpath)
    monkeypatch.setattr(main, "PROBE_THINK_MS", 250)
    main._probe_cache.clear()
    main.ai_instances.clear()

    # 1. verify_checkpoint must pass AND release the global microbatcher refcount back to 0.
    tier = get_effective_ladder_config(6, BoardType.HEX8, 2)
    assert main.verify_checkpoint(mpath, digest, tier) is True
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 0
    assert async_nn_eval._GLOBAL_BATCHER is None

    # 2. Live /ai/move cold + cached Move 2 must report cnn_forward_passes > 0 on Move 2 too!
    with TestClient(main.app) as client:
        st1 = create_initial_state(BoardType.HEX8, 2)
        st1.id = "microbatch-live-evidence"
        r1 = client.post(
            "/ai/move",
            json={
                "game_state": st1.model_dump(mode="json", by_alias=True),
                "player_number": 1,
                "difficulty": 6,
                "seed": 7,
            },
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["use_neural_net"] is True
        assert (d1["cnn_forward_passes"] or 0) > 0

        st2 = GameEngine.apply_move(st1, Move.model_validate(d1["move"]))
        r2 = client.post(
            "/ai/move",
            json={
                "game_state": st2.model_dump(mode="json", by_alias=True),
                "player_number": 1,
                "difficulty": 6,
                "seed": 7,
            },
        )
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["use_neural_net"] is True
        assert (d2["cnn_forward_passes"] or 0) > 0
        assert (d2["cnn_positions"] or 0) > 0

    # Lifespan shutdown clears AI cache via release_player(), releasing global batcher refs cleanly to 0.
    assert async_nn_eval._GLOBAL_BATCHER_REFS == 0
    assert async_nn_eval._GLOBAL_BATCHER is None


def test_microbatcher_coalesced_chunks_from_same_search_count_forward_once(
    monkeypatch: pytest.MonkeyPatch,
    clean_global_batcher,
) -> None:
    """Two chunks from one search in one physical batch credit cnn_forward_passes once, not twice."""
    monkeypatch.setenv("RINGRIFT_NN_EVAL_QUEUE", "1")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_MAX_BATCH", "64")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_BATCH_TIMEOUT_MS", "25")

    calls: list[int] = []

    class _CoalescedNet(_FakeNet):
        def evaluate_batch(self, game_states, value_head=None, **kwargs):
            calls.append(len(game_states))
            return super().evaluate_batch(game_states, value_head=value_head, **kwargs)

    net = _CoalescedNet(device="cuda")
    batcher = AsyncNeuralBatcher(net)  # type: ignore[arg-type]
    state = create_initial_state(BoardType.HEX8, 2)
    try:
        with observe_search() as ev_a:
            f_a1 = batcher.submit([state] * 32)
            f_a2 = batcher.submit([state])
            with observe_search() as ev_b:
                f_b = batcher.submit([state] * 2)
                vals_b, _ = f_b.result(timeout=2.0)
            vals_a1, _ = f_a1.result(timeout=2.0)
            vals_a2, _ = f_a2.result(timeout=2.0)

        assert calls == [35]
        assert len(vals_a1) == 32 and len(vals_a2) == 1 and len(vals_b) == 2
        assert ev_a.cnn_forward_passes == 1
        assert ev_a.cnn_positions == 33
        assert ev_b.cnn_forward_passes == 1
        assert ev_b.cnn_positions == 2
    finally:
        batcher.shutdown()


def test_microbatcher_coalesced_chunks_with_recorded_failure_count_forward_once(
    monkeypatch: pytest.MonkeyPatch,
    clean_global_batcher,
) -> None:
    """Recorded fallback after a coalesced forward attributes failure to each search and counts forward once."""
    monkeypatch.setenv("RINGRIFT_NN_EVAL_QUEUE", "1")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_MAX_BATCH", "64")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_BATCH_TIMEOUT_MS", "25")

    class _FallbackAfterForwardNet(_FakeNet):
        def evaluate_batch(self, game_states, value_head=None, **kwargs):
            vals, pols = super().evaluate_batch(game_states, value_head=value_head, **kwargs)
            record_fallback("gpu_oom")
            return vals, pols

    net = _FallbackAfterForwardNet(device="cuda")
    batcher = AsyncNeuralBatcher(net)  # type: ignore[arg-type]
    state = create_initial_state(BoardType.HEX8, 2)
    try:
        with observe_search() as ev_a:
            f_a1 = batcher.submit([state] * 32)
            f_a2 = batcher.submit([state])
            with observe_search() as ev_b:
                f_b = batcher.submit([state] * 2)
                f_b.result(timeout=2.0)
            f_a1.result(timeout=2.0)
            f_a2.result(timeout=2.0)

        assert ev_a.cnn_forward_passes == 1
        assert ev_a.cnn_positions == 33
        assert ev_a.failure == "gpu_oom"
        assert ev_b.cnn_forward_passes == 1
        assert ev_b.cnn_positions == 2
        assert ev_b.failure == "gpu_oom"
    finally:
        batcher.shutdown()


def test_microbatcher_malformed_policy_slice_does_not_kill_worker_or_strand_next_request(
    monkeypatch: pytest.MonkeyPatch,
    clean_global_batcher,
) -> None:
    """Slicing errors on malformed policy containers must fail callers cleanly and keep the worker alive."""
    monkeypatch.setenv("RINGRIFT_NN_EVAL_QUEUE", "1")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_MAX_BATCH", "64")
    monkeypatch.setenv("RINGRIFT_NN_EVAL_BATCH_TIMEOUT_MS", "20")

    class _UnsliceablePolicies:
        def __init__(self, n: int) -> None:
            self._n = n

        def __len__(self) -> int:
            return self._n

        def __getitem__(self, item):
            raise TypeError("malformed policy container cannot be sliced")

    class _FlakySliceNet(_FakeNet):
        def __init__(self) -> None:
            super().__init__(device="cuda")
            self.calls = 0

        def evaluate_batch(self, game_states, value_head=None, **kwargs):
            self.calls += 1
            vals, pols = super().evaluate_batch(game_states, value_head=value_head, **kwargs)
            if self.calls == 1:
                return vals, _UnsliceablePolicies(len(game_states))
            return vals, pols

    net = _FlakySliceNet()
    batcher = AsyncNeuralBatcher(net)  # type: ignore[arg-type]
    state = create_initial_state(BoardType.HEX8, 2)
    try:
        f1 = batcher.submit([state] * 2)
        f2 = batcher.submit([state])
        f3 = batcher.submit([state])
        for fut in (f1, f2, f3):
            with pytest.raises(TypeError, match="cannot be sliced"):
                fut.result(timeout=1.0)

        # Worker must remain alive and serve the next valid request cleanly.
        with observe_search() as ev_next:
            vals, pols = batcher.submit([state] * 2).result(timeout=1.0)
        assert len(vals) == 2 and len(pols) == 2
        assert ev_next.cnn_forward_passes == 1
        assert ev_next.cnn_positions == 2
    finally:
        batcher.shutdown()
