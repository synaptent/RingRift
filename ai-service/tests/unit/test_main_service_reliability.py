"""Regression tests for live AI service reliability fixes in app/main.py."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import Response
from fastapi.testclient import TestClient

from app import main as app_main
from app.ai.move_capacity import MoveCapacity
from app.config.ladder_config import LadderTierConfig
from app.game_engine import GameEngine
from app.models import AIType, BoardType
from app.training.initial_state import create_initial_state


def _square8_state():
    state = create_initial_state(BoardType.SQUARE8, 2)
    state.id = str(uuid4())
    return state


@pytest.mark.asyncio
async def test_evaluate_position_offloads_to_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /ai/evaluate must not execute HeuristicAI synchronously on the asyncio event loop."""
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []

    class RecordingHeuristicAI:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def evaluate_position(self, _state) -> float:
            seen_tids.append(threading.get_ident())
            return 1.25

        def get_evaluation_breakdown(self, _state) -> dict[str, float]:
            seen_tids.append(threading.get_ident())
            return {"total": 1.25}

    monkeypatch.setattr(app_main, "HeuristicAI", RecordingHeuristicAI)
    req = app_main.EvaluationRequest(game_state=_square8_state(), player_number=1)
    resp = await app_main.evaluate_position(req)

    assert resp.score == pytest.approx(1.25)
    assert resp.breakdown == {"total": 1.25}
    assert len(seen_tids) == 2
    assert all(tid != loop_tid for tid in seen_tids)


@pytest.mark.asyncio
async def test_evaluate_position_multi_offloads_to_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /ai/evaluate_position must offload per-player heuristic work off the event loop."""
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []

    class RecordingHeuristicAI:
        def __init__(self, player_number: int, *_args, **_kwargs) -> None:
            self.player_number = player_number

        def get_evaluation_breakdown(self, _state) -> dict[str, float]:
            seen_tids.append(threading.get_ident())
            return {"total": float(self.player_number), "territory": 0.0, "eliminated_rings": 0.0}

        def evaluate_position(self, _state) -> float:
            return float(self.player_number)

    monkeypatch.setattr(app_main, "HeuristicAI", RecordingHeuristicAI)
    req = app_main.PositionEvaluationRequest(game_state=_square8_state())
    resp = await app_main.evaluate_position_multi(req)

    assert set(resp.per_player.keys()) == {1, 2}
    assert len(seen_tids) == 2
    assert all(tid != loop_tid for tid in seen_tids)


@pytest.mark.asyncio
async def test_rules_evaluate_move_offloads_to_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /rules/evaluate_move must offload rules validation and apply_move off the event loop."""
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []
    state = _square8_state()
    legal_move = GameEngine.get_valid_moves(state, 1)[0]

    orig_validate = app_main.DefaultRulesEngine.validate_move

    def _recording_validate(self, s, m):
        seen_tids.append(threading.get_ident())
        return orig_validate(self, s, m)

    monkeypatch.setattr(app_main.DefaultRulesEngine, "validate_move", _recording_validate)
    req = app_main.RulesEvalRequest(game_state=state, move=legal_move)
    resp = await app_main.evaluate_move(req)

    assert resp.valid is True
    assert resp.next_state is not None
    assert len(seen_tids) == 1
    assert seen_tids[0] != loop_tid


def test_put_cached_ai_enforces_max_size_without_off_by_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inserting into a full AI cache must keep len(ai_instances) <= AI_INSTANCE_CACHE_MAX."""
    released: list[object] = []
    ai1 = SimpleNamespace(tag="ai1")
    ai2 = SimpleNamespace(tag="ai2")
    ai3 = SimpleNamespace(tag="ai3")

    monkeypatch.setattr(app_main, "ai_instances", {})
    monkeypatch.setattr(app_main, "AI_INSTANCE_CACHE_MAX", 2)
    monkeypatch.setattr(app_main._move_capacity, "is_active", lambda _seat: False)
    monkeypatch.setattr(app_main, "release_player", released.append)
    # Identical timestamps verify the newly inserted entry is never evicted.
    monkeypatch.setattr(app_main.time, "time", lambda: 1000.0)

    app_main._put_cached_ai("k1", ai1, ("g1", 1))
    app_main._put_cached_ai("k2", ai2, ("g2", 1))
    app_main._put_cached_ai("k3", ai3, ("g3", 1))

    assert len(app_main.ai_instances) == 2
    assert "k3" in app_main.ai_instances
    assert len(released) == 1
    assert released[0] in (ai1, ai2)


def test_put_cached_ai_overwrite_releases_only_inactive_previous_ai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overwriting a cached key must release the replaced AI when its seat is idle."""
    released: list[object] = []
    old_idle = SimpleNamespace(tag="old_idle")
    new_idle = SimpleNamespace(tag="new_idle")
    old_active = SimpleNamespace(tag="old_active")
    new_active = SimpleNamespace(tag="new_active")

    monkeypatch.setattr(app_main, "ai_instances", {})
    monkeypatch.setattr(app_main, "AI_INSTANCE_CACHE_MAX", 4)
    monkeypatch.setattr(
        app_main._move_capacity,
        "is_active",
        lambda seat: seat == ("g-active", 1),
    )
    monkeypatch.setattr(app_main, "release_player", released.append)

    app_main._put_cached_ai("k-idle", old_idle, ("g-idle", 1))
    app_main._put_cached_ai("k-idle", new_idle, ("g-idle", 1))
    app_main._put_cached_ai("k-active", old_active, ("g-active", 1))
    app_main._put_cached_ai("k-active", new_active, ("g-active", 1))

    assert released == [old_idle]
    assert app_main.ai_instances["k-idle"].ai is new_idle
    assert app_main.ai_instances["k-active"].ai is new_active


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "eval_behavior",
    [
        lambda _s: float("nan"),
        lambda _s: float("inf"),
        lambda _s: (_ for _ in ()).throw(RuntimeError("eval boom")),
    ],
)
async def test_whole_turn_move_isolates_non_finite_and_failing_evaluation(
    monkeypatch: pytest.MonkeyPatch, eval_behavior
) -> None:
    """Non-finite or failing diagnostic evaluation must not crash or drop a valid whole-turn move."""
    state = _square8_state()
    legal_move = GameEngine.get_valid_moves(state, 1)[0]

    fake_ai = SimpleNamespace(
        rng=MagicMock(),
        thoughts=[{"rated": False}],
        covered_move=lambda _s: legal_move,
        evaluate_position=eval_behavior,
    )
    tier = LadderTierConfig(
        difficulty=5,
        board_type=BoardType.SQUARE8,
        num_players=2,
        ai_type=AIType.HEURISTIC,
        model_id=None,
        heuristic_profile_id="v1-heuristic-5",
        randomness=0.0,
        think_time_ms=1000,
        use_neural_net=False,
        whole_turn_ms=500,
    )

    monkeypatch.setattr(app_main, "ai_instances", {})
    with (
        patch("app.ai.bot_program.takes_turn", return_value=True),
        patch("app.ai.bot_program.level_player", return_value=fake_ai),
    ):
        cap = MoveCapacity(2)
        slot = cap.reserve(state.id, 1)
        try:
            req = app_main.MoveRequest(game_state=state, player_number=1, difficulty=5)
            resp = await app_main._whole_turn_move(req, Response(), slot, tier, seed=42)
        finally:
            slot.close()

    assert resp is not None
    assert resp.move is not None
    assert resp.evaluation is None


def test_startup_trained_profiles_loader_handles_oserror_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Directory or unreadable RINGRIFT_TRAINED_HEURISTIC_PROFILES must not crash startup."""
    monkeypatch.setenv("RINGRIFT_TRAINED_HEURISTIC_PROFILES", str(tmp_path))
    loaded = app_main._load_startup_trained_profiles()
    assert loaded == {}


@pytest.mark.asyncio
async def test_model_freshness_rejects_directory_named_as_model_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """GET /ai/model_freshness must not treat a directory named canonical_*.pth as a model file."""
    fake_main = tmp_path / "app" / "main.py"
    fake_main.parent.mkdir(parents=True)
    fake_main.write_text("", encoding="utf-8")
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "canonical_hex8_2p.pth").mkdir()

    monkeypatch.setattr(app_main, "__file__", str(fake_main))
    result = await app_main.ai_model_freshness(stale_threshold_hours=72.0)

    assert result["models"]["hex8_2p"] == {"error": "not_found"}
    assert result["stale_count"] == result["total_configs"]


@pytest.mark.parametrize("mode", ["batch", "tensor"])
def test_select_batch_groups_mixed_board_and_player_counts_in_input_order(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """POST /ai/moves_batch must search each (board_type, num_players) group with its own MCTS and return moves in input order."""
    hex8_2p_a = create_initial_state(BoardType.HEX8, 2)
    hex8_2p_a.id = str(uuid4())
    sq8_3p = create_initial_state(BoardType.SQUARE8, 3)
    sq8_3p.id = str(uuid4())
    hex8_2p_b = create_initial_state(BoardType.HEX8, 2)
    hex8_2p_b.id = str(uuid4())
    states = [hex8_2p_a, sq8_3p, hex8_2p_b]

    seen_groups: list[tuple[BoardType, int, int]] = []

    class RecordingMCTS:
        def __init__(self, board_type: BoardType, num_players: int, batch_size: int) -> None:
            self.board_type = board_type
            self.num_players = num_players
            self.batch_size = batch_size
            self.device = "cpu"

        def _pick(self, group_states):
            assert all(
                s.board.type == self.board_type and len(s.players) == self.num_players
                for s in group_states
            )
            return [GameEngine.get_valid_moves(s, s.current_player)[0] for s in group_states]

        def search_batch(self, group_states, _nn):
            return self._pick(group_states), []

        def select_moves_batch(self, group_states):
            return self._pick(group_states)

    def fake_create_mcts(*, board_type, num_players, batch_size, **_kwargs):
        seen_groups.append((board_type, num_players, batch_size))
        return RecordingMCTS(board_type, num_players, batch_size)

    monkeypatch.setattr("app.ai.factory.create_mcts", fake_create_mcts)
    req = app_main.BatchMoveRequest(
        game_states=states,
        player_numbers=[1, 1, 1],
        mode=mode,
        device="cpu",
    )
    resp = app_main._select_batch(req)

    assert seen_groups == [(BoardType.HEX8, 2, 2), (BoardType.SQUARE8, 3, 1)]
    assert resp.games_processed == 3
    assert [item.game_index for item in resp.moves] == [0, 1, 2]
    assert all(item.move is not None for item in resp.moves)
    assert resp.moves[0].move.to.z is not None  # hex8 coordinate
    assert resp.moves[1].move.to.z is None  # square8 coordinate
    assert resp.moves[2].move.to.z is not None  # hex8 coordinate


def test_batch_same_shape_controls_preserve_wrong_seat_503_and_partial_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-shape controls must keep wrong-seat (422), unavailable CUDA (503), and partial results (>=500)."""
    s1 = _square8_state()
    s2 = _square8_state()
    base = {
        "game_states": [
            s1.model_dump(mode="json", by_alias=True),
            s2.model_dump(mode="json", by_alias=True),
        ],
        "player_numbers": [1, 1],
        "mode": "tensor",
        "device": "cpu",
        "simulation_budget": 10,
    }
    client = TestClient(app_main.app)

    wrong_seat = {**base, "player_numbers": [2, 1]}
    assert client.post("/ai/moves_batch", json=wrong_seat).status_code == 422

    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    cuda_req = {**base, "device": "cuda"}
    assert client.post("/ai/moves_batch", json=cuda_req).status_code == 503

    from app.ai.tensor_gumbel_tree import MultiTreeMCTS

    monkeypatch.setattr(MultiTreeMCTS, "search_batch", lambda *_a: ([None], []))
    assert client.post("/ai/moves_batch", json=base).status_code >= 500


def _whole_turn_tier() -> LadderTierConfig:
    return LadderTierConfig(
        difficulty=5,
        board_type=BoardType.SQUARE8,
        num_players=2,
        ai_type=AIType.HEURISTIC,
        model_id=None,
        heuristic_profile_id="v1-heuristic-5",
        randomness=0.0,
        think_time_ms=1000,
        use_neural_net=False,
        whole_turn_ms=500,
    )


@pytest.mark.asyncio
async def test_whole_turn_move_offloads_level_player_and_falls_back_on_init_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_whole_turn_move must construct level_player off the event loop and fall back cleanly if init fails."""
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []
    state = _square8_state()

    def failing_level_player(_tier, _player, _state):
        seen_tids.append(threading.get_ident())
        raise RuntimeError("broken whole-turn player init")

    monkeypatch.setattr(app_main, "ai_instances", {})
    with (
        patch("app.ai.bot_program.takes_turn", return_value=True),
        patch("app.ai.bot_program.level_player", side_effect=failing_level_player),
    ):
        cap = MoveCapacity(2)
        slot = cap.reserve(state.id, 1)
        try:
            req = app_main.MoveRequest(game_state=state, player_number=1, difficulty=5)
            resp = await app_main._whole_turn_move(req, Response(), slot, _whole_turn_tier(), seed=42)
        finally:
            slot.close()
            cap.executor.shutdown(wait=True)

    assert resp is None
    assert len(seen_tids) == 1
    assert seen_tids[0] != loop_tid
    assert not app_main.ai_instances


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "covered_behavior",
    [
        lambda _s: None,
        lambda _s: (_ for _ in ()).throw(RuntimeError("covered_move boom")),
    ],
)
async def test_whole_turn_move_evicts_failed_cached_ai_on_fallback(
    monkeypatch: pytest.MonkeyPatch, covered_behavior
) -> None:
    """A failed whole-turn player must be evicted from ai_instances before falling back."""
    state = _square8_state()
    released: list[object] = []
    fake_ai = SimpleNamespace(
        rng=MagicMock(),
        thoughts=[],
        covered_move=covered_behavior,
        evaluate_position=lambda _s: 0.0,
    )

    monkeypatch.setattr(app_main, "ai_instances", {})
    monkeypatch.setattr(app_main, "release_player", released.append)
    with (
        patch("app.ai.bot_program.takes_turn", return_value=True),
        patch("app.ai.bot_program.level_player", return_value=fake_ai),
    ):
        cap = MoveCapacity(2)
        slot = cap.reserve(state.id, 1)
        try:
            req = app_main.MoveRequest(game_state=state, player_number=1, difficulty=5)
            resp = await app_main._whole_turn_move(req, Response(), slot, _whole_turn_tier(), seed=42)
        finally:
            slot.close()
            cap.executor.shutdown(wait=True)

    assert resp is None
    assert not app_main.ai_instances
    assert released == [fake_ai]


@pytest.mark.asyncio
async def test_admin_velocity_offloads_candidate_exists_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """GET /admin/velocity must probe candidate Elo DB paths off the event loop."""
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []
    fake_main = tmp_path / "app" / "main.py"
    fake_main.parent.mkdir(parents=True)
    fake_main.write_text("", encoding="utf-8")
    monkeypatch.setattr(app_main, "__file__", str(fake_main))

    orig_exists = Path.exists

    def recording_exists(self: Path) -> bool:
        if self.name == "unified_elo.db":
            seen_tids.append(threading.get_ident())
            return False
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", recording_exists)
    result = await app_main.admin_velocity_dashboard(_=True)

    assert result == {"error": "Elo database not found", "configs": []}
    assert len(seen_tids) >= 1
    assert all(tid != loop_tid for tid in seen_tids)


@pytest.mark.asyncio
async def test_ladder_health_offloads_file_stat_and_nnue_dir_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """GET /internal/ladder/health must not call _safe_file_stat synchronously on the event loop."""
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []
    fake_ckpt = tmp_path / "nnue_square8_2p.pt"
    fake_ckpt.write_bytes(b"fake")

    orig_stat = app_main._safe_file_stat

    def recording_stat(path: Path):
        seen_tids.append(threading.get_ident())
        return orig_stat(path)

    monkeypatch.setattr(app_main, "_safe_file_stat", recording_stat)
    monkeypatch.setattr(app_main, "serving_path", lambda _models, _tier: fake_ckpt)
    monkeypatch.setattr(app_main, "checkpoint_digest", lambda _path: None)
    result = await app_main.ladder_health(board_type="square8", num_players=2, difficulty=4)

    assert result["tiers"]
    assert len(seen_tids) >= 1
    assert all(tid != loop_tid for tid in seen_tids)
