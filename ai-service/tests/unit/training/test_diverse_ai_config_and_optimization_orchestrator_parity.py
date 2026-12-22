"""Regression tests for diverse_ai_config and optimization_orchestrator."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.training.diverse_ai_config import (
    TOURNAMENT_CONFIG,
    TOURNAMENT_WEIGHTS,
    WEAK_AI_TYPES,
    DiverseAIConfig,
    get_diverse_matchups,
    get_training_ai_distribution,
    get_weighted_ai_type,
)
from app.training.optimization_orchestrator import (
    OptimizationOrchestrator,
    OptimizationRun,
    OptimizationState,
    OptimizationType,
)

# ---------------------------------------------------------------------------
# diverse_ai_config tests (6)
# ---------------------------------------------------------------------------


def test_diverse_ai_config_get_weights_honors_custom_weights() -> None:
    custom = DiverseAIConfig(use_gpu=True, weights={"mcts": 0.7, "heuristic": 0.3})
    assert custom.get_weights() == {"mcts": 0.7, "heuristic": 0.3}
    assert TOURNAMENT_CONFIG.get_weights() == TOURNAMENT_WEIGHTS


def test_get_weighted_ai_type_honors_exclude_on_zero_total_and_ignores_bad_weights() -> None:
    # When all remaining weights are 0, fallback must STILL respect exclude!
    for _ in range(50):
        chosen = get_weighted_ai_type(
            weights={"random": 1.0, "mcts": 0.0},
            exclude=WEAK_AI_TYPES,
        )
        assert chosen not in WEAK_AI_TYPES

    # Negative and NaN weights must not corrupt selection
    for _ in range(20):
        chosen = get_weighted_ai_type(
            weights={"mcts": 1.0, "random": -5.0, "heuristic": float("nan")},
        )
        assert chosen == "mcts"


def test_get_diverse_matchups_validates_num_players_and_num_matchups() -> None:
    with pytest.raises(ValueError, match="num_players"):
        get_diverse_matchups(num_players=1, num_matchups=5)
    with pytest.raises(ValueError, match="num_players"):
        get_diverse_matchups(num_players=5, num_matchups=5)
    with pytest.raises(ValueError, match="num_matchups"):
        get_diverse_matchups(num_players=2, num_matchups=-1)


def test_get_training_ai_distribution_preserves_exact_games_total() -> None:
    for total in (0, 1, 5, 10, 17, 100):
        dist = get_training_ai_distribution(total, use_gpu=True)
        assert sum(dist.values()) == total
        assert all(v >= 0 for v in dist.values())

    with pytest.raises(ValueError, match="games_total"):
        get_training_ai_distribution(-3)


def test_diverse_ai_config_cpu_default_weights_match_cpu_distribution() -> None:
    cfg = DiverseAIConfig(use_gpu=False)
    assert cfg.weights["gpu_minimax"] == 0.0
    assert cfg.get_weights()["gpu_minimax"] == 0.0


def test_diverse_ai_config_validates_num_players() -> None:
    with pytest.raises(ValueError, match="num_players"):
        DiverseAIConfig(num_players=0)


# ---------------------------------------------------------------------------
# optimization_orchestrator tests (6)
# ---------------------------------------------------------------------------


def test_orchestrator_subscribe_is_idempotent_and_unsubscribe_removes_all_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subscribed: list[tuple[object, object]] = []
    unsubscribed: list[tuple[object, object]] = []

    class FakeBus:
        def subscribe(self, event_type, handler) -> None:
            subscribed.append((event_type, handler))

        def unsubscribe(self, event_type, handler) -> None:
            unsubscribed.append((event_type, handler))

    monkeypatch.setattr(
        "app.coordination.event_router.get_event_bus",
        lambda: FakeBus(),
    )

    orch = OptimizationOrchestrator()
    assert orch.subscribe_to_events() is True
    first_count = len(subscribed)
    assert first_count == 10
    # Second subscribe must be a no-op (no duplicate handlers)
    assert orch.subscribe_to_events() is True
    assert len(subscribed) == first_count

    orch.unsubscribe()
    assert len(unsubscribed) == first_count
    assert set(unsubscribed) == set(subscribed)


def test_orchestrator_validates_max_history_and_get_completed_runs_limit_zero() -> None:
    with pytest.raises(ValueError, match="max_history"):
        OptimizationOrchestrator(max_history=0)

    orch = OptimizationOrchestrator(max_history=5)
    run = OptimizationRun(
        run_id="r1",
        opt_type=OptimizationType.CMAES,
        state=OptimizationState.COMPLETED,
        config="hex8_2p",
        started_at=100.0,
        updated_at=120.0,
    )
    orch._add_to_history(run)
    assert orch.get_completed_runs(limit=0) == []
    assert orch.get_completed_runs(limit=-5) == []
    assert len(orch.get_completed_runs(limit=1)) == 1


def test_completed_run_duration_is_frozen_at_completion_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = OptimizationRun(
        run_id="r1",
        opt_type=OptimizationType.PBT,
        state=OptimizationState.COMPLETED,
        config="hex8_2p",
        started_at=100.0,
        updated_at=125.0,
    )
    monkeypatch.setattr("app.training.optimization_orchestrator.time.time", lambda: 9999.0)
    assert run.to_dict()["duration_seconds"] == pytest.approx(25.0)


def test_completion_preserves_best_score_when_payload_omits_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orch = OptimizationOrchestrator()
    monkeypatch.setattr(orch, "_emit_optimization_event", lambda *_args, **_kw: None)

    orch._on_nas_triggered(SimpleNamespace(payload={"run_id": "nas1", "config": "hex8_2p"}))
    orch._on_nas_best(
        SimpleNamespace(payload={"run_id": "nas1", "score": 0.91, "architecture": {"blocks": 8}})
    )
    orch._on_nas_completed(SimpleNamespace(payload={"run_id": "nas1"}))

    completed = orch.get_run("nas1")
    assert completed is not None
    assert completed["best_score"] == pytest.approx(0.91)
    assert completed["best_params"] == {"blocks": 8}


def test_same_second_runs_do_not_collide_in_active_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orch = OptimizationOrchestrator()
    monkeypatch.setattr(orch, "_emit_optimization_event", lambda *_args, **_kw: None)
    monkeypatch.setattr("app.training.optimization_orchestrator.time.time", lambda: 1700000000.0)

    orch._on_cmaes_triggered(SimpleNamespace(payload={"config": "hex8_2p"}))
    orch._on_cmaes_triggered(SimpleNamespace(payload={"config": "hex8_2p"}))

    assert len(orch.get_active_runs()) == 2


def test_handlers_tolerate_none_payload_and_get_status_returns_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orch = OptimizationOrchestrator()
    monkeypatch.setattr(orch, "_emit_optimization_event", lambda *_args, **_kw: None)

    orch._on_pbt_started(SimpleNamespace(payload=None))
    status = orch.get_status()
    assert status["active_runs"] == 1
    status["event_counts"]["pbt_started"] = 999
    assert orch.get_status()["event_counts"]["pbt_started"] == 1
