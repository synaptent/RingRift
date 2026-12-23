"""Regression tests for TournamentRunner, TournamentResults, and extract_model_metadata."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.models import BoardType
from app.tournament.agents import AgentType, AIAgent, AIAgentRegistry
from app.tournament.runner import (
    MatchResult,
    TournamentResults,
    TournamentRunner,
    _exponential_backoff_delay,
    extract_model_metadata,
)
from app.tournament.scheduler import RoundRobinScheduler


def test_tournament_results_compute_stats_counts_two_player_draws_properly() -> None:
    results = TournamentResults(tournament_id="t1", started_at=datetime.now())
    results.add_result(
        MatchResult(
            match_id="m1",
            agent_ids=["alice", "bob"],
            rankings=["alice", "bob"],
            winner=None,
            game_length=100,
            termination_reason="draw_repetition",
            duration_seconds=1.5,
        )
    )
    results.compute_stats()
    assert results.agent_stats["alice"]["draws"] == 1
    assert results.agent_stats["alice"]["wins"] == 0
    assert results.agent_stats["bob"]["draws"] == 1
    assert results.agent_stats["bob"]["losses"] == 0


def test_extract_model_metadata_detects_hex8_instead_of_hexagonal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.utils.torch_utils.safe_load_checkpoint",
        lambda *_a, **_kw: {"conv1.weight": object()},
    )
    meta = extract_model_metadata("models/canonical_hex8_2p.pth")
    assert meta["board_type"] == "hex8"
    assert meta["num_players"] == 2
    assert meta["model_type"] == "cnn"


def test_tournament_runner_validates_init_parameters() -> None:
    reg = AIAgentRegistry()
    sched = RoundRobinScheduler()
    with pytest.raises(ValueError, match="max_workers"):
        TournamentRunner(reg, sched, max_workers=0, persist_to_unified_elo=False)
    with pytest.raises(ValueError, match="max_moves"):
        TournamentRunner(reg, sched, max_moves=0, persist_to_unified_elo=False)
    with pytest.raises(ValueError, match="match_retries"):
        TournamentRunner(reg, sched, match_retries=0, persist_to_unified_elo=False)


def test_exponential_backoff_delay_handles_negative_and_huge_attempts() -> None:
    d_neg = _exponential_backoff_delay(-5, base_delay=0.5, max_delay=5.0)
    assert 0.5 <= d_neg <= 0.65
    d_huge = _exponential_backoff_delay(10_000, base_delay=0.5, max_delay=5.0)
    assert 5.0 <= d_huge <= 6.1


def test_heuristic_wrapper_syncs_player_number_to_current_player() -> None:
    reg = AIAgentRegistry()
    sched = RoundRobinScheduler()
    runner = TournamentRunner(reg, sched, persist_to_unified_elo=False)
    agent = AIAgent(agent_id="h1", name="h1", agent_type=AgentType.HEURISTIC, search_depth=1)
    wrapper = runner._create_heuristic_agent(agent)

    observed: list[int] = []

    def fake_select(state):
        observed.append(wrapper._ai.player_number)
        return "move_ok"

    wrapper._ai.select_move = fake_select
    state = SimpleNamespace(current_player=2)
    assert wrapper.get_best_move(state, ["m1"]) == "move_ok"
    assert observed == [2]


def test_compute_rankings_matches_players_by_player_number_not_list_index() -> None:
    reg = AIAgentRegistry()
    sched = RoundRobinScheduler()
    runner = TournamentRunner(reg, sched, persist_to_unified_elo=False)
    # state.players in reversed order: player 2 listed first with high score, player 1 second with low score
    state = SimpleNamespace(
        winner=None,
        players=[
            SimpleNamespace(player_number=2, territory_spaces=20, eliminated_rings=10),
            SimpleNamespace(player_number=1, territory_spaces=1, eliminated_rings=0),
        ],
    )
    rankings = runner._compute_rankings(state, ["agent_p1", "agent_p2"])
    assert rankings == ["agent_p2", "agent_p1"]


def test_save_results_rejects_nan_and_writes_atomically_and_load_validates_dict(
    tmp_path: Path,
) -> None:
    reg = AIAgentRegistry()
    sched = RoundRobinScheduler()
    runner = TournamentRunner(reg, sched, persist_to_unified_elo=False)
    runner.results = TournamentResults(
        tournament_id="t1",
        started_at=datetime.now(),
        final_ratings={"a": float("nan")},
    )
    out = tmp_path / "results.json"
    with pytest.raises(ValueError, match=r"NaN|Out of range"):
        runner.save_results(out)
    assert not out.exists()

    bad = tmp_path / "bad.json"
    bad.write_text('["not", "a", "dict"]', encoding="utf-8")
    with pytest.raises(ValueError, match=r"mapping|dict"):
        runner.load_results(bad)


def test_process_result_handles_missing_results_object_without_attribute_error() -> None:
    reg = AIAgentRegistry()
    sched = RoundRobinScheduler(games_per_pairing=1)
    matches = sched.generate_matches(["a", "b"], BoardType.SQUARE8)
    runner = TournamentRunner(reg, sched, persist_to_unified_elo=False)
    # Call _process_result before run_tournament() sets self.results
    mr = MatchResult(
        match_id=matches[0].match_id,
        agent_ids=["a", "b"],
        rankings=["a", "b"],
        winner="a",
        game_length=40,
        termination_reason="completed",
        duration_seconds=1.0,
    )
    runner._process_result(matches[0], mr)
    assert runner.elo_calculator.get_rating("a").rating > 1500.0
