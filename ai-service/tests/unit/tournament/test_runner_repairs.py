from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from app.tournament.agents import AIAgentRegistry
from app.tournament.runner import (
    MatchResult,
    TournamentResults,
    TournamentRunner,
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


def test_late_save_failure_preserves_prior_results(tmp_path, monkeypatch):
    import os

    registry = AIAgentRegistry()
    runner = TournamentRunner(registry, RoundRobinScheduler(), persist_to_unified_elo=False)
    runner.results = TournamentResults(tournament_id="complete", started_at=datetime.now())
    dest = tmp_path / "results.json"
    runner.save_results(dest)
    old = dest.read_bytes()
    runner.results.tournament_id = "replacement"

    def fail_replace(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        runner.save_results(dest)
    assert dest.read_bytes() == old
    assert list(tmp_path.iterdir()) == [dest]


def test_tournament_never_overwrites_linked_target(tmp_path):
    runner = TournamentRunner(AIAgentRegistry(), RoundRobinScheduler(), persist_to_unified_elo=False)
    runner.results = TournamentResults(tournament_id="complete", started_at=datetime.now())
    other = tmp_path / "other"
    other.write_bytes(b"unrelated")
    dest = tmp_path / "out"
    dest.symlink_to(other)
    with pytest.raises(FileExistsError):
        runner.save_results(dest)
    assert dest.is_symlink()
    assert other.read_bytes() == b"unrelated"
