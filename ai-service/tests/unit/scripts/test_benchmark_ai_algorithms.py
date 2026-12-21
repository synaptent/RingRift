"""Regression tests for scripts/benchmark_ai_algorithms.py and factory gumbel seat forwarding."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.ai.factory import AIFactory
from app.models import AIConfig, BoardType, GameStatus
from scripts import benchmark_ai_algorithms as bench


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_create_for_tournament_gumbel_forwards_num_players(monkeypatch, num_players):
    """Tournament gumbel_mcts / gumbel_N must pass num_players to GumbelMCTSAI config."""
    import app.ai.gumbel_mcts_ai as gumbel_mod

    captured: dict[str, object] = {}

    class FakeGumbel:
        def __init__(self, player_number, config, board_type=None, **kwargs):
            captured["player_number"] = player_number
            captured["config"] = config
            captured["board_type"] = board_type

    monkeypatch.setattr(gumbel_mod, "GumbelMCTSAI", FakeGumbel)

    AIFactory.create_for_tournament(
        agent_id="gumbel_200",
        player_number=2,
        board_type="hex8",
        num_players=num_players,
        rng_seed=123,
    )

    cfg = captured["config"]
    assert isinstance(cfg, AIConfig)
    assert cfg.num_players == num_players
    assert cfg.gumbel_simulation_budget == 200
    assert captured["board_type"] == BoardType.HEX8
    assert captured["player_number"] == 2


def test_create_agent_honors_think_time_ms(monkeypatch):
    """--think-time must be applied to the constructed tournament agent."""
    fake_agent = SimpleNamespace(config=AIConfig(difficulty=5, think_time=9999))

    def fake_create(**kwargs):
        return fake_agent

    monkeypatch.setattr(AIFactory, "create_for_tournament", fake_create)
    cfg = bench.BenchmarkConfig(board_type="square8", num_players=2, think_time_ms=345)
    agent = bench.create_agent("mcts_500", player_number=1, config=cfg, game_seed=7)
    assert agent is fake_agent
    assert agent.config.think_time == 345


@pytest.mark.parametrize("num_players,agent1_seat,winning_seat,expected_winner", [
    (2, 1, 1, 1),
    (2, 1, 2, 2),
    (3, 2, 2, 1),
    (3, 2, 3, 2),
    (4, 4, 4, 1),
    (4, 3, 1, 2),
])
def test_play_match_supports_2_to_4_players_and_seat_rotation(
    monkeypatch, num_players, agent1_seat, winning_seat, expected_winner
):
    """play_match must initialize all 1..num_players seats without KeyError."""
    created_seats: list[tuple[int, str]] = []

    def fake_create_agent(agent_id, player_number, config, game_seed):
        created_seats.append((player_number, agent_id))
        ai = MagicMock()
        ai.select_move.return_value = f"move_by_{player_number}"
        return ai

    states = []
    for seat in range(1, num_players + 1):
        states.append(
            SimpleNamespace(
                game_status=GameStatus.ACTIVE,
                current_player=seat,
                winner=None,
            )
        )
    states.append(
        SimpleNamespace(
            game_status=GameStatus.COMPLETED,
            current_player=winning_seat,
            winner=winning_seat,
        )
    )
    step_idx = {"i": 0}

    def fake_initial_state(board_type, n_players):
        assert n_players == num_players
        return states[0]

    def fake_apply_move(state, move):
        step_idx["i"] += 1
        return states[step_idx["i"]]

    monkeypatch.setattr(bench, "create_agent", fake_create_agent)
    monkeypatch.setattr(bench, "create_initial_state", fake_initial_state)
    monkeypatch.setattr(bench.GameEngine, "apply_move", fake_apply_move)

    cfg = bench.BenchmarkConfig(
        board_type="square8",
        num_players=num_players,
        think_time_ms=250,
    )
    result = bench.play_match(
        "agent_a",
        "agent_b",
        cfg,
        game_seed=42,
        agent1_seat=agent1_seat,
    )

    assert [s for s, _ in created_seats] == list(range(1, num_players + 1))
    assert dict(created_seats)[agent1_seat] == "agent_a"
    for seat, aid in created_seats:
        if seat != agent1_seat:
            assert aid == "agent_b"
    assert result.num_moves == num_players
    assert result.winner == expected_winner


def test_play_match_rejects_invalid_num_players():
    cfg = bench.BenchmarkConfig(board_type="square8", num_players=5)
    with pytest.raises(ValueError, match="num_players"):
        bench.play_match("a", "b", cfg, game_seed=1)


def test_run_tournament_rotates_seats_for_multiplayer(monkeypatch):
    """3p tournament should rotate agent1 across seats 1..3 without crashing."""
    seen: list[tuple[str, str, int]] = []

    def fake_play_match(agent1_id, agent2_id, config, game_seed, agent1_seat=1):
        seen.append((agent1_id, agent2_id, agent1_seat))
        return bench.MatchResult(
            player1_agent=agent1_id,
            player2_agent=agent2_id,
            winner=1,
            num_moves=10,
            duration_ms=5.0,
            game_seed=game_seed,
        )

    monkeypatch.setattr(bench, "play_match", fake_play_match)
    cfg = bench.BenchmarkConfig(
        board_type="square8",
        num_players=3,
        games_per_matchup=6,
        base_seed=7,
    )
    stats = bench.run_tournament(["alpha", "beta"], cfg)
    assert len(seen) == 6
    assert {seat for _, _, seat in seen} == {1, 2, 3}
    assert stats["alpha"].games_played == 6
    assert stats["beta"].games_played == 6
