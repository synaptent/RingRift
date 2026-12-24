"""Regression tests for composite_tournament and composite_gauntlet."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.models import BoardType
from app.tournament.composite_gauntlet import (
    CompositeGauntlet,
    CompositeGauntletConfig,
    GauntletPhaseConfig,
)
from app.tournament.composite_tournament import (
    AlgorithmTournament,
    CombinedTournament,
    NNTournament,
    TournamentConfig,
    TournamentScheduleManager,
)

# ---------------------------------------------------------------------------
# composite_tournament tests (6)
# ---------------------------------------------------------------------------


def test_base_tournament_maps_hex8_board_type_instead_of_falling_back_to_square8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.tournament.composite_tournament.get_elo_service", lambda: SimpleNamespace())
    tourney = AlgorithmTournament(reference_nn="model_v5", board_type="hex8", num_players=2)
    assert tourney._get_board_type_enum() == BoardType.HEX8


def test_base_tournament_play_match_handles_extreme_and_nan_elo_without_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeElo:
        def get_rating(self, pid, *_args, **_kw):
            if pid == "huge":
                return SimpleNamespace(rating=1e9)
            if pid == "tiny":
                return SimpleNamespace(rating=-1e9)
            return SimpleNamespace(rating=float("nan"))

    monkeypatch.setattr("app.tournament.composite_tournament.get_elo_service", lambda: FakeElo())
    tourney = AlgorithmTournament(reference_nn="m1", board_type="square8", num_players=2)

    res1 = asyncio.run(tourney._play_match("tiny", "huge"))
    res2 = asyncio.run(tourney._play_match("nan_p", "huge"))
    assert res1 is not None and res1["winner"] in {"tiny", "huge", None}
    assert res2 is not None and res2["winner"] in {"nan_p", "huge", None}


def test_tournament_config_and_base_tournament_validate_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="games_per_matchup"):
        TournamentConfig(games_per_matchup=0)
    with pytest.raises(ValueError, match="parallel_workers"):
        TournamentConfig(parallel_workers=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        TournamentConfig(timeout_seconds=-1)

    monkeypatch.setattr("app.tournament.composite_tournament.get_elo_service", lambda: SimpleNamespace())
    with pytest.raises(ValueError, match="num_players"):
        AlgorithmTournament(reference_nn="m1", num_players=1)
    with pytest.raises(ValueError, match="swiss_rounds"):
        CombinedTournament(nn_ids=["m1", "m2"], swiss_rounds=0)


def test_round_robin_leaderboard_does_not_truncate_participants_behind_global_leaders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeElo:
        def get_rating(self, _pid, *_args, **_kw):
            return SimpleNamespace(rating=1500.0)

        def record_match(self, **_kw):
            pass

        def get_composite_leaderboard(self, *, limit: int = 100, **_kw):
            # 10 higher-rated unrelated participants precede our 2 tournament participants
            rows = [{"participant_id": f"other_{i}:gumbel_mcts:d1", "rating": 2000 - i} for i in range(10)]
            rows.append({"participant_id": "m1:gumbel_mcts:d1", "rating": 1520.0})
            rows.append({"participant_id": "m2:gumbel_mcts:d1", "rating": 1480.0})
            return rows[:limit]

    monkeypatch.setattr("app.tournament.composite_tournament.get_elo_service", lambda: FakeElo())
    tourney = NNTournament(
        nn_ids=["m1", "m2"],
        reference_algorithm="gumbel_mcts",
        config=TournamentConfig(games_per_matchup=1),
    )
    participants = ["m1:gumbel_mcts:d1", "m2:gumbel_mcts:d1"]
    _matches, rankings = asyncio.run(tourney._run_round_robin(participants))
    assert {r["participant_id"] for r in rankings} == set(participants)


def test_algorithm_tournament_strips_pth_suffix_without_slash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.tournament.composite_tournament.get_elo_service", lambda: SimpleNamespace())
    tourney = AlgorithmTournament(reference_nn="best_model_v5.pth")
    assert tourney.nn_id == "best_model_v5"


def test_schedule_manager_advances_next_run_even_when_scheduled_tournament_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mgr = TournamentScheduleManager()
    mgr.schedule_daily_nn_tournament()
    sched = mgr._schedules["daily_nn"]
    original_next = sched.next_run
    # Force schedule due in the past
    from datetime import datetime, timedelta

    sched.next_run = datetime.now() - timedelta(minutes=5)

    async def boom(_cfg):
        raise RuntimeError("elo db temporarily busy")

    monkeypatch.setattr(mgr, "_run_nn_tournament", boom)
    asyncio.run(mgr._run_scheduled_tournament("daily_nn", sched))
    assert sched.next_run is not None
    assert sched.next_run > datetime.now()
    assert original_next is not None


# ---------------------------------------------------------------------------
# composite_gauntlet tests (6)
# ---------------------------------------------------------------------------


def test_gauntlet_config_validates_phase_params_and_num_players(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="games_per_matchup"):
        GauntletPhaseConfig(games_per_matchup=0)
    with pytest.raises(ValueError, match="pass_threshold"):
        GauntletPhaseConfig(pass_threshold=float("nan"))
    with pytest.raises(ValueError, match="pass_threshold"):
        GauntletPhaseConfig(pass_threshold=1.5)
    with pytest.raises(ValueError, match="num_players"):
        CompositeGauntletConfig.for_num_players(5)

    monkeypatch.setattr("app.tournament.composite_gauntlet.get_elo_service", lambda: SimpleNamespace())
    with pytest.raises(ValueError, match="num_players"):
        CompositeGauntlet(num_players=0)


def test_phase1_does_not_promote_nan_rated_nn_over_finite_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ratings_map = {
        "nan_model:policy_only:d1": float("nan"),
        "strong_model:policy_only:d1": 1800.0,
        "weak_model:policy_only:d1": 1200.0,
    }

    class FakeElo:
        def register_composite_participant(self, *, nn_id, ai_type, **_kw):
            return f"{nn_id}:{ai_type}:d1"

        def get_rating(self, pid, *_args, **_kw):
            return SimpleNamespace(rating=ratings_map[pid])

    monkeypatch.setattr("app.tournament.composite_gauntlet.get_elo_service", lambda: FakeElo())
    gauntlet = CompositeGauntlet(
        config=CompositeGauntletConfig(
            phase1=GauntletPhaseConfig(games_per_matchup=1, pass_threshold=0.5),
            enable_game_recording=False,
        )
    )

    async def fake_play(**_kw):
        return 1

    monkeypatch.setattr(gauntlet, "_play_against_baselines", fake_play)
    res = asyncio.run(
        gauntlet._run_phase1(
            ["nan_model", "strong_model", "weak_model"],
            {"nan_model": "a.pth", "strong_model": "b.pth", "weak_model": "c.pth"},
        )
    )
    assert res.passed_nn_ids == ["strong_model"]
    assert "nan_model" in res.failed_nn_ids


def test_phase1_handles_empty_nn_list_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.tournament.composite_gauntlet.get_elo_service", lambda: SimpleNamespace())
    gauntlet = CompositeGauntlet(
        config=CompositeGauntletConfig(enable_game_recording=False)
    )
    res = asyncio.run(gauntlet._run_phase1([], {}))
    assert res.passed_nn_ids == []
    assert res.failed_nn_ids == []
    assert res.games_played == 0


def test_play_single_game_closes_recorder_on_midgame_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.tournament.composite_gauntlet.get_elo_service", lambda: SimpleNamespace())
    gauntlet = CompositeGauntlet()
    gauntlet._game_modules_loaded = True
    gauntlet._GameStatus = SimpleNamespace(ACTIVE="active", COMPLETED="completed")
    gauntlet._BoardType = BoardType
    gauntlet._create_initial_state = lambda **_kw: SimpleNamespace(
        game_status="active", current_player=1, winner=None
    )

    class ExplodingRules:
        def apply_move(self, _state, _move):
            raise RuntimeError("mid-game crash")

    gauntlet._DefaultRulesEngine = ExplodingRules
    monkeypatch.setattr(
        gauntlet,
        "_create_composite_ai",
        lambda **_kw: SimpleNamespace(select_move=lambda _s: SimpleNamespace()),
    )
    monkeypatch.setattr(
        gauntlet,
        "_create_baseline_ai",
        lambda **_kw: SimpleNamespace(select_move=lambda _s: SimpleNamespace()),
    )
    monkeypatch.setattr("app.training.env.get_theoretical_max_moves", lambda *_a: 10)

    exited = []

    class FakeRecorder:
        def __init__(self, *_a, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            exited.append(args)

        def add_move(self, *_a, **_kw):
            pass

        def finalize(self, *_a, **_kw):
            pass

    monkeypatch.setattr("app.db.unified_recording.UnifiedGameRecorder", FakeRecorder)
    monkeypatch.setattr("app.db.unified_recording.is_recording_enabled", lambda: True)

    res = asyncio.run(
        gauntlet._play_single_game(
            participant_id="m1:policy_only:d1",
            baseline_id="none:random:d1",
            nn_path="m1.pth",
            ai_type="policy_only",
            recording_config=SimpleNamespace(),
        )
    )
    assert res is None
    assert len(exited) == 1


def test_run_algorithm_and_nn_tournament_play_at_least_one_game_per_baseline_when_games_is_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeElo:
        def register_composite_participant(self, *, nn_id, ai_type, **_kw):
            return f"{nn_id}:{ai_type}:d1"

        def get_rating(self, *_a, **_kw):
            return SimpleNamespace(rating=1500.0)

    monkeypatch.setattr("app.tournament.composite_gauntlet.get_elo_service", lambda: FakeElo())
    gauntlet = CompositeGauntlet()
    seen_counts: list[int] = []

    async def fake_play(*, games_per_baseline: int, **_kw):
        seen_counts.append(games_per_baseline)
        return games_per_baseline

    monkeypatch.setattr(gauntlet, "_play_against_baselines", fake_play)

    asyncio.run(gauntlet.run_algorithm_tournament("m1.pth", algorithms=["mcts"], games_per_algorithm=1))
    asyncio.run(gauntlet.run_nn_tournament(["m1.pth"], games_per_nn=1))
    assert seen_counts == [1, 1]

    with pytest.raises(ValueError, match="games_per_algorithm"):
        asyncio.run(gauntlet.run_algorithm_tournament("m1.pth", algorithms=["mcts"], games_per_algorithm=0))
    with pytest.raises(ValueError, match="games_per_nn"):
        asyncio.run(gauntlet.run_nn_tournament(["m1.pth"], games_per_nn=0))


def test_gauntlet_board_type_enum_normalizes_whitespace_and_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.tournament.composite_gauntlet.get_elo_service", lambda: SimpleNamespace())
    gauntlet = CompositeGauntlet(board_type="  HEX8  ", num_players=2)
    assert gauntlet._get_board_type_enum() == BoardType.HEX8
