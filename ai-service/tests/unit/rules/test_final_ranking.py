"""Final ranking, RR-CANON-R175 to R179. TypeScript twin: tests/unit/finalRanking.test.ts."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, Move, MoveType
from app.rules.final_ranking import (
    NEVER_ELIMINATED,
    RankingScore,
    final_ranking,
    find_elimination_turns,
    rank_players,
)
from app.tournament.agents import AIAgentRegistry
from app.tournament.runner import MatchResult, TournamentResults, TournamentRunner
from app.tournament.scheduler import RoundRobinScheduler
from app.training.export_core import compute_multi_player_values, final_places
from app.training.initial_state import create_initial_state
from scripts.generate_final_ranking_cases import build_position

CASES = json.loads(
    (Path(__file__).resolve().parents[4] / "tests" / "fixtures" / "final-ranking.json").read_text()
)
NEVER = NEVER_ELIMINATED


def _places(winner, *rows):
    ranking = rank_players(winner, [RankingScore(i, *row) for i, row in enumerate(rows, 1)])
    return [ranking.ranks[i] for i in range(1, len(rows) + 1)], ranking.elimination_order_unknown


@pytest.mark.parametrize(
    ("winner", "rows", "expected"),
    [
        # The worked examples of R179.
        (1, [(0, 24, 0, NEVER), (5, 10, 3, NEVER), (5, 10, 2, NEVER)], [1, 2, 3]),
        (2, [(0, 5, 0, 20), (0, 0, 0, NEVER), (0, 5, 0, 15), (0, 5, 0, NEVER)], [3, 1, 4, 2]),
        (3, [(4, 6, 2, NEVER), (4, 6, 2, NEVER), (30, 0, 0, NEVER)], [2, 2, 1]),
        # Standard competition ranking.
        (4, [(1, 1, 1, NEVER), (0, 1, 1, NEVER), (1, 1, 1, NEVER), (0, 0, 0, NEVER)], [2, 4, 2, 1]),
        # The winner is first and alone, whatever the scores.
        (2, [(1, 1, 1, 5)] * 3, [2, 1, 2]),
    ],
)
def test_worked_examples_and_shared_places(winner, rows, expected):
    assert _places(winner, *rows) == (expected, ())


@pytest.mark.parametrize(
    ("better", "worse"),
    [
        ((2, 0, 0, 1), (1, 9, 9, NEVER)),
        ((1, 2, 0, 1), (1, 1, 9, NEVER)),
        ((1, 1, 2, 1), (1, 1, 1, NEVER)),
        ((1, 1, 1, NEVER), (1, 1, 1, 99)),
        ((1, 1, 1, NEVER), (1, 1, 1, None)),
        ((1, 1, 1, 7), (1, 1, 1, 6)),
    ],
)
def test_each_tie_break_step_whatever_the_seats(better, worse):
    winner = (0, 0, 0, 1)
    assert _places(1, winner, better, worse)[0] == [1, 2, 3]
    assert _places(1, winner, worse, better)[0] == [1, 3, 2]
    assert _places(3, better, worse, winner)[0] == [2, 3, 1]


def test_missing_elimination_turn_is_reported():
    assert _places(1, (0, 0, 0, NEVER), (1, 1, 1, None), (1, 1, 1, None)) == ([1, 2, 2], (2, 3))


def test_shared_generated_positions():
    for case in CASES["positions"]:
        state = build_position(case["winner"], case["seats"])
        ranking = final_ranking(state)
        assert [ranking.ranks[s] for s in range(1, len(case["seats"]) + 1)] == case["ranks"]
        assert list(ranking.elimination_order_unknown) == case["unknown"]


def _finished_game(game):
    state = create_initial_state(
        BoardType(game["board"]),
        len(game["ranks"]),
        rings_per_player_override=game["ringsPerPlayer"],
    )
    for i, payload in enumerate(game["moves"], 1):
        move = Move.model_validate({**payload, "id": str(i), "timestamp": datetime.now(), "thinkTime": 0})
        state = GameEngine.apply_move(state, move, trace_mode=True)
    return state


@pytest.mark.parametrize("game", CASES["games"], ids=lambda g: f"{g['board']}-{g['seed']}-{g['kind']}")
def test_shared_generated_games(game):
    state = _finished_game(game)
    assert state.winner == game["winner"]
    ranking = final_ranking(state)
    seats = range(1, len(game["ranks"]) + 1)
    assert [ranking.ranks[s] for s in seats] == game["ranks"]
    assert not ranking.elimination_order_unknown
    others = [s for s in seats if s != state.winner]
    turns = find_elimination_turns(state, others)
    assert [turns[s] for s in others] == [game["turns"][s - 1] or NEVER for s in others]

    # Values for training: ties share the average of the places they span.
    values = compute_multi_player_values(state, len(seats))
    for a in seats:
        for b in seats:
            if game["ranks"][a - 1] == game["ranks"][b - 1]:
                assert values[a - 1] == values[b - 1]
            elif game["ranks"][a - 1] < game["ranks"][b - 1]:
                assert values[a - 1] > values[b - 1]


def test_elimination_turns_are_never_guessed():
    game = next(g for g in CASES["games"] if g["kind"] == "turn")
    state = _finished_game(game)
    for moves in ([], state.move_history[:-4], state.move_history[4:]):
        ranking = final_ranking(state.model_copy(update={"move_history": moves}))
        unknown = ranking.elimination_order_unknown
        assert len(unknown) > 1
        assert len({ranking.ranks[s] for s in unknown}) == 1


def test_players_who_left_come_last_whatever_they_scored():
    def seat(n, territory=0, turn=NEVER, left_at=None):
        return RankingScore(n, territory, 0, 0, turn, left_at)

    ranking = rank_players(1, [seat(1), seat(2, 30, left_at=5), seat(3, turn=4), seat(4, left_at=9)])
    assert (ranking.ranks, ranking.left) == ({1: 1, 2: 4, 3: 2, 4: 3}, (2, 4))
    # The same moment is a shared place, and it is certain.
    ranking = rank_players(1, [seat(1), seat(2, 30, left_at=5), seat(3, turn=None, left_at=5)])
    assert ranking.ranks == {1: 1, 2: 2, 3: 2}
    assert ranking.elimination_order_unknown == ()


def test_recorded_departures_the_first_to_leave_is_last():
    # Seat 4 has nothing left at all, but played to the end.
    state = build_position(1, [(3, 0), (9, 9), (8, 8), (0, 0, 0, 0)])
    left = [
        Move(id=str(i), type=kind, player=seat, timestamp=datetime.now(), thinkTime=0, moveNumber=i)
        for i, (kind, seat) in enumerate([(MoveType.TIMEOUT, 2), (MoveType.RESIGN, 3)], 1)
    ]
    state = state.model_copy(update={"move_history": left})
    ranking = final_ranking(state)
    assert (ranking.ranks, ranking.left) == ({1: 1, 2: 4, 3: 3, 4: 2}, (2, 3))
    assert final_places(state) == ranking.ranks


class TestTournament:
    def _runner(self):
        return TournamentRunner(AIAgentRegistry(), RoundRobinScheduler(), persist_to_unified_elo=False)

    def test_places_follow_the_position_not_the_seats(self):
        order, places = self._runner()._finishing_order(
            build_position(3, [(4, 0), (0, 9), (0, 0), (4, 0)]), ["a", "b", "c", "d"]
        )
        assert (order, places) == (["c", "a", "d", "b"], [1, 2, 2, 4])

    def test_two_players_and_undecided_games_keep_the_older_order(self):
        runner = self._runner()
        assert runner._finishing_order(build_position(2, [(9, 9), (0, 0)]), ["a", "b"]) == (["b", "a"], [1, 2])
        undecided = build_position(None, [(0, 1), (2, 0), (0, 3)])
        assert runner._finishing_order(undecided, ["a", "b", "c"]) == (["b", "c", "a"], [1, 2, 3])

    def test_shared_places_reach_statistics_and_pairwise_elo(self):
        result = MatchResult("m", ["a", "b", "c", "d"], ["c", "a", "d", "b"], "c", 9, "completed", 1.0,
                             places=[1, 2, 2, 4])
        results = TournamentResults("t", datetime.now(), match_results=[result])
        results.compute_stats()
        assert {k: v["positions"] for k, v in results.agent_stats.items()} == {
            "a": [2], "b": [4], "c": [1], "d": [2],
        }

        recorded = []

        class Elo:
            def record_match(self, first, second, winner, **_):
                recorded.append((first, second, winner))

        runner = self._runner()
        runner._elo_service = Elo()
        runner._record_multiplayer_elo(
            result.rankings, result.finish_places, "square8", 4, "t", 9, 1.0
        )
        assert ("a", "d", None) in recorded
        assert len(recorded) == 6
        assert all(winner == first for first, second, winner in recorded if (first, second) != ("a", "d"))

    def test_results_saved_before_places_were_recorded_still_load(self):
        old = MatchResult("m", ["a", "b", "c"], ["c", "b", "a"], "c", 9, "completed", 1.0)
        assert old.finish_places == [1, 2, 3]
