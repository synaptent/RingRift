"""A run ends early only if every worker is stuck or at the tournament limit, and its report names the games it lacks."""

from __future__ import annotations

import itertools
import json
import sys
import threading
import time
from collections import Counter

import pytest

from scripts import run_distributed_tournament as tournament

STUCK = "stuck"


class Games:
    """Made-up games. `seconds` holds how long a game takes, by matchup or by (tier, tier, game number)."""

    def __init__(self):
        self.seconds = {}
        self.played = []
        self.rated = []
        self.released = threading.Event()  # Ends the STUCK games
        self.workers = set()

    def play(self, first, second, _board, seed, *, game_index, **_options):
        self.workers.add(threading.current_thread())
        matchup = tuple(sorted((first, second)))
        seconds = self.seconds.get((*matchup, game_index), self.seconds.get(matchup, 0))
        if seconds == STUCK:
            self.released.wait(timeout=60)
        else:
            time.sleep(seconds)
        self.played.append((*matchup, game_index))
        return tournament.MatchResult(
            first, second, 1, 10, 0.1, "worker", f"{first}-{second}-{game_index}", "", seed, game_index,
            game_record={"game": [*matchup, game_index]})

    def let_go(self):
        self.released.set()
        for worker in self.workers:
            worker.join(timeout=60)
            assert not worker.is_alive()


@pytest.fixture
def games(monkeypatch):
    games = Games()
    monkeypatch.setattr(tournament, "run_single_game", games.play)
    monkeypatch.setattr(tournament, "persist_match_to_unified_elo", lambda **result: games.rated.append(result))
    monkeypatch.setattr(tournament, "get_safe_max_workers", lambda workers: (workers, None))
    yield games
    games.let_go()  # Workers may not play real games once the patches are gone


def _runner(tmp_path, tiers, number, resume=False, **options):
    checkpoint = str(tmp_path / "checkpoint.json")
    defaults = {"max_workers": 1, "game_retries": 1, "output_dir": str(tmp_path), "checkpoint_path": checkpoint}
    return tournament.DistributedTournament(
        [f"D{n}" for n in range(1, tiers + 1)], games_per_matchup=number,
        resume_file=checkpoint if resume else None, **defaults | options)


def _missing(report):
    """The scheduled games without a result, by matchup."""
    missing = {(pair["tier_a"], pair["tier_b"]): pair["games_without_result"] for pair in report["matchup_stats"]}
    assert report["summary"]["games_without_result"] == sum(map(len, missing.values()))
    return {matchup: numbers for matchup, numbers in missing.items() if numbers}


def _saved(tmp_path):
    matches = json.loads((tmp_path / "checkpoint.json").read_text())["matches"]
    return Counter((m["tier_a"], m["tier_b"], m["game_index"]) for m in matches)


def test_a_slow_matchup_that_keeps_finishing_games_plays_all_of_them(games, tmp_path):
    games.seconds = {("D1", "D2"): 0.1}

    report = _runner(tmp_path, 2, 40, matchup_timeout=1).run()

    assert report["summary"]["total_games"] == len(games.rated) == 40
    assert report["duration_sec"] > 3, "The matchup has to take longer than three limits"


def test_a_game_that_crashes_counts_as_finished(games, tmp_path, monkeypatch):
    def crash(*_args, **_options):
        time.sleep(0.1)
        raise RuntimeError("made up")

    monkeypatch.setattr(tournament, "run_single_game", crash)

    report = _runner(tmp_path, 2, 40, matchup_timeout=1).run()

    assert report["summary"]["errors"] == 40
    assert report["duration_sec"] > 3


def test_all_slow_matchups_are_played_with_fewer_workers(games, tmp_path):
    runner = _runner(tmp_path, 4, 14, max_workers=2, matchup_timeout=1)
    games.seconds = dict.fromkeys(runner.all_matchups, 0.1)

    report = runner.run()

    assert report["summary"]["total_games"] == len(games.rated) == 6 * 14
    assert report["duration_sec"] > 3
    assert len(runner.state.completed_matchups) == 6


def test_a_stuck_matchup_does_not_stop_the_others(games, tmp_path):
    runner = _runner(tmp_path, 4, 10, max_workers=2, matchup_timeout=1)
    games.seconds = dict.fromkeys(runner.all_matchups, 0.1) | {("D1", "D2"): STUCK}

    report = runner.run()

    assert report["summary"]["total_games"] == 5 * 10
    assert _missing(report) == {("D1", "D2"): list(range(10))}
    assert report["duration_sec"] < 30
    assert ("D1", "D2") not in runner.state.completed_matchups


def test_the_run_ends_when_every_worker_is_stuck(games, tmp_path):
    games.seconds = {("D1", "D2"): STUCK, ("D1", "D3"): STUCK}

    report = _runner(tmp_path, 3, 3, max_workers=2, matchup_timeout=1).run()

    assert 3 <= report["duration_sec"] < 30, "A matchup is stuck after three limits"
    assert report["summary"]["total_games"] == 0


def test_a_matchup_that_finishes_a_game_after_all_is_no_longer_stuck(games, tmp_path, monkeypatch):
    """Its first game ends once the log calls it stuck. Until then the other worker has games to play."""
    warnings = []

    def warn(message):
        warnings.append(message)
        if "D1 vs D2 is stuck" in message:
            games.released.set()

    monkeypatch.setattr(tournament.logger, "warning", warn)
    games.seconds = {("D1", "D2", 0): STUCK, ("D1", "D3"): 0.1, ("D2", "D3", 0): STUCK}

    report = _runner(tmp_path, 3, 30, max_workers=2, matchup_timeout=1).run()

    assert sum("is stuck" in message for message in warnings) == 1
    assert report["summary"]["total_games"] == len(games.rated) == 3 * 30


def test_a_run_goes_on_after_the_computer_was_asleep(games, tmp_path, monkeypatch):
    """During sleep the time of day goes on, but the games don't."""
    time_of_day = time.time
    games.seconds = {("D1", "D2", 1): 2}  # Long enough for a check after the jump

    def play(*args, game_index, **options):
        if game_index == 1:
            monkeypatch.setattr(time, "time", lambda: time_of_day() + 45 * 60)
        return games.play(*args, game_index=game_index, **options)

    monkeypatch.setattr(tournament, "run_single_game", play)

    report = _runner(tmp_path, 3, 6).run()

    assert report["duration_sec"] > 45 * 60
    assert report["summary"]["total_games"] == len(games.rated) == 3 * 6


@pytest.mark.parametrize(
    "limits", [{"tournament_timeout": 3}, {"matchup_timeout": 1}], ids=["tournament limit", "matchup seemed stuck"])
def test_a_matchup_that_goes_on_after_the_report_counts_every_game_once(games, tmp_path, limits):
    games.seconds = {("D1", "D2", 1): STUCK}
    runner = _runner(tmp_path, 2, 4, **limits)
    runner.record_training_data = True
    runner.training_output_path = tmp_path / "training.jsonl"
    report = runner.run()
    assert report["summary"]["total_games"] == 1
    assert _missing(report) == {("D1", "D2"): [1, 2, 3]}

    games.let_go()

    report = _runner(tmp_path, 2, 4, resume=True).run()
    assert Counter(games.played) == _saved(tmp_path) == {("D1", "D2", number): 1 for number in range(4)}
    assert report["summary"]["total_games"] == len(games.rated) == 4
    assert _missing(report) == {}
    assert len((tmp_path / "training.jsonl").read_text().splitlines()) == 4


def test_the_tournament_limit_ends_a_run_with_waiting_matchups(games, tmp_path):
    runner = _runner(tmp_path, 3, 30, tournament_timeout=1)
    games.seconds = dict.fromkeys(runner.all_matchups, 0.1)

    report = runner.run()

    assert 1 <= report["duration_sec"] < 30
    assert report["summary"]["total_games"] < 30
    games.let_go()
    assert {(tier_a, tier_b) for tier_a, tier_b, _number in games.played} == {("D1", "D2")}


def test_the_report_names_games_that_could_not_be_saved_or_crashed(games, tmp_path, monkeypatch, capsys):
    """Neither is an error exit, because the SSH script leaves out a matchup that keeps ending with an error."""
    save, saves = tournament.atomic_write, itertools.count(1)
    play = games.play

    def save_or_fail(path):
        if next(saves) == 3:
            raise OSError("No space left on device")
        return save(path)

    def play_or_crash(first, second, *args, game_index, **options):
        if (first, second, game_index) == ("D1", "D3", 2):
            raise RuntimeError("made up")
        return play(first, second, *args, game_index=game_index, **options)

    monkeypatch.setattr(tournament, "atomic_write", save_or_fail)
    monkeypatch.setattr(tournament, "run_single_game", play_or_crash)
    monkeypatch.setattr(sys, "argv", [
        "run_distributed_tournament.py", "--tiers", "D1,D2,D3", "--games-per-matchup", "4", "--workers", "1",
        "--game-retries", "1", "--skip-replay-db", "--output-dir", str(tmp_path),
        "--output-report", str(tmp_path / "report.json")])
    tournament.main()

    report = json.loads((tmp_path / "report.json").read_text())
    assert _missing(report) == {("D1", "D2"): [2, 3], ("D1", "D3"): [2]}
    assert report["summary"]["total_games"] == 3 * 4 - 3
    assert report["summary"]["errors"] == 1
    assert "Scheduled games without a result: 3" in capsys.readouterr().out


def test_results_beyond_the_schedule_hide_no_missing_game(games, tmp_path):
    _runner(tmp_path, 2, 6).run()
    checkpoint = json.loads((tmp_path / "checkpoint.json").read_text())
    checkpoint["games_per_matchup"] = 4
    checkpoint["matches"] = [match for match in checkpoint["matches"] if match["game_index"] != 1]
    (tmp_path / "checkpoint.json").write_text(json.dumps(checkpoint))

    runner = _runner(tmp_path, 2, 4, resume=True)

    assert _missing(runner.generate_report(0)) == {("D1", "D2"): [1]}
