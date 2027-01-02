"""A tournament game that crashes is an error: no win, loss or draw, no rating, replay or training record."""

from __future__ import annotations

import json
import sqlite3
import threading
from types import SimpleNamespace

import pytest

from app.ai.random_ai import RandomAI
from app.db.game_replay import GameReplayDB
from app.db.move_data_validator import MIN_MOVES_REQUIRED
from app.db.unified_recording import RecordingConfig
from app.distributed.hosts import HostConfig
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase
from scripts import (
    run_distributed_tournament as tournament,
    run_ssh_distributed_tournament as ssh_tournament,
)

CRASHES = ["choosing a move", "applying a move", "no move although there are some", "nobody plays the seat"]
MAX_MOVES = 30
RETRIES = 2
FIXED_MATCHUP_SEED = 7  # Seeds 7, 8, 9 all reach MAX_MOVES=30 deterministically


@pytest.fixture
def database(monkeypatch, tmp_path):
    path = tmp_path / "games.db"
    GameReplayDB(str(path)).close()
    monkeypatch.setattr(RecordingConfig, "get_db_path", lambda _self: str(path))
    monkeypatch.setattr("app.db.unified_recording.is_recording_enabled", lambda: True)
    return path


@pytest.fixture(autouse=True)
def ratings(monkeypatch):
    """The results sent to the ratings. Every tier plays at random here, and no retry waits."""
    sent = []
    create_ai = tournament.create_ai_for_tier
    monkeypatch.setattr(tournament, "persist_match_to_unified_elo", lambda **result: sent.append(result))
    monkeypatch.setattr(
        tournament, "create_ai_for_tier", lambda _tier, *args, **options: create_ai("D1", *args, **options))
    monkeypatch.setattr(tournament, "exponential_backoff_delay", lambda *_args, **_options: 0)
    return sent


def _crash(monkeypatch, where, attempts=None):
    """Let a game crash at the first placement after enough moves to be stored: in every attempt or in some.

    Returns a list that grows with every attempt.
    """
    made = []
    create_state, select_move, apply_move = tournament.create_initial_state, RandomAI.select_move, GameEngine.apply_move

    def due(state):
        return (
            (attempts is None or len(made) in attempts)
            and state.current_phase == GamePhase.RING_PLACEMENT
            and len(state.move_history) >= MIN_MOVES_REQUIRED
        )

    def create(*args, **options):
        made.append(None)
        return create_state(*args, **options)

    def select(self, state):
        if where == "choosing a move" and due(state):
            raise RuntimeError("made up")
        if where == "no move although there are some" and due(state):
            return None
        return select_move(self, state)

    def apply(state, move, **options):
        if where == "applying a move" and due(state):
            raise RuntimeError("made up")
        after = apply_move(state, move, **options)
        if where == "nobody plays the seat" and due(after):
            after = after.model_copy(update={"current_player": 3})
        return after

    monkeypatch.setattr(tournament, "create_initial_state", create)
    monkeypatch.setattr(RandomAI, "select_move", select)
    monkeypatch.setattr(GameEngine, "apply_move", staticmethod(apply))
    return made


def _runner(tmp_path, games=1, **options):
    runner = tournament.DistributedTournament(
        ["D1", "D2"],
        games_per_matchup=games,
        game_retries=RETRIES,
        max_workers=1,
        max_moves=MAX_MOVES,
        output_dir=str(tmp_path),
        **options,
    )
    runner.state.matchup_seeds.setdefault("D1_vs_D2", FIXED_MATCHUP_SEED)
    runner.record_training_data = True
    runner.training_output_path = tmp_path / "training.jsonl"
    return runner


def _stored(path):
    with sqlite3.connect(path) as connection:
        games = connection.execute("SELECT game_id, total_moves FROM games").fetchall()
        return games, connection.execute("SELECT COUNT(*) FROM game_moves").fetchone()[0]


def _errors(report):
    """Errors in total and per matchup."""
    return report["summary"]["errors"], [pair["errors"] for pair in report["matchup_stats"]]


@pytest.mark.parametrize("where", CRASHES)
def test_a_game_that_crashes_in_every_attempt_is_only_an_error(monkeypatch, tmp_path, database, ratings, where):
    attempts = _crash(monkeypatch, where)
    runner = _runner(tmp_path)

    assert runner.run_matchup("D1", "D2") == []

    assert len(attempts) == RETRIES
    assert runner.state.matches == runner.training_records == ratings == []
    assert all(stats.games_played == 0 for stats in runner.state.tier_stats.values())
    assert _stored(database) == ([], 0)
    report = runner.generate_report(1.0)
    assert report["summary"]["total_games"] == 0
    assert report["head_to_head"]["D1"]["D2"] == "0-0-0"
    assert _errors(report) == (1, [1])


@pytest.mark.parametrize("where", CRASHES)
def test_only_the_successful_retry_of_a_crashed_game_counts(monkeypatch, tmp_path, database, ratings, where):
    attempts = _crash(monkeypatch, where, attempts=[1])
    runner = _runner(tmp_path)

    [match] = runner.run_matchup("D1", "D2")

    assert len(attempts) == 2
    assert match.game_length == MAX_MOVES
    assert runner.state.matches == [match]
    assert [record["game_id"] for record in runner.training_records] == [match.game_id]
    assert [result["winner"] for result in ratings] == [match.winner]
    assert _stored(database) == ([(match.game_id, MAX_MOVES)], MAX_MOVES)
    assert _errors(runner.generate_report(1.0)) == (0, [0])


@pytest.mark.parametrize("where", CRASHES)
def test_fail_fast_raises_the_error_of_the_last_attempt(monkeypatch, tmp_path, database, ratings, where):
    attempts = _crash(monkeypatch, where)
    runner = _runner(tmp_path, fail_fast=True)

    with pytest.raises(RuntimeError):
        runner.run_matchup("D1", "D2")

    assert len(attempts) == RETRIES
    assert runner.state.matches == runner.training_records == ratings == []
    assert _stored(database) == ([], 0)


def test_the_other_games_of_the_matchup_count(monkeypatch, tmp_path, database, ratings):
    _crash(monkeypatch, "applying a move", attempts=[2, 3])  # Both attempts at the second game

    report = _runner(tmp_path, games=3).run()

    assert report["summary"]["total_games"] == len(ratings) == len(_stored(database)[0]) == 2
    assert sum(tier["wins"] + tier["losses"] + tier["draws"] for tier in report["rankings"]) == 2 * 2
    assert len((tmp_path / "training.jsonl").read_text().splitlines()) == 2
    assert _errors(report) == (1, [1])


def test_a_player_may_leave_a_step_without_a_choice_to_the_tournament(monkeypatch, database):
    """No move is no error if the rules only ask to record that nothing can be done."""
    left_out = []
    select_move = RandomAI.select_move

    def select(self, state):
        if GameEngine.get_phase_requirement(state, state.current_player) is None:
            return select_move(self, state)
        left_out.append(state.current_phase)
        return None

    monkeypatch.setattr(RandomAI, "select_move", select)
    result = tournament.run_single_game("D1", "D2", BoardType.SQUARE8, seed=7, max_moves=MAX_MOVES)
    assert result.game_length == MAX_MOVES
    assert left_out


def test_a_game_at_the_move_limit_still_goes_to_the_tie_break():
    result = tournament.run_single_game(
        "D1", "D2", BoardType.SQUARE8, seed=7, max_moves=MAX_MOVES, record_replay_db=False)
    assert result.game_length == MAX_MOVES
    assert result.winner in (1, 2)


def test_the_command_prints_the_errors(monkeypatch, tmp_path, capsys):
    _crash(monkeypatch, "choosing a move")
    monkeypatch.setattr("sys.argv", [
        "run_distributed_tournament.py", "--tiers", "D1,D2", "--games-per-matchup", "2", "--skip-replay-db",
        "--output-dir", str(tmp_path)])

    tournament.main()

    printed = capsys.readouterr().out
    assert "Total games: 0\n" in printed
    assert "Errors (crashed games, not counted above): 2\n" in printed


def test_errors_survive_a_checkpoint(monkeypatch, tmp_path, database):
    _crash(monkeypatch, "choosing a move")
    checkpoint = tmp_path / "checkpoint.json"
    _runner(tmp_path, checkpoint_path=str(checkpoint)).run()

    report = _runner(tmp_path, resume_file=str(checkpoint)).run()

    assert report["summary"]["total_games"] == 0
    assert _errors(report) == (1, [1])


def test_a_checkpoint_from_before_errors_were_counted_loads(monkeypatch, tmp_path, database):
    checkpoint = tmp_path / "checkpoint.json"
    _runner(tmp_path, checkpoint_path=str(checkpoint)).run()
    old = json.loads(checkpoint.read_text())
    del old["errors"]
    checkpoint.write_text(json.dumps(old))

    report = _runner(tmp_path, resume_file=str(checkpoint)).run()

    assert report["summary"]["total_games"] == 1
    assert _errors(report) == (0, [0])


def test_a_crashed_game_that_succeeds_after_a_resume_is_no_error(monkeypatch, tmp_path, database):
    _crash(monkeypatch, "choosing a move", attempts=range(1, RETRIES + 1))
    checkpoint = tmp_path / "checkpoint.json"
    interrupted = _runner(tmp_path, checkpoint_path=str(checkpoint))
    interrupted.run_matchup("D1", "D2")
    interrupted._save_checkpoint()

    report = _runner(tmp_path, resume_file=str(checkpoint)).run()

    assert report["summary"]["total_games"] == 1
    assert _errors(report) == (0, [0])


def test_games_missing_after_a_timeout_are_no_errors(monkeypatch, tmp_path):
    """The first of three games crashes, the second one hangs and the third one never starts."""
    hangs, released = threading.Event(), threading.Event()
    workers = []

    def play(*_args, game_index, **_options):
        workers.append(threading.current_thread())
        if game_index == 1:
            hangs.set()
            released.wait(timeout=30)
        raise RuntimeError("made up")

    monkeypatch.setattr(tournament, "run_single_game", play)
    try:
        report = _runner(tmp_path, games=3, tournament_timeout=3).run()
        assert hangs.is_set()
    finally:
        released.set()
        workers[0].join(timeout=30)  # It may not go on to play real games once the patches are gone
    assert not workers[0].is_alive()

    assert report["summary"]["total_games"] == 0
    assert _errors(report) == (1, [1])


def test_the_combined_result_of_several_computers_has_all_errors_and_seeds(monkeypatch, tmp_path):
    shards = {
        "D1_vs_D2": {"errors": {"D1_vs_D2": 2}, "matchup_seeds": {"D1_vs_D2": 7}},
        "D1_vs_D3": {"errors": {"D1_vs_D3": 1}, "matchup_seeds": {"D1_vs_D3": 8}},
        "D2_vs_D3": {},
    }

    class Computer:
        def __init__(self, _host):
            pass

        def run(self, _command, timeout):
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def scp_from(self, remote, local, timeout):
            matchup = remote.rsplit("/", 1)[1].removesuffix(".checkpoint.json")
            with open(local, "w") as f:
                json.dump({
                    "tournament_id": matchup,
                    "started_at": "",
                    "board_type": "square8",
                    "games_per_matchup": 2,
                    "tiers": matchup.split("_vs_"),
                    "completed_matchups": [matchup.split("_vs_")],
                    **shards[matchup],  # The last one is from before errors and seeds were saved
                }, f)
            return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(ssh_tournament, "SSHExecutor", Computer)
    monkeypatch.setattr(
        ssh_tournament, "load_remote_hosts", lambda _config: {"made-up": HostConfig("made-up", "made-up.invalid")})

    assert ssh_tournament.main([
        "--tiers", "D1-D3", "--games-per-matchup", "2", "--run-id", "test", "--output-root", str(tmp_path)]) == 0

    assert _errors(json.loads((tmp_path / "report_test.json").read_text())) == (3, [2, 1, 0])
    combined = tournament.TournamentState.from_dict(json.loads((tmp_path / "tournament_test.json").read_text()))
    assert combined.errors == {"D1_vs_D2": 2, "D1_vs_D3": 1}
    assert combined.matchup_seeds == {"D1_vs_D2": 7, "D1_vs_D3": 8}


def test_the_combined_report_names_the_games_without_a_result(monkeypatch, tmp_path):
    """One matchup lacks a game, and one never gets through."""
    def result(tier_a, tier_b, number):
        return {
            "tier_a": tier_a, "tier_b": tier_b, "winner": 1, "game_length": 10, "duration_sec": 1, "worker": "",
            "game_id": f"{tier_a}{tier_b}{number}", "timestamp": "", "seed": number, "game_index": number}

    def run(command, timeout):
        return SimpleNamespace(returncode=int("D2,D3" in command), stdout="", stderr="")

    def scp_from(remote, local, timeout):
        tiers = remote.rsplit("/", 1)[1].removesuffix(".checkpoint.json").split("_vs_")
        with open(local, "w") as f:
            json.dump({
                "tournament_id": "", "started_at": "", "board_type": "square8", "games_per_matchup": 3, "tiers": tiers,
                "matches": [result(*tiers, number) for number in range(3) if (*tiers, number) != ("D1", "D3", 1)]}, f)
        return SimpleNamespace(returncode=0, stderr="")

    warnings = []
    monkeypatch.setattr(ssh_tournament.logger, "warning", warnings.append)
    monkeypatch.setattr(ssh_tournament, "SSHExecutor", lambda _host: SimpleNamespace(run=run, scp_from=scp_from))
    monkeypatch.setattr(
        ssh_tournament, "load_remote_hosts", lambda _config: {"made-up": HostConfig("made-up", "made-up.invalid")})

    assert ssh_tournament.main([
        "--tiers", "D1-D3", "--games-per-matchup", "3", "--run-id", "test", "--retries", "1",
        "--output-root", str(tmp_path)]) == 0

    report = json.loads((tmp_path / "report_test.json").read_text())
    assert [pair["games_without_result"] for pair in report["matchup_stats"]] == [[], [1], [0, 1, 2]]
    assert report["summary"]["games_without_result"] == 4
    assert any("4 scheduled games have no result" in message for message in warnings)
