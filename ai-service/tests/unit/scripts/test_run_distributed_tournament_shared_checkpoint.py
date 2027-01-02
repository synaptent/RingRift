"""Two processes never use one tournament checkpoint at the same time, and an SSH retry plays only what is missing."""

from __future__ import annotations

import fcntl
import itertools
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.distributed.hosts import HostConfig
from scripts import (
    run_distributed_tournament as tournament,
    run_ssh_distributed_tournament as ssh_tournament,
)
from scripts.lib.resilience import is_network_error

GAMES = 4

starts_processes = pytest.mark.timeout(120)  # Slow on a busy computer

# Plays made-up games. Before the game with the number in the first argument it waits for a line of input.
OTHER_PROCESS = """
import os, sys
from scripts import run_distributed_tournament as tournament

wait_before, helper = int(sys.argv.pop(1)), sys.argv.pop(1)

def play(first, second, _board, seed, *, game_index, **_options):
    if game_index == wait_before:
        if helper == "helper" and os.fork() == 0:
            sys.stdin.read()  # Lives until the test ends, as helper processes of an AI can after a kill
            os._exit(0)
        print("waits", flush=True)
        sys.stdin.readline()
    return tournament.MatchResult(first, second, 1, 10, 0.1, "other", f"other-{game_index}", "", seed, game_index)

tournament.run_single_game = play
tournament.persist_match_to_unified_elo = lambda **_result: None
tournament.main()
"""


class Killed(BaseException):
    pass


@pytest.fixture
def games(monkeypatch):
    """Made-up games. `kill_before` holds game numbers at which the process dies, each of them once."""
    games = SimpleNamespace(played=[], rated=[], kill_before=[])

    def play(first, second, _board, seed, *, game_index, **_options):
        if game_index in games.kill_before:
            games.kill_before.remove(game_index)
            raise Killed
        games.played.append(game_index)
        return tournament.MatchResult(
            first, second, 1, 10, 0.1, "this", f"this-{game_index}", "", seed, game_index, game_record={"game": game_index})

    monkeypatch.setattr(tournament, "run_single_game", play)
    monkeypatch.setattr(tournament, "persist_match_to_unified_elo", lambda **result: games.rated.append(result))
    # pytest before 9.2 reuses the folder of a passed test, and a path in here counts as locked already
    monkeypatch.setattr(tournament, "_checkpoint_locks", {})
    return games


@pytest.fixture
def messages(monkeypatch):
    """What the tournament logs. `on_wait` is called once it waits."""
    messages = SimpleNamespace(logged=[], on_wait=lambda: None)

    def log(message, *_args):
        messages.logged.append(str(message))
        if "Waiting" in str(message):
            messages.on_wait()

    for level in ("info", "warning", "error"):
        monkeypatch.setattr(tournament.logger, level, log)
    return messages


def _options(tmp_path, *options):
    return ["--tiers", "D1,D2", "--games-per-matchup", str(GAMES), "--workers", "1", "--skip-replay-db",
            "--output-dir", str(tmp_path), *map(str, options)]


@pytest.fixture
def other_process(tmp_path):
    """Start a tournament in another process and return once it waits before a game."""
    processes = []

    def start(*options, wait_before=1, helper=False):
        process = subprocess.Popen(
            [sys.executable, "-c", OTHER_PROCESS, str(wait_before), "helper" if helper else "alone",
             *_options(tmp_path, *options)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=tournament.PROJECT_ROOT,
            env=os.environ | {"PYTHONPATH": tournament.PROJECT_ROOT})
        processes.append(process)
        assert any(line == "waits\n" for line in process.stdout), "It has to reach the game"
        return process

    yield start
    for process in processes:
        process.kill()
        process.stdin.close()  # Ends the helper as well
        process.wait()
        process.stdout.close()


def _run(monkeypatch, tmp_path, *options):
    monkeypatch.setattr(sys, "argv", ["run_distributed_tournament.py", *_options(tmp_path, *options)])
    tournament.main()


def _workers(checkpoint):
    """Which process played a game, by game number."""
    matches = json.loads(checkpoint.read_text())["matches"]
    assert len({m["game_index"] for m in matches}) == len(matches)
    return {m["game_index"]: m["worker"] for m in matches}


def _files(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.suffix != ".lock"}


def _can_be_locked(path):
    """Ask another process, because a process never conflicts with its own locks."""
    code = "import fcntl, sys; fcntl.lockf(open(sys.argv[1], 'a'), fcntl.LOCK_EX | fcntl.LOCK_NB)"
    return subprocess.run([sys.executable, "-c", code, str(path)], stderr=subprocess.DEVNULL).returncode == 0


@starts_processes
@pytest.mark.parametrize("how", ["same path", "link", "relative path", "into another file", "before the first save"])
def test_a_resume_waits_for_the_process_that_uses_the_checkpoint(
        games, messages, tmp_path, monkeypatch, other_process, how):
    checkpoint, resumed, options = tmp_path / "checkpoint.json", tmp_path / "checkpoint.json", []
    if how == "link":
        resumed = tmp_path / "link.json"
        resumed.symlink_to("checkpoint.json")
    elif how == "relative path":
        monkeypatch.chdir(tmp_path)
        resumed = Path("checkpoint.json")
    elif how == "into another file":
        options = ["--output-checkpoint", tmp_path / "another.json"]
    elif how == "before the first save":
        options = ["--output-checkpoint", checkpoint]
    first = other_process("--output-checkpoint", checkpoint, wait_before=0 if how == "before the first save" else 1)
    assert checkpoint.exists() == (how != "before the first save")

    def let_go():
        if how == "into another file":
            assert _can_be_locked(tmp_path / "another.json.lock"), "Two runs with swapped files would block each other"
        first.communicate("\n", timeout=60)

    messages.on_wait = let_go
    _run(monkeypatch, tmp_path, "--resume", resumed, *options)

    assert first.returncode == 0, "The first process has to end before the second one goes on"
    assert games.played == games.rated == []
    saved = tmp_path / "another.json" if how == "into another file" else checkpoint
    assert _workers(saved) == dict.fromkeys(range(GAMES), "other")


@starts_processes
@pytest.mark.parametrize("resume", [False, True], ids=["new tournament", "resume of another tournament"])
def test_a_run_ends_at_once_if_it_would_replace_a_checkpoint_in_use(
        games, messages, tmp_path, monkeypatch, other_process, resume):
    options = ["--output-checkpoint", tmp_path / "checkpoint.json", "--output-report", tmp_path / "report.json",
               "--record-training-data", "--training-output", tmp_path / "training.jsonl"]
    (tmp_path / "report.json").write_text("an earlier report")
    (tmp_path / "training.jsonl").write_text("earlier games\n")
    first = other_process("--output-checkpoint", tmp_path / "checkpoint.json")
    if resume:
        shutil.copy(tmp_path / "checkpoint.json", tmp_path / "another.json")
        options += ["--resume", tmp_path / "another.json"]

    before = _files(tmp_path)

    with pytest.raises(SystemExit, match="another process is using the checkpoint") as refusal:
        _run(monkeypatch, tmp_path, *options)

    assert refusal.value.code not in (None, 0)
    assert _files(tmp_path) == before
    assert games.played == games.rated == []
    assert not any("Waiting" in message for message in messages.logged)
    first.communicate("\n", timeout=60)
    assert _workers(tmp_path / "checkpoint.json") == dict.fromkeys(range(GAMES), "other")


@pytest.fixture
def one_game_saved(games, tmp_path, monkeypatch):
    """The checkpoint of a killed tournament that had finished its first game."""
    checkpoint = tmp_path / "old.json"
    games.kill_before = [1]
    with monkeypatch.context() as killed, pytest.raises(Killed):
        killed.setattr(tournament, "_checkpoint_locks", {}, raising=False)  # They end with the killed process
        _run(killed, tmp_path, "--output-checkpoint", checkpoint)
    assert _workers(checkpoint) == {0: "this"}
    games.played.clear()
    games.rated.clear()
    return checkpoint


@starts_processes
def test_the_same_resume_into_another_file_ends_before_it_waits(
        games, messages, tmp_path, monkeypatch, other_process, one_game_saved):
    options = ["--resume", one_game_saved, "--output-checkpoint", tmp_path / "new.json"]
    first = other_process(*options, wait_before=2)
    before = _files(tmp_path)
    messages.on_wait = lambda: first.communicate("\n", timeout=60)

    with pytest.raises(SystemExit, match="another process is using the checkpoint"):
        _run(monkeypatch, tmp_path, *options)

    assert first.poll() is None, "It must not wait for the first process"
    assert _files(tmp_path) == before
    assert games.played == games.rated == []
    first.communicate("\n", timeout=60)
    assert _workers(tmp_path / "new.json") == {0: "this", 1: "other", 2: "other", 3: "other"}


@starts_processes
@pytest.mark.parametrize("replaces", [False, True], ids=["new file", "replaces an earlier file"])
def test_the_same_resume_into_another_file_started_at_the_same_time_keeps_the_results(
        games, messages, tmp_path, monkeypatch, other_process, one_game_saved, replaces):
    options = ["--resume", one_game_saved, "--output-checkpoint", tmp_path / "new.json"]
    if replaces:
        shutil.copy(one_game_saved, tmp_path / "new.json")
    lock, processes = fcntl.lockf, []

    def lock_after_the_other_process(file, *flags):
        if file.name.endswith("old.json.lock") and not processes:
            processes.append(other_process(*options, wait_before=2))
        return lock(file, *flags)

    monkeypatch.setattr(fcntl, "lockf", lock_after_the_other_process)
    messages.on_wait = lambda: processes[0].communicate("\n", timeout=60)

    with pytest.raises(SystemExit, match="another process is using the checkpoint"):
        _run(monkeypatch, tmp_path, *options)

    assert processes[0].returncode == 0
    assert _workers(tmp_path / "new.json") == {0: "this", 1: "other", 2: "other", 3: "other"}
    assert games.played == games.rated == []


@starts_processes
def test_a_resume_into_another_file_uses_both_files(tmp_path, other_process):
    first = other_process("--output-checkpoint", tmp_path / "old.json")
    before = (tmp_path / "old.json").read_bytes()
    first.kill()
    first.wait()

    other_process("--resume", tmp_path / "old.json", "--output-checkpoint", tmp_path / "new.json", wait_before=2)

    assert not _can_be_locked(tmp_path / "old.json.lock")
    assert not _can_be_locked(tmp_path / "new.json.lock")
    assert (tmp_path / "old.json").read_bytes() == before


@starts_processes
def test_a_file_that_is_named_in_two_ways_stays_locked(games, tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.json"
    (tmp_path / "link.json").symlink_to("checkpoint.json")
    _run(monkeypatch, tmp_path, "--output-checkpoint", checkpoint)

    _run(monkeypatch, tmp_path, "--resume", tmp_path / "link.json", "--output-checkpoint", checkpoint)

    assert sorted(path.name for path in tmp_path.glob("*.lock")) == ["checkpoint.json.lock"]
    assert not _can_be_locked(tmp_path / "checkpoint.json.lock")
    assert games.played == list(range(GAMES))


@starts_processes
def test_a_run_waits_no_longer_than_its_limit_and_a_killed_process_is_not_waited_for(
        games, messages, tmp_path, monkeypatch, other_process):
    folder = tmp_path / "ssh_shards"  # The name of the remote folder may not make this a network error
    first = other_process("--output-checkpoint", folder / "checkpoint.json", helper=True)
    before = (folder / "checkpoint.json").read_bytes()

    started = time.monotonic()
    with pytest.raises(SystemExit, match="another process is using the checkpoint") as refusal:
        _run(monkeypatch, tmp_path, "--resume", folder / "checkpoint.json", "--tournament-timeout", "1")
    assert time.monotonic() - started >= 1
    assert refusal.value.code not in (None, 0)
    assert not is_network_error(str(refusal.value))
    assert any(str(folder / "checkpoint.json") in message for message in messages.logged)
    assert (folder / "checkpoint.json").read_bytes() == before
    assert games.played == games.rated == []

    first.kill()
    first.wait()
    _run(monkeypatch, tmp_path, "--resume", folder / "checkpoint.json", "--tournament-timeout", "30")
    assert _workers(folder / "checkpoint.json") == {0: "other", 1: "this", 2: "this", 3: "this"}


@pytest.mark.parametrize("name", ["mistyped.json", "mistyped/checkpoint.json"])
def test_a_resume_without_a_checkpoint_says_that_it_starts_a_new_tournament(
        games, messages, tmp_path, monkeypatch, name):
    _run(monkeypatch, tmp_path, "--resume", tmp_path / name)

    assert any(name in message and "new tournament" in message for message in messages.logged)
    assert games.played == list(range(GAMES))
    assert not (tmp_path / "mistyped").exists()


def test_a_checkpoint_in_a_read_only_folder_can_be_resumed(games, tmp_path, monkeypatch):
    folder = tmp_path / "archive"
    _run(monkeypatch, tmp_path, "--output-checkpoint", folder / "checkpoint.json")
    tournament._checkpoint_locks.clear()
    (folder / "checkpoint.json.lock").unlink()
    folder.chmod(0o500)
    try:
        _run(monkeypatch, tmp_path, "--resume", folder / "checkpoint.json",
             "--output-checkpoint", tmp_path / "checkpoint.json")
    finally:
        folder.chmod(0o700)

    assert _workers(tmp_path / "checkpoint.json") == dict.fromkeys(range(GAMES), "this")
    assert games.played == list(range(GAMES))


@pytest.fixture
def computer(monkeypatch, tmp_path, games):
    """One made-up computer. It runs the commands in this process, with a folder of its own."""
    computer = SimpleNamespace(folder=tmp_path / "computer", commands=[], lost_answers=0)
    computer.folder.mkdir()

    def run(command, timeout):
        words = shlex.split(command)
        if words[0] == "mkdir":
            (computer.folder / words[-1]).mkdir(parents=True, exist_ok=True)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        computer.commands.append(words)
        with monkeypatch.context() as remote:
            remote.chdir(computer.folder)
            remote.setattr(sys, "argv", [*words[1:], "--skip-replay-db"])
            try:
                tournament.main()
            except Killed:
                return SimpleNamespace(returncode=255, stdout="", stderr="Broken pipe")
            except OSError as error:
                return SimpleNamespace(returncode=1, stdout="", stderr=f"OSError: {error}")
        if computer.lost_answers:
            computer.lost_answers -= 1
            (computer.folder / words[words.index("--output-report") + 1]).unlink()
            return SimpleNamespace(returncode=255, stdout="", stderr="Broken pipe")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def scp_from(remote, local, timeout):
        shutil.copy(remote, local)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(ssh_tournament, "SSHExecutor", lambda _host: SimpleNamespace(run=run, scp_from=scp_from))
    monkeypatch.setattr(ssh_tournament, "exponential_backoff_delay", lambda *_args, **_options: 0)
    monkeypatch.setattr(ssh_tournament, "resolve_remote_path", lambda _host, path: str(computer.folder / path))
    monkeypatch.setattr(
        ssh_tournament, "load_remote_hosts", lambda _config: {"made-up": HostConfig("made-up", "made-up.invalid")})
    return computer


def _run_over_ssh(tmp_path, *options):
    """Return the numbers of the games in the combined result."""
    assert ssh_tournament.main([
        "--tiers", "D1-D2", "--games-per-matchup", str(GAMES), "--run-id", "test",
        "--output-root", str(tmp_path / "local"), *options]) == 0
    return Counter(
        m["game_index"] for m in json.loads((tmp_path / "local" / "tournament_test.json").read_text())["matches"])


@pytest.mark.parametrize("trouble", ["killed at the start", "killed halfway", "answer lost", "last save failed"])
def test_an_ssh_retry_plays_only_what_is_missing(games, computer, tmp_path, monkeypatch, trouble):
    if trouble == "killed at the start":
        games.kill_before = [0]
    elif trouble == "killed halfway":
        games.kill_before = [2]
    elif trouble == "answer lost":
        computer.lost_answers = 1
    else:
        save, saves = tournament.atomic_write, itertools.count()

        def save_or_fail(path):
            if next(saves) == GAMES:  # After one save for every game
                raise OSError("No space left on device")
            return save(path)

        monkeypatch.setattr(tournament, "atomic_write", save_or_fail)

    combined = _run_over_ssh(tmp_path)

    command = computer.commands[-1]
    assert computer.commands == [command, command]
    assert (computer.folder / command[command.index("--output-report") + 1]).exists()
    assert combined == Counter(range(GAMES))
    assert games.played == list(range(GAMES))
    assert len(games.rated) == GAMES


def test_a_new_ssh_tournament_never_uses_results_of_an_earlier_one(games, computer, tmp_path):
    folders = []
    for _ in range(2):
        assert _run_over_ssh(tmp_path) == Counter(range(GAMES))
        folders.append(json.loads((tmp_path / "local" / "manifest.json").read_text())["remote_run_dir"])

    assert games.played == 2 * list(range(GAMES))
    assert folders[0] != folders[1]
    for folder in folders:
        assert (computer.folder / folder / "D1_vs_D2.checkpoint.json").exists()


@pytest.mark.parametrize("limit, warned", [("21600", False), ("3600", True)])
def test_the_ssh_script_warns_if_a_retry_may_not_fit_its_job_limit(
        games, computer, tmp_path, monkeypatch, limit, warned):
    warnings = []
    monkeypatch.setattr(ssh_tournament.logger, "warning", warnings.append)

    _run_over_ssh(tmp_path, "--job-timeout-sec", limit)

    assert any("--job-timeout-sec" in message for message in warnings) == warned


def test_the_ssh_script_says_where_the_results_of_a_failed_matchup_are(games, computer, tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(ssh_tournament.logger, "error", errors.append)
    games.kill_before = [1]

    assert not _run_over_ssh(tmp_path, "--retries", "1", "--no-reassign-failed-jobs")

    folder = json.loads((tmp_path / "local" / "manifest.json").read_text())["remote_run_dir"]
    assert any(f"{folder}/D1_vs_D2.checkpoint.json" in message for message in errors)
