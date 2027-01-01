"""A resumed tournament plays the scheduled games without a result, and counts every game exactly once."""

from __future__ import annotations

import contextlib
import itertools
import json
import random
import threading
from collections import Counter
from concurrent.futures import TimeoutError as FuturesTimeoutError

import pytest

from scripts import run_distributed_tournament as tournament

GAMES = 6


class Killed(BaseException):
    """Ends a run like a signal: nothing in the script handles it."""


class Games:
    """Made-up games. The first seat always wins. `crashing` and `killed_at` hold (tier, tier, game number)."""

    def __init__(self):
        self.played = []  # Every attempt that ended with a result or a crash
        self.rated = []
        self.seeds = {}
        self.crashing = set()
        self.killed_at = None

    def play(self, first, second, _board, seed, *, game_index, **_options):
        game = (*sorted((first, second)), game_index)
        if game == self.killed_at:
            raise Killed
        assert first == game[game_index % 2], "The seats change with every game number"
        self.played.append(game)
        self.seeds.setdefault(game, set()).add(seed)
        if game in self.crashing:
            raise RuntimeError("made up")
        game_id = f"{'-'.join(map(str, game))}#{len(self.played)}"
        return tournament.MatchResult(
            first, second, 1, 10, 0.1, "worker", game_id, "", seed, game_index, game_record={"game_id": game_id})


@pytest.fixture
def games(monkeypatch):
    games = Games()
    monkeypatch.setattr(tournament, "run_single_game", games.play)
    monkeypatch.setattr(tournament, "persist_match_to_unified_elo", lambda **result: games.rated.append(result))
    monkeypatch.setattr(tournament, "get_safe_max_workers", lambda workers: (workers, None))
    # Python's hash of a text differs from process to process
    different = itertools.count(1)
    monkeypatch.setattr(tournament, "hash", lambda _value: 1000 * next(different), raising=False)
    return games


def _runner(tmp_path, tiers=("D1", "D2"), number=GAMES, resume=False, **options):
    checkpoint = str(tmp_path / "checkpoint.json")
    defaults = {"max_workers": 1, "game_retries": 1, "output_dir": str(tmp_path), "checkpoint_path": checkpoint}
    runner = tournament.DistributedTournament(
        list(tiers), games_per_matchup=number, resume_file=checkpoint if resume else None, **defaults | options)
    runner.record_training_data = True
    runner.training_output_path = tmp_path / "training.jsonl"
    return runner


def _numbers(played):
    return [number for *_tiers, number in played]


def _saved(tmp_path):
    return json.loads((tmp_path / "checkpoint.json").read_text())


def _exported(tmp_path):
    path = tmp_path / "training.jsonl"
    return [json.loads(line)["game_id"] for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("saved_at_the_end", [True, False], ids=["run ended early", "run was killed"])
def test_only_games_without_a_result_are_played(games, tmp_path, saved_at_the_end):
    games.killed_at = ("D1", "D2", 3)
    first = _runner(tmp_path)
    with pytest.raises(Killed):
        first.run_matchup("D1", "D2")
    if saved_at_the_end:
        first._save_checkpoint()
    games.killed_at = None

    report = _runner(tmp_path, resume=True).run()

    assert _numbers(games.played) == list(range(GAMES))
    assert report["summary"]["total_games"] == len(games.rated) == GAMES
    assert report["head_to_head"]["D1"]["D2"] == "3-3-0"
    results = _saved(tmp_path)["matches"]
    assert [match["game_index"] for match in results] == list(range(GAMES))
    assert [match["seed"] - match["game_index"] for match in results] == [results[0]["seed"]] * GAMES
    assert _exported(tmp_path) == [match["game_id"] for match in results]
    assert {tier: stats["games_played"] for tier, stats in _saved(tmp_path)["tier_stats"].items()} == {
        "D1": GAMES, "D2": GAMES}


def test_the_seeds_of_a_matchup_stay_the_same_in_another_process(games, tmp_path):
    games.killed_at = ("D1", "D2", 3)
    first = _runner(tmp_path)
    with pytest.raises(Killed):
        first.run_matchup("D1", "D2")
    first._save_checkpoint()
    games.killed_at = None

    _runner(tmp_path, resume=True).run()

    assert len({match["seed"] - match["game_index"] for match in _saved(tmp_path)["matches"]}) == 1


def test_a_finished_tournament_plays_nothing_again(games, tmp_path):
    first = _runner(tmp_path, ("D1", "D2", "D3")).run()
    again = _runner(tmp_path, ("D1", "D2", "D3"), resume=True).run()

    assert len(games.played) == len(games.rated) == len(_exported(tmp_path)) == 3 * GAMES
    for part in ("summary", "rankings", "matchup_stats"):
        assert again[part] == first[part]


def test_crashed_games_get_another_chance(games, tmp_path):
    games.crashing = {("D1", "D2", 1), ("D1", "D2", 4)}
    assert _runner(tmp_path).run()["summary"]["errors"] == 2
    games.played.clear()
    games.crashing = {("D1", "D2", 4)}

    report = _runner(tmp_path, resume=True).run()

    assert _numbers(games.played) == [1, 4]
    assert report["summary"]["total_games"] == len(games.rated) == GAMES - 1
    assert report["summary"]["errors"] == report["matchup_stats"][0]["errors"] == 1
    assert _saved(tmp_path)["completed_matchups"] == [["D1", "D2"]]


def test_a_matchup_in_which_every_game_crashed_is_played_again(games, tmp_path):
    games.crashing = {("D1", "D2", number) for number in range(GAMES)}
    assert _runner(tmp_path).run()["summary"]["errors"] == GAMES
    games.crashing = set()

    report = _runner(tmp_path, resume=True).run()

    assert report["summary"]["total_games"] == len(games.rated) == GAMES
    assert report["summary"]["errors"] == 0
    assert all(len(seeds) == 1 for seeds in games.seeds.values())


def test_a_game_is_saved_then_rated_then_exported(games, tmp_path, monkeypatch):
    """Whatever ends the run in between, a resume neither rates nor exports the game a second time."""
    at_rating = []
    monkeypatch.setattr(
        tournament, "persist_match_to_unified_elo",
        lambda **_result: at_rating.append((len(_saved(tmp_path)["matches"]), len(_exported(tmp_path)))))

    _runner(tmp_path).run()

    assert at_rating == [(number + 1, number) for number in range(GAMES)]


def test_games_are_rated_although_their_export_fails(games, tmp_path):
    (tmp_path / "training.jsonl").mkdir()

    with pytest.raises(RuntimeError, match=f"{3 * GAMES} games are missing from the training file"):
        _runner(tmp_path, ("D1", "D2", "D3")).run()

    assert len(_saved(tmp_path)["matches"]) == len(games.rated) == 3 * GAMES
    assert len(list(tmp_path.glob("report_*.json"))) == 1
    (tmp_path / "training.jsonl").rmdir()
    _runner(tmp_path, ("D1", "D2", "D3"), resume=True).run()
    assert len(games.rated) == 3 * GAMES


@pytest.mark.parametrize("failing", range(1, 9))
def test_a_result_that_could_not_be_saved_does_not_count(games, tmp_path, monkeypatch, failing):
    """The game is played again by a resume, so it may not be rated or saved with a later game."""
    tiers = ("D1", "D2", "D3")
    games.crashing = {("D1", "D2", 0), ("D1", "D3", 2), *(("D2", "D3", number) for number in range(GAMES))}
    _runner(tmp_path, tiers, max_workers=2).run()
    games.crashing = set()
    attempts = itertools.count(1)
    save = tournament.atomic_write

    def save_or_fail(path):
        if next(attempts) == failing:
            raise OSError("No space left on device")
        return save(path)

    with monkeypatch.context() as patched:
        patched.setattr(tournament, "atomic_write", save_or_fail)
        with contextlib.suppress(OSError):  # The last save of a run isn't part of a matchup
            _runner(tmp_path, tiers, max_workers=2, resume=True).run()

    saved = _saved(tmp_path)
    assert len(saved["matches"]) == len(games.rated) == len(_exported(tmp_path))
    assert sum(stats["games_played"] for stats in saved["tier_stats"].values()) == 2 * len(saved["matches"])
    assert sum(saved["errors"].values()) == 3 * GAMES - len(saved["matches"])
    report = _runner(tmp_path, tiers, resume=True).run()
    assert report["summary"]["total_games"] == len(games.rated) == len(set(_exported(tmp_path))) == 3 * GAMES
    assert report["summary"]["errors"] == 0


def test_only_the_result_that_could_not_be_saved_is_taken_back(games, tmp_path, monkeypatch):
    attempts = itertools.count()
    save = tournament.atomic_write

    def save_or_fail(path):
        if next(attempts) == 2:
            raise OSError("No space left on device")
        return save(path)

    monkeypatch.setattr(tournament, "atomic_write", save_or_fail)
    _runner(tmp_path, ("D1", "D2", "D3")).run()

    saved = _saved(tmp_path)
    assert _numbers(games.played[:3]) == [0, 1, 2], "The third game is the one that isn't saved"
    assert [match["game_id"] for match in saved["matches"]] == _exported(tmp_path)
    assert len(saved["matches"]) == len(games.rated) == 2 + 2 * GAMES
    assert saved["errors"] == {}, "No game crashed"


def test_half_a_line_in_the_training_file_spoils_no_other_game(games, tmp_path):
    games.crashing = {("D1", "D2", 1)}
    _runner(tmp_path).run()
    games.crashing = set()
    lines = (tmp_path / "training.jsonl").read_text()
    (tmp_path / "training.jsonl").write_text(lines + '{"game_id": "ha')

    _runner(tmp_path, resume=True).run()

    first, half, last = (tmp_path / "training.jsonl").read_text().rpartition('{"game_id": "ha\n')
    assert first == lines
    assert half
    assert json.loads(last)["game_id"].startswith("D1-D2-1")


def test_only_a_new_tournament_replaces_the_training_file(games, tmp_path):
    _runner(tmp_path).run()
    first = _exported(tmp_path)
    _runner(tmp_path).run()

    assert len(_exported(tmp_path)) == GAMES
    assert not set(first) & set(_exported(tmp_path))


@pytest.mark.parametrize("seed", range(20))
def test_any_number_of_crashes_and_interruptions_counts_right(games, tmp_path, seed):
    chance = random.Random(seed)
    schedule = [("D1", "D2", number) for number in range(GAMES)]
    for run in range(8):
        games.crashing = set(chance.sample(schedule, chance.randint(0, GAMES)))
        games.killed_at = chance.choice([None, *schedule])
        runner = _runner(tmp_path, resume=run > 0)
        with contextlib.suppress(Killed):
            runner.run_matchup("D1", "D2")
        if not (tmp_path / "checkpoint.json").exists():
            runner._save_checkpoint()

        finished = {(m["tier_a"], m["tier_b"], m["game_index"]) for m in _saved(tmp_path)["matches"]}
        assert len(games.rated) == len(_saved(tmp_path)["matches"]) == len(finished)
        assert _saved(tmp_path)["errors"].get("D1_vs_D2", 0) == len(set(games.played) - finished)

    games.crashing, games.killed_at = set(), None
    report = _runner(tmp_path, resume=True).run()
    assert report["summary"]["total_games"] == len(games.rated) == GAMES
    assert all(len(seeds) == 1 for seeds in games.seeds.values())
    assert len(_exported(tmp_path)) == len(set(_exported(tmp_path))) == GAMES
    assert report["summary"]["errors"] == 0


def test_games_that_finish_after_a_timeout_are_not_played_again(games, tmp_path, monkeypatch):
    hangs, released, workers = threading.Event(), threading.Event(), []

    def play(*args, game_index, **options):
        if game_index == 2 and not released.is_set():
            workers.append(threading.current_thread())
            hangs.set()
            released.wait(timeout=30)
        return games.play(*args, game_index=game_index, **options)

    def time_out(_futures, timeout):
        assert hangs.wait(timeout=30)
        raise FuturesTimeoutError

    with monkeypatch.context() as patched:
        patched.setattr(tournament, "run_single_game", play)
        patched.setattr(tournament, "as_completed", time_out)
        try:
            assert _runner(tmp_path).run()["summary"]["total_games"] == 2
        finally:
            released.set()
            workers[0].join(timeout=30)
        assert not workers[0].is_alive()

    report = _runner(tmp_path, resume=True).run()

    assert report["summary"]["total_games"] == len(games.rated) == GAMES
    assert _numbers(games.played) == list(range(GAMES))


def test_several_workers_save_every_game(games, tmp_path):
    tiers = ("D1", "D2", "D3", "D4", "D5")
    games.crashing = {("D1", "D2", 0), ("D3", "D5", 5)}
    _runner(tmp_path, tiers, max_workers=4).run()
    games.crashing = set()

    report = _runner(tmp_path, tiers, max_workers=4, resume=True).run()

    saved = Counter((m["tier_a"], m["tier_b"], m["game_index"]) for m in _saved(tmp_path)["matches"])
    assert len(saved) == report["summary"]["total_games"] == len(games.rated) == 10 * GAMES
    assert len(set(_exported(tmp_path))) == len(_exported(tmp_path)) == 10 * GAMES
    assert set(saved.values()) == {1}
    assert report["summary"]["errors"] == 0


def test_an_interrupted_save_keeps_the_last_checkpoint(games, tmp_path, monkeypatch):
    runner = _runner(tmp_path)
    runner._save_checkpoint()
    before = _saved(tmp_path)

    def dump(_data, file, **_options):
        file.write('{"tournament_id": ')
        raise Killed

    monkeypatch.setattr(tournament.json, "dump", dump)
    with pytest.raises(Killed):
        runner._save_checkpoint()
    assert _saved(tmp_path) == before


def test_a_resume_through_a_link_updates_the_checkpoint_itself(games, tmp_path):
    games.crashing = {("D1", "D2", 1)}
    _runner(tmp_path, checkpoint_path=str(tmp_path / "real.json")).run()
    games.crashing = set()
    (tmp_path / "checkpoint.json").symlink_to("real.json")

    _runner(tmp_path, resume=True).run()

    assert (tmp_path / "checkpoint.json").is_symlink()
    assert len(json.loads((tmp_path / "real.json").read_text())["matches"]) == GAMES


def test_the_schedule_comes_from_the_checkpoint(games, tmp_path, caplog):
    """The options of the command have defaults, so a resume without them asks for other tiers and more games."""
    games.crashing = {("D1", "D2", 1)}
    _runner(tmp_path, number=2).run()
    games.crashing = set()

    runner = _runner(tmp_path, ("D1", "D2", "D3"), 50, resume=True, board_type=tournament.BoardType.SQUARE19)
    report = runner.run()

    assert report["summary"]["total_games"] == 2
    assert report["config"]["games_per_matchup"] == 2
    assert report["config"]["tiers"] == ["D1", "D2"]
    assert report["config"]["board_type"] == "square8"
    for option in ("tiers", "games per matchup", "board"):
        assert f"{option} of the checkpoint" in caplog.text


def test_the_command_checks_the_networks_of_the_resumed_tournament(games, tmp_path, monkeypatch):
    _runner(tmp_path, think_time_scale=0.5, nn_model_id="made-up").run()
    checked = []
    monkeypatch.setattr(
        tournament, "_preflight_neural_checkpoints", lambda *args, **options: checked.append((*args, options)))
    monkeypatch.setenv("RINGRIFT_REQUIRE_NEURAL_NET", "0")  # The command changes it
    monkeypatch.setattr("sys.argv", [
        "run_distributed_tournament.py", "--resume", str(tmp_path / "checkpoint.json"), "--board", "square19",
        "--output-dir", str(tmp_path), "--require-neural-net"])

    tournament.main()

    options = {"nn_model_id": "made-up", "think_time_scale": 0.5}
    assert checked == [(["D1", "D2"], tournament.BoardType.SQUARE8, options)]


def _old_checkpoint(tmp_path, numbers, **changes):
    """A checkpoint with these game numbers, in this order."""
    runner = _runner(tmp_path)
    for position, number in enumerate(numbers):
        runner.state.matches.append(tournament.MatchResult(
            "D1", "D2", 1 if position % 2 else 2, 10, 0.1, "worker", f"old-{position}", "",
            seed=100 + (number or 0), game_index=number))
    data = runner.state.to_dict() | changes
    (tmp_path / "checkpoint.json").write_text(json.dumps(data))


def test_the_first_result_counts_if_a_checkpoint_holds_a_game_twice(games, tmp_path, caplog):
    _old_checkpoint(tmp_path, [0, 1, 2, 0, 1, 2, 3], errors={"D1_vs_D2": 5})

    report = _runner(tmp_path, resume=True).run()

    assert _numbers(games.played) == [4, 5]
    assert report["summary"]["total_games"] == GAMES
    assert report["summary"]["errors"] == 0
    assert [m["game_id"] for m in _saved(tmp_path)["matches"]][:4] == ["old-0", "old-1", "old-2", "old-6"]
    assert _saved(tmp_path)["tier_stats"]["D1"]["games_played"] == GAMES
    assert "old-3, old-4, old-5" in caplog.text


def test_missing_seeds_come_from_any_saved_result(games, tmp_path):
    _old_checkpoint(tmp_path, [3, 5])

    _runner(tmp_path, resume=True).run()

    assert games.seeds == {("D1", "D2", number): {100 + number} for number in (0, 1, 2, 4)}


def test_there_are_no_more_errors_than_games_without_a_result(games, tmp_path):
    """A resume that played finished games again could count a crash of a game that had a result."""
    _old_checkpoint(tmp_path, range(GAMES), errors={"D1_vs_D2": 1})

    report = _runner(tmp_path, resume=True).run()

    assert games.played == []
    assert report["summary"]["errors"] == 0


@pytest.mark.parametrize(("results", "played"), [(4, [4, 5]), (GAMES, []), (GAMES + 2, [])])
def test_results_without_a_game_number_count_in_the_order_they_were_saved(games, tmp_path, caplog, results, played):
    _old_checkpoint(tmp_path, [None] * results)
    data = _saved(tmp_path)
    for match in data["matches"]:
        del match["game_index"], match["seed"]
    (tmp_path / "checkpoint.json").write_text(json.dumps(data))

    report = _runner(tmp_path, resume=True).run()

    assert _numbers(games.played) == played
    assert report["summary"]["total_games"] == GAMES
    assert "no game number" in caplog.text


def test_a_tier_that_is_listed_twice_counts_once(games, tmp_path):
    games.crashing = {("D1", "D2", 0)}

    report = _runner(tmp_path, ("D1", "D1", "D2")).run()

    assert report["summary"]["total_games"] == GAMES - 1
    assert report["summary"]["errors"] == 1
    assert len(report["matchup_stats"]) == 1
