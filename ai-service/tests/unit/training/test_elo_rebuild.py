"""Rebuilding ratings from the match history, and refusing when it can't say who played."""

from __future__ import annotations

import contextlib
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from app.tournament.unified_elo_db import EloDatabase
from app.training import elo_rebuild
from app.training.elo_rebuild import rebuild_ratings
from app.training.elo_service import EloService

BOARD = ("square8", 2)
BEST = "ringrift_best_square8_2p"
SCRIPT = Path(__file__).parents[3] / "scripts" / "fix_elo_database.py"


@pytest.fixture(autouse=True)
def _any_file_is_a_model(monkeypatch):
    monkeypatch.setattr(EloService, "_validate_model_player_count", lambda *a, **k: (True, 2))


@pytest.fixture
def db(tmp_path):
    return tmp_path / "elo.db"


@pytest.fixture
def service(db):
    return EloService(db_path=db, enforce_single_writer=False, use_raft=False)


def query(path: Path, sql: str) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def change(path: Path, sql: str) -> None:
    conn = sqlite3.connect(path)
    conn.execute(sql)
    conn.commit()
    conn.close()


def ratings(path: Path) -> dict[tuple, tuple]:
    rows = query(path, "SELECT participant_id, board_type, num_players, rating, peak_rating, "
                       "games_played, wins, losses, draws FROM elo_ratings")
    return {row[:3]: (round(row[3], 6), round(row[4], 6), *row[5:]) for row in rows}


def query_header(path: Path) -> bytes:
    """The two bytes that are 2 in WAL mode."""
    return path.read_bytes()[18:20]


def content(path: Path) -> list[str]:
    conn = sqlite3.connect(path)
    try:
        return list(conn.iterdump())
    finally:
        conn.close()


def promote(service: EloService, folder: Path, model: str, name: str = BEST) -> None:
    for participant in (model, name):
        file = folder / f"{participant}.pth"
        file.write_bytes(model.encode() * 100)
        service.register_model(participant, *BOARD, model_path=str(file))


def test_a_rebuild_gives_the_ratings_of_the_service(db, service):
    """Also after 30 games, where the step size changes, and with a pinned player."""
    for number in range(40):
        service.record_match("m1", "m2", ["m1", "m2", None, "m1"][number % 4], *BOARD)
        service.record_match("m2", "random", "m2", *BOARD)
    before = ratings(db)
    change(db, "UPDATE elo_ratings SET rating = 1, games_played = 1")
    assert rebuild_ratings(db, apply=True).rated == 80
    after = ratings(db)
    assert after.pop(("random", *BOARD))[2:] == before.pop(("random", *BOARD))[2:] == (40, 0, 40, 0)
    assert after == before
    assert rebuild_ratings(db).changes == {}


def test_reused_names_are_exact_with_hashes(db, service, tmp_path):
    """The name stands for v1 first, then for v2. Each match says which one played."""
    promote(service, tmp_path, "v1")
    for _ in range(3):
        service.record_match(BEST, "m1", BEST, *BOARD)
    promote(service, tmp_path, "v2")
    for _ in range(2):
        service.record_match(BEST, "m1", "m1", *BOARD)
    before = ratings(db)
    assert before[("v1", *BOARD)][2:] == (3, 3, 0, 0)
    assert before[("v2", *BOARD)][2:] == before[(BEST, *BOARD)][2:] == (2, 0, 2, 0)
    change(db, "UPDATE elo_ratings SET rating = 1, games_played = 1, wins = 0, losses = 0")

    report = rebuild_ratings(db, apply=True)
    assert not report.refusals
    after = ratings(db)
    for name in ("v1", "v2", BEST, "m1"):
        assert after[(name, *BOARD)][0] == before[(name, *BOARD)][0]
        assert after[(name, *BOARD)][2:] == before[(name, *BOARD)][2:]


@pytest.mark.parametrize("name", [BEST, "canonical_square8_2p", "candidate_square8_2p:mcts:d2"])
def test_a_reused_name_without_a_hash_is_refused(db, service, name):
    service.record_match("m1", "m2", "m1", *BOARD)
    for _ in range(3):
        service.record_match(name, "m2", name, *BOARD)
    before = content(db)
    report = rebuild_ratings(db, apply=True)
    assert report.refusals == {f"{name} is a reused name, and its matches don't say which model played": 3}
    assert (report.refused, report.backup) == (3, None)
    assert content(db) == before
    assert [path.name for path in db.parent.iterdir() if "backup" in path.name] == []


def test_any_linked_name_without_a_hash_is_refused(db, service, tmp_path):
    promote(service, tmp_path, "v1", "champion")
    service.record_match("champion", "v1x", "champion", *BOARD)
    service.record_match("v1", "champion", "v1", *BOARD)
    change(db, "UPDATE match_history SET metadata = NULL")
    before = content(db)
    assert rebuild_ratings(db, apply=True).refusals == {
        "missing content_sha256 for champion": 2, "missing content_sha256 for v1": 1,
    }
    assert content(db) == before


def test_a_reused_name_with_a_search_method_is_refused(db, service, tmp_path):
    """The rating of champion:policy_only:d1 is one of two models, and no match says which."""
    service.record_match("plain:policy_only:d1", "m1", "m1", *BOARD)
    assert not rebuild_ratings(db).refusals
    promote(service, tmp_path, "v1", "champion")
    service.record_match("champion:policy_only:d1", "m1", "m1", *BOARD)
    promote(service, tmp_path, "v2", "champion")
    service.record_match("champion:policy_only:d1", "m1", "m1", *BOARD)
    before = content(db)
    assert rebuild_ratings(db, apply=True).refusals == {
        "missing content_sha256 for champion, and champion:policy_only:d1 is that model with a search method": 2
    }
    assert content(db) == before


def test_one_model_with_two_ratings_is_refused(db, service, tmp_path):
    """Links that contradict each other can lead the names of a model to different ratings."""
    promote(service, tmp_path, "v1", "champion")
    service.record_match("v1", "m1", "v1", *BOARD)
    service.record_match("champion", "m1", "champion", *BOARD)
    assert not rebuild_ratings(db).refusals
    change(db, "DELETE FROM participant_aliases")
    before = content(db)
    report = rebuild_ratings(db, apply=True)
    assert report.refusals == {"champion and v1 are one model, but have separate ratings": 2}
    assert report.refused == 2
    assert content(db) == before


def test_two_models_under_a_name_without_an_identity_are_refused(db, service):
    """merge_matches() doesn't bring identities, so only the matches show that the name was reused."""
    for number, model in enumerate(("A", "A", "B")):
        service.record_match("champion", "m1", "m1", *BOARD)
        change(db, f"""UPDATE match_history SET metadata = '{{"content_sha256": {{"champion": "{model}"}}}}'
                       WHERE rowid = {number + 1}""")
        assert bool(rebuild_ratings(db).refusals) == (model == "B")
    before = content(db)
    report = rebuild_ratings(db, apply=True)
    assert (report.refused, dict(report.refusals)) == (3, {"champion stands for 2 models in the history": 3})
    assert content(db) == before


@pytest.mark.parametrize("name", ["plain", "plain:policy_only:d1"])
def test_a_match_without_a_hash_is_refused_if_others_show_two_models(db, service, name):
    for hashed in ("A", "B"):
        service.record_match("plain", "candidate_x", "plain", *BOARD)
        change(db, f"""UPDATE match_history SET metadata = '{{"content_sha256": {{"plain": "{hashed}", "candidate_x": "C"}}}}'
                       WHERE rowid = (SELECT MAX(rowid) FROM match_history)""")
        service.record_match(name, "m1", "m1", *BOARD)
        assert bool(rebuild_ratings(db).refusals) == (hashed == "B")
    assert rebuild_ratings(db).refused == 2


def test_games_that_no_match_explains_are_not_dropped_silently(db, service):
    """Gauntlets raise ratings and game counts without saving matches."""
    for _ in range(2):
        service.record_match("m1", "m2", "m1", *BOARD)
    right = ratings(db)
    change(db, "UPDATE elo_ratings SET rating = 1700, games_played = 300 WHERE participant_id = 'm1'")
    change(db, "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played) "
               "VALUES ('imported', 'square8', 2, 1650, 40)")
    before = content(db)
    report = rebuild_ratings(db, apply=True)
    assert report.unexplained == {
        ("m1", *BOARD): "298 of 300 games are not in the match history",
        ("imported", *BOARD): "40 of 40 games are not in the match history",
    }
    assert (report.refusals, report.backup) == ({}, None)
    assert content(db) == before

    report = rebuild_ratings(db, apply=True, drop_unexplained=True)
    assert len(report.unexplained) == 2
    assert content(report.backup) == before
    assert ratings(db) == right


def test_games_of_the_model_a_name_stood_for_before_are_not_lost(db, service, tmp_path):
    promote(service, tmp_path, "v1")
    for _ in range(3):
        service.record_match(BEST, "m1", BEST, *BOARD)
    promote(service, tmp_path, "v2")
    service.record_match(BEST, "m1", "m1", *BOARD)
    change(db, f"UPDATE elo_ratings SET games_played = 3 WHERE participant_id = '{BEST}'")
    assert rebuild_ratings(db).unexplained == {}
    change(db, f"UPDATE elo_ratings SET games_played = 300 WHERE participant_id = '{BEST}'")
    assert set(rebuild_ratings(db).unexplained) == {(BEST, *BOARD)}


def test_a_rating_is_never_deleted_silently(db, service, tmp_path):
    """Its games are all from a gauntlet, but other names played more with the same models."""
    for version in ("v1", "v2"):
        promote(service, tmp_path, version)
        for _ in range(3):
            service.record_match(version, "m1", version, *BOARD)
    change(db, "DELETE FROM participant_aliases")
    change(db, f"DELETE FROM elo_ratings WHERE participant_id = '{BEST}'")
    change(db, "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played) "
               f"VALUES ('{BEST}', 'square8', 2, 1650, 4)")
    before = content(db)
    report = rebuild_ratings(db, apply=True)
    assert report.unexplained == {(BEST, *BOARD): "4 of 4 games are not in the match history"}
    assert content(db) == before


def test_a_start_that_no_match_explains_is_not_dropped_silently(db, service):
    service.record_match("m0", "m2", "m2", *BOARD)
    change(db, "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating) VALUES ('m1', 'square8', 2, 1800)")
    service.record_match("m1", "m2", "m1", *BOARD)
    report = rebuild_ratings(db, apply=True)
    assert report.unexplained == {("m1", *BOARD): "started at 1800, not at 1500"}
    assert report.backup is None


def test_the_copy_has_matches_saved_just_before_the_rebuild(db, service, monkeypatch):
    """Checking model files can take a while, and others can save matches until that is done."""
    service.record_match("m1", "m2", "m1", *BOARD)
    change(db, "UPDATE elo_ratings SET rating = 1800")
    replay, runs = elo_rebuild.write_transaction, []

    @contextlib.contextmanager
    def play_before_the_second(path):
        if path == db:
            service.record_match("m1", "m2", "m2", *BOARD)
            runs.append(content(db))
        with replay(path) as opened:
            yield opened

    monkeypatch.setattr(elo_rebuild, "write_transaction", play_before_the_second)
    assert content(rebuild_ratings(db, apply=True).backup) == runs[0]


def test_no_copy_stays_behind_after_an_error(db, service):
    service.record_match("m1", "m2", "m1", *BOARD)
    change(db, "UPDATE elo_ratings SET rating = 1800")
    before, replay, runs = content(db), elo_rebuild._replay, []

    def fail_the_second_time(*args):
        runs.append(args)
        if len(runs) == 2:
            raise sqlite3.OperationalError("disk full")
        return replay(*args)

    with pytest.MonkeyPatch.context() as patch, pytest.raises(sqlite3.OperationalError):
        patch.setattr(elo_rebuild, "_replay", fail_the_second_time)
        rebuild_ratings(db, apply=True)
    assert content(db) == before
    assert not list(db.parent.glob("*backup*"))


def test_matches_of_known_candidates_are_marked_but_not_rated(db, service, tmp_path):
    file = tmp_path / "candidate_x.pth"
    file.write_bytes(b"candidate")
    service.register_model("candidate_x", *BOARD, model_path=str(file))
    service.record_match("m1", "m2", "m1", *BOARD)
    service.record_match("candidate_x", "m1", "candidate_x", *BOARD)
    before = ratings(db)
    report = rebuild_ratings(db, apply=True, drop_unexplained=True)
    assert (report.rated, report.unrated, report.refusals) == (1, 1, {})
    assert report.unexplained == {("m1", *BOARD): "1 of 2 games are matches of candidates"}
    assert ratings(db)[("candidate_x", *BOARD)] == before[("candidate_x", *BOARD)]
    assert ratings(db)[("m1", *BOARD)][2:] == (1, 1, 0, 0)
    marked = query(db, "SELECT metadata FROM match_history WHERE metadata LIKE '%elo_unrated%'")
    assert len(marked) == 1
    assert "content_sha256" in json.loads(marked[0][0])


def test_the_mark_goes_when_a_match_can_be_rated(db, service):
    service.record_match("m1", "m2", "m1", *BOARD)
    change(db, """UPDATE match_history SET metadata = '{"a": 1, "elo_unrated": "unknown"}'""")
    rebuild_ratings(db, apply=True)
    assert query(db, "SELECT metadata FROM match_history") == [('{"a": 1}',)]


def test_a_report_lists_changes_and_leaves_the_database_alone(db, service):
    service.record_match("m1", "m2", "m1", *BOARD)
    right = ratings(db)
    change(db, "UPDATE elo_ratings SET rating = 1800 WHERE participant_id = 'm1'")
    for name, games in (("imported", 9), ("registered", 0)):
        change(db, "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played) "
                   f"VALUES ('{name}', 'square8', 2, 1700, {games})")
    before = content(db)
    report = rebuild_ratings(db)
    assert set(report.unexplained) == {("imported", *BOARD)}
    assert report.changes == {
        ("m1", *BOARD): ((1800, 1), (pytest.approx(right[("m1", *BOARD)][0]), 1)),
        ("imported", *BOARD): ((1700, 9), None),
    }
    assert content(db) == before

    report = rebuild_ratings(db, apply=True, drop_unexplained=True)
    assert content(report.backup) == before
    registered = ratings(db).pop(("registered", *BOARD))
    assert registered[0] == 1700
    assert set(ratings(db)) == {*right, ("registered", *BOARD)}


def test_a_database_that_no_program_has_open(db, service, tmp_path):
    """It is in WAL mode, but has no -wal and -shm files."""
    service.record_match("m1", "m2", "m1", *BOARD)
    assert query(db, "PRAGMA journal_mode = WAL") == [("wal",)]
    assert query(db, "PRAGMA wal_checkpoint(TRUNCATE)") == [(0, 0, 0)]
    db = Path(shutil.copy(db, tmp_path / "copy.db"))
    assert query_header(db) == b"\x02\x02"
    assert rebuild_ratings(db).rated == 1
    assert rebuild_ratings(db, apply=True).backup


def test_a_match_that_arrives_after_the_trial_can_still_refuse(db, service, monkeypatch):
    service.record_match("m1", "m2", "m1", *BOARD)
    change(db, "UPDATE elo_ratings SET rating = 1800")
    replay, runs = elo_rebuild._replay, []

    def replay_and_play(*args):
        report = replay(*args)
        runs.append(report)
        if len(runs) == 1:
            service.record_match(BEST, "m2", BEST, *BOARD)
            runs.append(content(db))
        return report

    monkeypatch.setattr(elo_rebuild, "_replay", replay_and_play)
    report = rebuild_ratings(db, apply=True)
    assert report.refusals
    assert content(db) == runs[1]
    assert not list(db.parent.glob("*backup*"))


def test_pinned_players_never_get_another_peak(tmp_path):
    db = tmp_path / "elo.db"
    database = EloDatabase(db)
    database.record_match_and_update(["model_v1", "random"], [0, 1], *BOARD, "t", game_id="g1")
    change(db, "UPDATE elo_ratings SET rating = 1500, peak_rating = 1500")
    rebuild_ratings(db, apply=True)
    pinned = elo_rebuild.get_pinned_baseline_rating("random")
    assert ratings(db)[("random", *BOARD)][:2] == (pinned, pinned)


def run_script(db: Path, *options: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--db", str(db), *options], capture_output=True, text=True, check=False
    )


def test_the_command(db, service):
    service.record_match("m1", "m2", "m1", *BOARD)
    change(db, "UPDATE elo_ratings SET rating = 1800 WHERE participant_id = 'm1'")
    before = content(db)
    trial = run_script(db, "--recalculate", "--dry-run")
    assert trial.returncode == 0, trial.stderr
    assert "m1 square8 2p: 1800.0 (1 games) -> 1524.0 (1 games)" in trial.stdout
    assert content(db) == before
    assert run_script(db, "--recalculate").returncode == 0
    assert ratings(db)[("m1", *BOARD)][0] == 1524


OPTIONS = [["--recalculate"], ["--fix-all"], ["--deduplicate", "--recalculate"], ["--add-game-ids", "--recalculate"]]


def play_twice_and_duplicate(tmp_path: Path, *names: str) -> Path:
    """Two matches, one of them saved twice, and one without a game id."""
    db = tmp_path / "elo.db"
    database = EloDatabase(db)
    for number in range(2):
        database.record_match_and_update([*names], [0, 1], *BOARD, "t", game_id=f"g{number}")
    change(db, "UPDATE match_history SET timestamp = 1000 * rowid")
    database.record_match_and_update([*names], [0, 1], *BOARD, "t", game_id="again")
    change(db, "UPDATE match_history SET timestamp = 1000, game_id = NULL WHERE game_id = 'again'")
    return db


@pytest.mark.parametrize("options", OPTIONS)
def test_the_command_refuses_before_it_changes_anything(tmp_path, options):
    db = play_twice_and_duplicate(tmp_path, BEST, "m1")
    before = content(db)
    done = run_script(db, *options)
    assert done.returncode == 1, done.stderr
    assert "REFUSED, nothing was changed" in done.stdout
    assert f"x {BEST} is a reused name" in done.stdout
    assert content(db) == before
    assert not list(tmp_path.glob("*backup*"))


def test_the_command_asks_before_it_drops_games(tmp_path):
    """Removing a duplicate lowers the number of games too."""
    db = play_twice_and_duplicate(tmp_path, "m1", "m2")
    before = content(db)
    done = run_script(db, "--fix-all")
    assert done.returncode == 1, done.stderr
    assert "m1 square8 2p: 1 of 3 games are not in the match history" in done.stdout
    assert "--drop-unexplained" in done.stdout
    assert content(db) == before

    trial = run_script(db, "--fix-all", "--drop-unexplained", "--dry-run")
    assert trial.returncode == 0, trial.stderr
    assert content(db) == before
    done = run_script(db, "--fix-all", "--drop-unexplained")
    assert done.returncode == 0, done.stderr
    assert ratings(db)[("m1", *BOARD)][2:] == (2, 2, 0, 0)
    change_line = next(line for line in done.stdout.splitlines() if line.startswith("  m1 square8"))
    assert change_line in trial.stdout
