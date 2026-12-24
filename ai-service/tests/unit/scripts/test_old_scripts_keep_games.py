"""Old clean-up and collection scripts must keep every game. Made-up files only."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
OLD = time.time() - 30 * 86400


def _run(script: str, *args: object, cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    program = sys.executable if script.endswith(".py") else shutil.which("bash")
    return subprocess.run(
        [program, str(SCRIPTS / script), *map(str, args)],
        cwd=cwd,
        env=os.environ | (env or {}),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _tool(folder: Path, name: str, text: str) -> None:
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(text)
    (folder / name).chmod(0o755)


def _database(path: Path, rows: list[tuple], extra: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, created_at TEXT,"
            f" winner INTEGER, termination_reason TEXT, total_moves INTEGER, source TEXT{extra})"
        )
        db.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER)")
        for game_id, created_at, reason in rows:
            db.execute(
                "INSERT INTO games (game_id, board_type, num_players, created_at, winner, termination_reason,"
                " total_moves, source) VALUES (?, 'square8', 2, ?, 1, ?, 9, 'test')",
                (game_id, created_at, reason),
            )
            db.execute("INSERT INTO game_moves VALUES (?, 0)", (game_id,))
        db.commit()
    return path


def _contents(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


GAMES = [
    ("old", "2025-12-01", "status:completed:elimination"),
    ("late", "2026-02-01", "timeout"),
    ("odd", "2026-02-02", None),
    ("fine", "2026-02-03", "territory"),
]


# --- Reports -----------------------------------------------------------------------------


def test_timeout_and_victory_reports_change_nothing(tmp_path: Path) -> None:
    _database(tmp_path / "a.db", GAMES)
    records = [{"termination_reason": "TIMEOUT"}, {"result": {"termination_reason": "timeout"}}, {"result": 2}, [1]]
    (tmp_path / "b.jsonl").write_text("\n".join(map(json.dumps, records)) + '\n\n{"unfinished')
    before = _contents(tmp_path)

    timeouts = _run("filter_timeout_games.py", "--local", "--data-dir", tmp_path, cwd=tmp_path)
    assert timeouts.returncode == 0, timeouts.stderr
    assert "1 of 4 games" in timeouts.stdout
    assert "2 of 5 games" in timeouts.stdout
    assert "3 timeout games in 2 files, 0 already kept out" in timeouts.stdout

    scan = _run("cleanup_victory_types.py", "--scan", tmp_path, cwd=tmp_path)
    assert scan.returncode == 0, scan.stderr
    assert "4 games: 2 canonical, 1 with another name, 1 unknown." in scan.stdout
    scan = _run("cleanup_victory_types.py", "--scan-jsonl", tmp_path, cwd=tmp_path)
    assert scan.returncode == 0, scan.stderr
    assert "1 games: 0 canonical, 1 with another name, 0 unknown." in scan.stdout

    assert _contents(tmp_path) == before


def test_timeout_report_counts_games_that_are_already_marked(tmp_path: Path) -> None:
    path = _database(tmp_path / "a.db", GAMES, extra=", excluded_from_training INTEGER")
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE games SET excluded_from_training = 1 WHERE game_id IN ('late', 'fine')")
        db.commit()
    result = _run("filter_timeout_games.py", "--local", "--data-dir", tmp_path, cwd=tmp_path)
    assert "1 of 4 games, 1 already kept out of training" in result.stdout


@pytest.mark.parametrize(
    ("script", "args"),
    [("filter_timeout_games.py", ("--local", "--data-dir")), ("cleanup_victory_types.py", ("--scan",))],
)
def test_reports_name_an_unreadable_database_and_go_on(tmp_path: Path, script: str, args: tuple[str, ...]) -> None:
    (tmp_path / "a.db").write_bytes(b"not a database" * 100)
    _database(tmp_path / "b.db", GAMES)
    result = _run(script, *args, tmp_path, cwd=tmp_path)
    assert result.returncode == 1
    assert f"Can't read {tmp_path / 'a.db'}" in result.stdout
    assert "b.db: " in result.stdout


@pytest.mark.parametrize(
    ("script", "args"),
    [
        ("cleanup_victory_types.py", ("--clean", "--apply")),
        ("cleanup_victory_types.py", ("--clean-jsonl", "--apply")),
        ("filter_timeout_games.py", ("--cluster",)),
        ("filter_timeout_games.py", ("--host", "x")),
        ("quarantine_old_data.py", ("--db", "a.db", "--delete")),
        ("cleanup_selfplay_data.sh", ("--delete",)),
    ],
)
def test_old_options_that_deleted_games_end_with_an_error(tmp_path: Path, script: str, args: tuple[str, ...]) -> None:
    _database(tmp_path / "a.db", GAMES)
    (tmp_path / "data/selfplay").mkdir(parents=True)
    before = _contents(tmp_path)
    assert _run(script, *args, cwd=tmp_path).returncode == 2
    assert _contents(tmp_path) == before


def test_selfplay_report_changes_nothing(tmp_path: Path) -> None:
    data = tmp_path / "data/selfplay"
    _database(data / "good/games.db", GAMES)
    (data / "auto_1").mkdir()
    (data / "auto_1/empty.jsonl").touch()
    (data / "packed.jsonl").write_bytes(gzip.compress(b"{}\n"))
    (data / "fine.jsonl").write_text("{}\n")
    with closing(sqlite3.connect(data / "results.db")) as db:
        db.execute("CREATE TABLE games (game_id TEXT)")
        db.commit()
    before = _contents(tmp_path)

    result = _run("cleanup_selfplay_data.sh", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    for line in ("Empty JSONL files: 1", "Gzip files named .jsonl: 1", "Databases without move data: 1"):
        assert line in result.stdout
    assert "good" not in result.stdout
    assert _contents(tmp_path) == before

    (data / "broken.db").write_bytes(b"not a database" * 100)
    result = _run("cleanup_selfplay_data.sh", "--dry-run", cwd=tmp_path)
    assert result.returncode == 1
    assert "Files that can't be read: 1" in result.stdout
    assert "Databases without move data: 1" in result.stdout
    assert (data / "broken.db").exists()


# --- Marking old games -------------------------------------------------------------------


@pytest.mark.parametrize("extra", ["", ", excluded_from_training INTEGER"])
def test_old_games_are_marked_and_stay(tmp_path: Path, extra: str) -> None:
    path = _database(tmp_path / "a.db", GAMES, extra=extra)
    before = _contents(tmp_path)
    result = _run("quarantine_old_data.py", "--db", path, "--dry-run", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "1 of 4 games" in result.stdout
    assert _contents(tmp_path) == before

    for marked in (1, 0):
        result = _run("quarantine_old_data.py", "--db", path, cwd=tmp_path)
        assert result.returncode == 0, result.stderr
        assert f"Marked now: {marked}." in result.stdout
    with closing(sqlite3.connect(path)) as db:
        marks = dict(db.execute("SELECT game_id, COALESCE(excluded_from_training, 0) FROM games"))
        assert marks == {"old": 1, "late": 0, "odd": 0, "fine": 0}
        assert db.execute("SELECT COUNT(*) FROM game_moves").fetchone() == (4,)
        reasons = db.execute("SELECT game_id, quarantine_reason FROM games_quarantined").fetchall()
        assert reasons == [("old", "created before 2025-12-22")]


def test_marking_that_fails_leaves_the_database_as_it_was(tmp_path: Path) -> None:
    path = _database(tmp_path / "a.db", GAMES)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TRIGGER no BEFORE UPDATE ON games BEGIN SELECT RAISE(ABORT, 'no'); END")
        db.commit()
    result = _run("quarantine_old_data.py", "--db", path, cwd=tmp_path)
    assert result.returncode == 1
    with closing(sqlite3.connect(path)) as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'games_quarantined'").fetchall()
        assert "excluded_from_training" not in {row[1] for row in db.execute("PRAGMA table_info(games)")}

    missing = tmp_path / "missing.db"
    assert _run("quarantine_old_data.py", "--db", missing, cwd=tmp_path).returncode == 1
    assert not missing.exists()


# --- Full disk ---------------------------------------------------------------------------


def test_full_disk_removes_only_old_logs(tmp_path: Path) -> None:
    service = tmp_path / "ringrift/ai-service"
    kept = [
        "logs/new.log",
        "logs/games.jsonl",
        "logs/games.jsonl.log.1",
        "logs/a.db.log",
        "logs/quarantine/x.log",
        "models/m_202501_202502.pth",
        "models/best.pth",
    ]
    for name in ["logs/old.log", "logs/old.log.3", *kept]:
        (service / name).parent.mkdir(parents=True, exist_ok=True)
        (service / name).write_text("x")
        if name != "logs/new.log":
            os.utime(service / name, (OLD, OLD))
    _tool(tmp_path / "bin", "df", "#!/bin/sh\necho 'Filesystem 1 2 3 Capacity'\necho 'disk 100 95 5 95% /'\n")
    env = {"RINGRIFT_PATH": str(tmp_path / "ringrift"), "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    result = _run("disk_cleanup.sh", cwd=tmp_path, env=env)
    assert result.returncode == 0, result.stderr
    assert sorted(_contents(service)) == sorted(kept)
    assert "m_202501_202502.pth" in result.stdout
    assert "Somebody has to look" in result.stdout


# --- Collecting games from other computers -----------------------------------------------

# Runs the remote command in a folder of its own for each computer
SSH = """#!/bin/bash
while [[ "$1" == -* ]]; do shift 2; done
export HOME="$FAKE_ROOT/${1#root@}"
if [ "${1#root@}" = "$BROKEN_TARGET" ] && [[ "$2" == *"tar xzf"* ]]; then cat >/dev/null; exit 1; fi
mkdir -p "$HOME/ringrift/ai-service"
if [ "${1#root@}" = "$CUT_SOURCE" ] && [[ "$2" == *"tar czf"* ]]; then
  # In the middle of a file
  cd "$HOME" && for file in ringrift/ai-service/${2##* }; do head -c 600000 /dev/urandom >> "$file"; done
  bash -c "$2" | head -c 400000; exit
fi
if [ "${1#root@}" = "$BAD_SOURCE" ] && [[ "$2" == *"tar czf"* ]]; then
  bad=$(mktemp -d) && mkdir -p "$bad/logs/selfplay" && cd "$bad" || exit 1
  name=${2##*/}
  echo bad > logs/selfplay/other.jsonl
  ln -s "$FAKE_ROOT/secret" "logs/selfplay/${name/\\*/98}"
  if [ -n "$WITH_GAME" ]; then echo game > "logs/selfplay/${name/\\*/99}"; fi
  tar czf - logs; exit
fi
cd "$HOME" && bash -c "$2"
status=$?
if [ "${1#root@}" = "$BROKEN_SOURCE" ] && [[ "$2" == *"tar czf"* ]]; then exit 1; fi
exit $status
"""
# Stands in for the program that plays the games
PLAYER = """#!/bin/bash
while [ $# -gt 0 ]; do
  case $1 in --log-jsonl|--record-db) echo "$HOME $2" > "$2" ;; esac
  shift
done
"""
COMPUTERS = ["ssh3.vast.ai", "ssh6.vast.ai", "ssh7.vast.ai", "ringrift-staging", "ringrift-selfplay-extra"]


def _collect(tmp_path: Path, *args: str, free_gb: int = 50, **env: str) -> subprocess.CompletedProcess:
    bash = shutil.which("bash")
    if not bash or subprocess.run([bash, "-c", "((BASH_VERSINFO[0] >= 4))"], check=False).returncode:
        pytest.skip("needs bash 4")
    _tool(tmp_path / "bin", "ssh", SSH)
    _tool(tmp_path / "bin", "python3", PLAYER)
    _tool(tmp_path / "bin", "df", f"#!/bin/sh\necho head\necho 'disk 1 1 {free_gb * 1048576} 1% /'\n")
    return _run(
        "selfplay_cycle.sh",
        *args,
        cwd=tmp_path,
        env={
            "FAKE_ROOT": str(tmp_path / "computers"),
            "LAMBDA_DATA_DIR": str(tmp_path / "lambda"),
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            **env,
        },
    )


def _played(tmp_path: Path) -> dict[str, bytes]:
    return {
        path.name: path.read_bytes()
        for path in (tmp_path / "computers").rglob("batch_*")
        if path.suffix in (".jsonl", ".db")
    }


def test_two_cycles_copy_every_game_and_delete_none(tmp_path: Path) -> None:
    earlier = tmp_path / "computers/ssh3.vast.ai/ringrift/ai-service/logs/selfplay/batch_1.jsonl"
    earlier.parent.mkdir(parents=True)
    earlier.write_text("from before\n")
    result = _collect(tmp_path, "--cycles", "2")
    assert result.returncode == 0, result.stdout + result.stderr
    assert earlier.read_text() == "from before\n"

    played = _played(tmp_path)
    del played["batch_1.jsonl"]
    # Each cycle: 12 + 8 + 8 workers and two computers with one list and one database
    assert len(played) == 2 * (28 + 2 + 2)
    copied = {path.name: path.read_bytes() for path in (tmp_path / "lambda").rglob("batch_*")}
    assert copied == played


@pytest.mark.parametrize(
    ("broken", "failures"),
    [({"BROKEN_TARGET": "lambda-gpu"}, 14), ({"BROKEN_SOURCE": "ringrift-selfplay-extra"}, 4)],
)
def test_failed_copy_keeps_the_games_and_says_so(tmp_path: Path, broken: dict[str, str], failures: int) -> None:
    result = _collect(tmp_path, "--cycles", "2", **broken)
    assert result.returncode == 1
    assert "They are kept on aws_extra" in result.stdout
    assert f"{failures} copies failed" in result.stdout
    assert len(_played(tmp_path)) == 2 * (28 + 2 + 2)


def test_cut_off_copy_leaves_no_half_file(tmp_path: Path) -> None:
    result = _collect(tmp_path, "--cycles", "1", CUT_SOURCE="ringrift-selfplay-extra")
    assert result.returncode == 1
    assert "2 copies failed" in result.stdout
    copied = [path.name for path in (tmp_path / "lambda").rglob("*") if not path.is_dir()]
    assert len(copied) == 28 + 1 + 1
    assert not [name for name in copied if "aws_extra" in name]
    assert not list((tmp_path / "lambda").glob(".incoming*"))


@pytest.mark.parametrize("with_game", ["", "yes"])
def test_a_computer_can_only_send_plain_files_with_expected_names(tmp_path: Path, with_game: str) -> None:
    result = _collect(tmp_path, "--cycles", "1", BAD_SOURCE="ssh3.vast.ai", WITH_GAME=with_game)
    assert result.returncode == (0 if with_game else 1)
    arrived = [path for path in (tmp_path / "lambda").rglob("*") if "4x5090" in path.name or path.name == "other.jsonl"]
    assert [path.read_text() for path in arrived] == (["game\n"] if with_game else [])
    assert not [path for path in (tmp_path / "lambda").rglob("*") if path.is_symlink()]


def test_a_file_that_is_already_there_is_not_replaced(tmp_path: Path) -> None:
    _tool(tmp_path / "bin", "date", "#!/bin/sh\necho same\n")
    folder = tmp_path / "lambda/jsonl"
    folder.mkdir(parents=True)
    _tool(
        tmp_path / "bin",
        "mktemp",
        "#!/bin/bash\n"
        f'for i in {{1..12}}; do n=$(ls "$FAKE_ROOT/ssh3.vast.ai/ringrift/ai-service/logs/selfplay" | grep "_$i.jsonl");'
        f' [ -e "{folder}/$n" ] || echo first > "{folder}/$n"; done\n'
        f'exec {shutil.which("mktemp")} "$@"\n',
    )
    result = _collect(tmp_path, "--cycles", "1")
    assert result.returncode == 1
    assert "They are kept on vast4x5090" in result.stdout
    assert [path.read_text() for path in folder.glob("*4x5090*")] == ["first\n"] * 12


def test_full_computers_get_no_batch_and_keep_their_games(tmp_path: Path) -> None:
    earlier = tmp_path / "computers/ringrift-staging/ringrift/ai-service/data/games/batch_1.db"
    earlier.parent.mkdir(parents=True)
    earlier.write_text("from before\n")
    result = _collect(tmp_path, "--cycles", "2", free_gb=1)
    assert result.returncode == 1
    assert result.stdout.count("only 1 GB free") == len(COMPUTERS)
    assert _played(tmp_path) == {"batch_1.db": b"from before\n"}
