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


def _stand_ins(folder: Path, programs: dict[str, str]) -> dict[str, str]:
    """Replace programs in every bash that is started with these settings.

    As shell functions, because macOS sometimes kills a program file that was just written.
    """
    path = folder / "stand_ins.sh"
    path.write_text("\n".join(f"{name}() (\n{body}\n)" for name, body in programs.items()))
    return {"BASH_ENV": str(path)}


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


@pytest.mark.parametrize(
    ("script", "args"),
    [
        ("filter_timeout_games.py", ("--local", "--data-dir", ".")),
        ("cleanup_victory_types.py", ("--scan", "data")),
        ("cleanup_selfplay_data.sh", ()),
        ("quarantine_old_data.py", ("--db", "data/selfplay/a.db", "--dry-run")),
        ("quarantine_old_data.py", ("--db", "data/selfplay/a.db")),
    ],
)
def test_empty_database_beside_a_wal_file_is_not_opened(tmp_path: Path, script: str, args: tuple[str, ...]) -> None:
    """SQLite deletes the -wal file when it opens such a database, also read-only."""
    path = _database(tmp_path / "source.db", GAMES)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("UPDATE games SET source = 'only in the wal'")
        db.commit()
        folder = tmp_path / "data/selfplay"
        folder.mkdir(parents=True)
        shutil.copy(f"{path}-wal", folder / "a.db-wal")
    (folder / "a.db").touch()
    before = _contents(folder)
    assert before["a.db-wal"]

    args = tuple(str(folder) if arg == "." else arg for arg in args)
    result = _run(script, *args, cwd=tmp_path)
    assert result.returncode == 1, result.stderr
    assert "a.db: empty file, not opened" in result.stdout
    assert _contents(folder) == before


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
    env = _stand_ins(tmp_path, {"df": "echo 'Filesystem 1 2 3 Capacity'; echo 'disk 100 95 5 95% /'"})
    env["RINGRIFT_PATH"] = str(tmp_path / "ringrift")
    result = _run("disk_cleanup.sh", cwd=tmp_path, env=env)
    assert result.returncode == 0, result.stderr
    assert sorted(_contents(service)) == sorted(kept)
    assert "m_202501_202502.pth" in result.stdout
    assert "Somebody has to look" in result.stdout


# --- Collecting games from other computers -----------------------------------------------

STAND_INS = {
    # Runs the command in a folder that stands for the other computer
    "ssh": """
host=${@: -2:1}
command=${@: -1}
export HOME="$ROOT/$host"
mkdir -p "$HOME/ringrift/ai-service"
cd "$HOME" || exit 255
if [[ "$host" == "$SILENT" ]]; then exit 255; fi
if [[ "$host" == "$CUT_OFF" && "$command" == *"tar cf"* ]]; then
    bash -c "$command" | head -c 700
    exit 1
fi
bash -c "$command" || exit
# As tar does if a file changed while it was read
if [[ "$host" == "$CHANGING" && "$command" == *"tar cf"* ]]; then exit 1; fi
if [[ "$host" == "$LOST" && "$command" == *run_self_play_soak* ]]; then exit 255; fi
if [[ "$host" == lambda-gpu && "$command" == *"tar xf"* ]]; then
    folder=${command##* }
    for file in "$folder"/*; do
        case $FAULT in
            damaged) echo damaged >> "$file" ;;
            taken) for d in jsonl db; do echo other > "$LAMBDA_DATA_DIR/$d/${file##*/}"; done ;;
            link) mv "$file" "$ROOT/elsewhere" && ln -s "$ROOT/elsewhere" "$file"; break ;;
        esac
    done
    if [ "$FAULT" = extra ]; then echo surprise > "$folder/unexpected.sh"; fi
fi
""",
    # Stands for run_self_play_soak.py
    "python3": """
while [ $# -gt 0 ]; do
    case $1 in
        --seed) seed=$2 ;;
        --log-jsonl) log=$2 ;;
        --record-db) db=$2 ;;
    esac
    shift
done
echo "game $seed" > "$log"
if [ -n "$db" ]; then echo "database $seed" > "$db"; echo "newest game $seed" > "$db-wal"; fi
""",
    "df": 'echo head; echo "disk 1 1 $((FREE_GB * 1048576)) 1% /"',
    "rm": 'echo "rm $*" >> "$ROOT/forbidden"; exit 1',
}
# Computers with the number of new files in each cycle: one .jsonl for each player, and on
# the last two also a .db and a .db-wal
COMPUTERS = {
    "root@ssh3.vast.ai": 12,
    "root@ssh6.vast.ai": 8,
    "root@ssh7.vast.ai": 8,
    "ringrift-staging": 3,
    "ringrift-selfplay-extra": 3,
}
EARLIER = {"batch_1.jsonl", "batch_1.db"}


def _collect(tmp_path: Path, cycles: int = 1, **settings: object) -> subprocess.CompletedProcess:
    bash = shutil.which("bash")
    if not bash or subprocess.run([bash, "-c", "((BASH_VERSINFO[0] >= 4))"], check=False).returncode:
        pytest.skip("needs bash 4")
    for host in COMPUTERS:
        for name in ("logs/selfplay/batch_1.jsonl", "data/games/batch_1.db"):
            path = tmp_path / host / "ringrift/ai-service" / name
            path.parent.mkdir(parents=True)
            path.write_text(f"earlier {host}")
    env = _stand_ins(tmp_path, STAND_INS) | {"ROOT": str(tmp_path), "LAMBDA_DATA_DIR": str(tmp_path / "collected")}
    env["LAMBDA_INCOMING_DIR"] = str(tmp_path / "incoming")
    env |= dict.fromkeys(("SILENT", "CUT_OFF", "CHANGING", "LOST", "FAULT"), "") | {"FREE_GB": "50"}
    env |= {name: str(value) for name, value in settings.items()}
    result = _run("selfplay_cycle.sh", "--cycles", cycles, cwd=tmp_path, env=env)

    assert not (tmp_path / "forbidden").exists()
    for host in COMPUTERS:
        for name in ("logs/selfplay/batch_1.jsonl", "data/games/batch_1.db"):
            assert (tmp_path / host / "ringrift/ai-service" / name).read_text() == f"earlier {host}"
    return result


def _new_games(tmp_path: Path, host: str) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in (tmp_path / host).rglob("batch_*") if path.name not in EARLIER}


def _copies(tmp_path: Path) -> dict[str, bytes]:
    """Everything in the data folder: other programs look there for games, so only finished copies may get in."""
    paths = [path for path in (tmp_path / "collected").rglob("*") if path.is_symlink() or not path.is_dir()]
    assert all(path.parent.name in ("jsonl", "db") and not path.is_symlink() for path in paths)
    return {path.name: path.read_bytes() for path in paths}


def test_two_cycles_copy_every_game_and_delete_none(tmp_path: Path) -> None:
    result = _collect(tmp_path, cycles=2)
    assert result.returncode == 0, result.stdout + result.stderr
    played: dict[str, bytes] = {}
    for host, files in COMPUTERS.items():
        new = _new_games(tmp_path, host)
        assert len(new) == 2 * files
        played |= new
    assert len(played) == 2 * sum(COMPUTERS.values())
    assert _copies(tmp_path) == played


@pytest.mark.parametrize("fault", ["damaged", "taken", "link", "extra"])
def test_wrong_copy_is_reported_and_gets_no_final_name(tmp_path: Path, fault: str) -> None:
    result = _collect(tmp_path, FAULT=fault)
    assert result.returncode == 1
    assert "Copied and checked" not in result.stdout
    assert "ERROR: 7 problems" in result.stdout
    assert "The originals are still there" in result.stdout
    # A file that is already there stays as it is
    assert set(_copies(tmp_path).values()) == ({b"other\n"} if fault == "taken" else set())
    assert {host: len(_new_games(tmp_path, host)) for host in COMPUTERS} == COMPUTERS


@pytest.mark.parametrize(
    ("fault", "message", "played"),
    [
        ("CUT_OFF", "on vast2x5090 is not, or not completely, on Lambda", 8),
        ("CHANGING", "on vast2x5090 is not, or not completely, on Lambda", 8),
        ("LOST", "ERROR: self-play on vast2x5090 could not start, or the connection broke", 8),
        ("SILENT", "vast2x5090: can't read the free space", 0),
    ],
)
def test_one_failing_computer_is_reported_and_the_others_go_on(
    tmp_path: Path, fault: str, message: str, played: int
) -> None:
    result = _collect(tmp_path, **{fault: "root@ssh6.vast.ai"})
    assert result.returncode == 1
    assert message in result.stdout
    assert "ERROR: 1 problems" in result.stdout
    new = {host: _new_games(tmp_path, host) for host in COMPUTERS}
    assert len(new.pop("root@ssh6.vast.ai")) == played
    assert _copies(tmp_path) == {name: content for games in new.values() for name, content in games.items()}


def test_full_computers_get_no_batch(tmp_path: Path) -> None:
    result = _collect(tmp_path, cycles=2, FREE_GB=1)
    assert result.returncode == 1
    assert result.stdout.count("only 1 GB free") == len(COMPUTERS)
    assert not any(_new_games(tmp_path, host) for host in COMPUTERS)
