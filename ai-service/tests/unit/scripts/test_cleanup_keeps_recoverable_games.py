"""Neither clean-up script may lose a game that something in the file still records.

Only made-up databases in tmp_path are opened. The files are really changed or removed there.
"""

import gzip
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.db.game_replay import SCHEMA_VERSION, GameReplayDB
from scripts import (
    cleanup_games_without_moves as per_game,
    cleanup_useless_replay_dbs as whole_file,
)

EMPTY = {"board": {"stacks": {}, "markers": {}, "collapsedSpaces": {}}, "moveHistory": []}
MOVE = {"type": "place_ring", "player": 1, "to": {"x": 1, "y": 1}, "moveNumber": 1}
HISTORY = {**EMPTY, "moveHistory": [MOVE]}
POSITION = {**EMPTY, "board": {**EMPTY["board"], "stacks": {"1,1": {"rings": [1]}}}}


def replay(tmp_path: Path, start=EMPTY, *, games=1, compressed=False, mode="DELETE") -> Path:
    path = tmp_path / "canonical_example.db"
    GameReplayDB(str(path), journal_mode=mode).close()
    with closing(sqlite3.connect(path)) as conn, conn:
        # Current checks refuse such games on writing, but older files hold them.
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
            conn.execute(f"DROP TRIGGER {name}")
        for i in range(games):
            conn.execute(
                "INSERT INTO games (game_id,board_type,num_players,created_at,game_status,winner,total_moves,"
                "total_turns,schema_version) VALUES (?,'square8',2,'now','completed',1,3,3,?)",
                (f"g{i}", SCHEMA_VERSION),
            )
            text = start if isinstance(start, str) else json.dumps(start)
            conn.execute(
                "INSERT INTO game_initial_state VALUES (?,?,?)",
                (f"g{i}", gzip.compress(text.encode()) if compressed else text, int(compressed)),
            )
    return path


def execute(path: Path, sql: str, *values) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(sql, values)


def lose_move_json(path: Path) -> None:
    """The layout of the live databases whose moves survive only in the last saved position."""
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TABLE game_moves")
        conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, player INTEGER, move_type TEXT)")
        conn.executemany("INSERT INTO game_moves VALUES ('g0',?,1,'place_ring')", [(i,) for i in range(3)])
        conn.execute(
            "INSERT INTO game_state_snapshots (game_id,move_number,state_json) VALUES ('g0',2,?)",
            (json.dumps({**POSITION, "moveHistory": [MOVE] * 3}),),
        )


def add_move(path: Path, text: str) -> None:
    execute(
        path,
        "INSERT INTO game_moves (game_id,move_number,turn_number,player,phase,move_type,move_json) "
        "VALUES ('g0',0,0,1,'ring_placement','place_ring',?)",
        text,
    )


def add_column(path: Path, name: str, text: str) -> None:
    execute(path, f"ALTER TABLE games ADD COLUMN {name} TEXT")
    execute(path, f"UPDATE games SET {name}=?", text)


def set_metadata(path: Path, metadata: dict) -> None:
    execute(path, "UPDATE games SET metadata_json=?", json.dumps(metadata))


def add_features(path: Path) -> None:
    execute(path, "INSERT INTO game_nnue_features VALUES ('g0',2,1,x'00',1.0,'square8',1)")


def rows(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return list(conn.iterdump())


def run_whole_file(monkeypatch, path: Path) -> None:
    monkeypatch.setattr(whole_file, "find_dbs", lambda: [path.resolve()])
    monkeypatch.setattr(sys, "argv", ["cleanup", "--delete"])
    whole_file.main()


RECOVERABLE = {
    "lost move_json column": lambda d: _with(replay(d), lose_move_json),
    "move in a second layer of JSON": lambda d: _with(replay(d), lambda p: add_move(p, json.dumps(json.dumps(MOVE)))),
    "starting position with moves": lambda d: replay(d, HISTORY),
    "compressed starting position with moves": lambda d: replay(d, HISTORY, compressed=True),
    "starting position with pieces": lambda d: replay(d, POSITION),
    "unreadable starting position": lambda d: replay(d, '{"board":'),
    "only training features": lambda d: _with(replay(d), add_features),
    "moves in the games table, cut short": lambda d: _with(replay(d), lambda p: add_column(p, "moves", '[{"type":')),
    "moves in another column": lambda d: _with(replay(d), lambda p: add_column(p, "moves_json", "[1]")),
    "moves in the metadata": lambda d: _with(replay(d), lambda p: set_metadata(p, {"moves": [MOVE]})),
    "history in the metadata": lambda d: _with(replay(d), lambda p: set_metadata(p, {"game": {"moveHistory": [MOVE]}})),
    "history column": lambda d: _with(replay(d), lambda p: add_column(p, "move_history", "[1]")),
}


def _with(path: Path, change) -> Path:
    change(path)
    return path


@pytest.mark.parametrize("case", RECOVERABLE)
def test_recoverable_game_is_kept_by_both_scripts(tmp_path, monkeypatch, case):
    path = RECOVERABLE[case](tmp_path)
    before = rows(path)
    monkeypatch.setattr(sys, "argv", ["cleanup", "--db", str(path), "--execute"])
    try:
        per_game.main()
    except SystemExit as stop:  # An unknown layout is an error, not a reason to delete.
        assert case == "lost move_json column" and stop.code == 1
    run_whole_file(monkeypatch, path)
    assert rows(path) == before
    assert [entry.name for entry in tmp_path.iterdir()] == [path.name]


@pytest.mark.parametrize("compressed", [False, True])
def test_removed_games_are_saved_first(tmp_path, compressed):
    path = replay(tmp_path, games=2, compressed=compressed)
    add_move(path, json.dumps(MOVE))
    execute(path, "INSERT INTO game_players (game_id,player_number,player_type) VALUES ('g1',1,'ai')")
    with closing(sqlite3.connect(path)) as conn:
        stored = {
            table: conn.execute(f"SELECT * FROM {table} WHERE game_id='g1'").fetchall()
            for table in ("games", "game_initial_state", "game_players")
        }
    assert per_game.cleanup_orphan_games(path).saved_records is None  # A preview writes nothing.
    result = per_game.cleanup_orphan_games(path, dry_run=False)
    assert result.error is None and result.games_deleted == 1
    saved = json.loads(Path(result.saved_records).read_text())
    assert Path(result.saved_records).parent == path.resolve().parent
    # Rebuild the removed game from the file alone.
    with closing(sqlite3.connect(":memory:")) as conn:
        for table, content in saved["tables"].items():
            conn.execute(content["sql"])
            for row in content["rows"]:
                values = [per_game.base64.b64decode(v["base64"]) if isinstance(v, dict) else v for v in row]
                conn.execute(f"INSERT INTO {table} VALUES ({','.join('?' * len(values))})", values)
            assert conn.execute(f"SELECT * FROM {table}").fetchall() == stored[table]
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT game_id FROM games").fetchall() == [("g0",)]


@pytest.mark.parametrize("fault", ["cannot write", "reads back differently"])
def test_nothing_is_removed_if_the_record_cannot_be_saved(tmp_path, monkeypatch, fault):
    path = replay(tmp_path)
    before = rows(path)
    if fault == "cannot write":
        monkeypatch.setattr(per_game.os, "fsync", lambda _: (_ for _ in ()).throw(OSError("disk full")))
    else:
        monkeypatch.setattr(Path, "read_text", lambda *_a, **_k: "{}")
    result = per_game.cleanup_orphan_games(path, dry_run=False)
    assert result.error and result.games_deleted == 0
    assert rows(path) == before


def test_moves_behind_a_damaged_index_are_kept(tmp_path, monkeypatch):
    path = replay(tmp_path)
    add_move(path, json.dumps(MOVE))
    with closing(sqlite3.connect(path)) as conn:
        size = conn.execute("PRAGMA page_size").fetchone()[0]
        roots = conn.execute(
            "SELECT rootpage FROM sqlite_master WHERE type='index' AND tbl_name='game_moves'"
        ).fetchall()
    data = bytearray(path.read_bytes())
    for (root,) in roots:  # An empty index page, as after a lost write.
        data[(root - 1) * size : (root - 1) * size + 8] = bytes([10, 0, 0, 0, 0]) + size.to_bytes(2, "big") + b"\0"
    path.write_bytes(data)
    result = per_game.cleanup_orphan_games(path, dry_run=False)
    assert "Damaged database" in result.error
    run_whole_file(monkeypatch, path)
    assert path.read_bytes() == data


@pytest.mark.parametrize("state", ["free", "write-protected", "locked", "pending"])
def test_an_empty_database_in_use_is_kept(tmp_path, monkeypatch, capsys, state):
    path = replay(tmp_path, games=0, mode="WAL" if state == "pending" else "DELETE")
    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        other.execute("SELECT COUNT(*) FROM games").fetchall()
        if state == "write-protected":
            path.chmod(0o444)
        if state == "locked":
            other.execute("BEGIN IMMEDIATE")
        run_whole_file(monkeypatch, path)
    assert path.exists() == (state != "free")
    if state != "free":
        assert state.replace("write-", "") in capsys.readouterr().out


def test_an_empty_closed_database_in_wal_mode_can_be_removed(tmp_path, monkeypatch):
    path = replay(tmp_path, games=0, mode="WAL")
    for suffix in ("-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    run_whole_file(monkeypatch, path)
    assert not os.listdir(tmp_path)


@pytest.mark.parametrize("metadata", [None, {"source": "example", "max_moves": 500}])
def test_other_metadata_does_not_count_as_play(tmp_path, metadata):
    path = replay(tmp_path)
    if metadata:
        set_metadata(path, metadata)
    result = per_game.cleanup_orphan_games(path)
    assert result.error is None and result.games_deleted == 1


def test_preview_reports_a_lock_instead_of_reading_past_it(tmp_path):
    path = replay(tmp_path)
    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        result = per_game.cleanup_orphan_games(path)
    assert "locked" in result.error and result.games_deleted == 0


def test_preview_of_a_closed_wal_database_adds_no_files(tmp_path):
    path = replay(tmp_path, mode="WAL")
    for suffix in ("-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    result = per_game.cleanup_orphan_games(path)
    assert result.error is None and result.games_deleted == 1
    assert os.listdir(tmp_path) == [path.name]
