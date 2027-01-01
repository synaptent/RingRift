"""Regression test for remote SQLite game-count inspection in scripts/vast_keepalive.py."""

from __future__ import annotations

import contextlib
import io
import sqlite3
from pathlib import Path
from unittest.mock import patch

from scripts import vast_keepalive


def _extract_python_c_code(cmd: str) -> str:
    marker = 'python3 -c "'
    start = cmd.index(marker) + len(marker)
    end = cmd.rindex('"')
    return cmd[start:end]


def test_vast_keepalive_game_count_preserves_empty_db_wal_and_closes_non_game_dbs(tmp_path: Path) -> None:
    good_db = tmp_path / "games" / "good.db"
    good_db.parent.mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(str(good_db))) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.executemany("INSERT INTO games VALUES (?)", [("g1",), ("g2",), ("g3",)])
        conn.commit()

    non_game_db = tmp_path / "elo" / "unified_elo.db"
    non_game_db.parent.mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(str(non_game_db))) as conn:
        conn.execute("CREATE TABLE elo_ratings (participant_id TEXT PRIMARY KEY)")
        conn.commit()

    empty_db = tmp_path / "games" / "empty.db"
    empty_db.write_bytes(b"")
    wal_path = Path(f"{empty_db}-wal")
    wal_bytes = b"pending-wal-frames-must-survive"
    wal_path.write_bytes(wal_bytes)

    captured_cmds: list[str] = []

    def fake_ssh(_host: str, _port: int, command: str, timeout: int = 10):
        captured_cmds.append(command)
        if len(captured_cmds) == 1:
            return (True, "ok")
        if len(captured_cmds) == 2:
            return (True, "100.64.0.1")
        if len(captured_cmds) == 3:
            return (True, "1")
        if len(captured_cmds) == 4:
            return (True, "2")
        return (True, "3")

    instance = {
        "id": 123,
        "actual_status": "running",
        "ssh_host": "192.0.2.30",
        "ssh_port": 2222,
        "gpu_name": "RTX 4090",
        "dph_total": 0.5,
    }

    with patch.object(vast_keepalive, "run_vast_ssh_command", side_effect=fake_ssh):
        health = vast_keepalive.check_instance_health(instance)

    assert health["reachable"] is True
    assert len(captured_cmds) == 5

    code = _extract_python_c_code(captured_cmds[4]).replace(
        "/root/ringrift/ai-service/data/**/*.db",
        str(tmp_path / "**" / "*.db"),
    )

    real_connect = sqlite3.connect
    opened_states: list[list[bool]] = []

    class _TrackedConn:
        def __init__(self, conn: sqlite3.Connection, state: list[bool]) -> None:
            self._conn = conn
            self._state = state

        def __getattr__(self, name: str):
            return getattr(self._conn, name)

        def close(self) -> None:
            self._state[0] = True
            self._conn.close()

    def tracking_connect(*args, **kwargs):
        state = [False]
        opened_states.append(state)
        return _TrackedConn(real_connect(*args, **kwargs), state)

    stdout_buf = io.StringIO()
    with (
        patch("sqlite3.connect", side_effect=tracking_connect),
        contextlib.redirect_stdout(stdout_buf),
    ):
        exec(compile(code, "<vast_keepalive>", "exec"), {})

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes
    assert stdout_buf.getvalue().strip() == "3"
    assert len(opened_states) == 2
    assert all(state[0] for state in opened_states)
