"""WAL-snapshot serving and backup integrity regression tests for scripts/elo_db_sync.py."""

from __future__ import annotations

import sqlite3
import threading
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch

from scripts import elo_db_sync


def _create_elo_db(
    db_path: Path,
    match_ids: list[str],
    *,
    wal_only_ids: list[str] = (),
) -> None:
    """Create a minimal Elo DB, optionally leaving *wal_only_ids* uncheckpointed in -wal."""
    conn = sqlite3.connect(str(db_path))
    try:
        if wal_only_ids:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE match_history ("
            "id TEXT PRIMARY KEY, participant_ids TEXT, winner_id TEXT, "
            "board_type TEXT, num_players INTEGER, timestamp REAL, "
            "game_length INTEGER, duration_sec REAL, tournament_id TEXT, "
            "harness_type TEXT, metadata TEXT)"
        )
        conn.execute(
            "CREATE TABLE elo_ratings ("
            "participant_id TEXT, board_type TEXT, num_players INTEGER, "
            "rating REAL, games_played INTEGER, wins INTEGER, losses INTEGER, "
            "draws INTEGER, last_update REAL, "
            "PRIMARY KEY (participant_id, board_type, num_players))"
        )
        for i, mid in enumerate(match_ids):
            conn.execute(
                "INSERT INTO match_history VALUES (?, '[\"p1\",\"p2\"]', 'p1', 'square8', 2, ?, 20, 1.0, 't1', 'gumbel', '{}')",
                (mid, 100.0 + i),
            )
        conn.execute(
            "INSERT INTO elo_ratings VALUES ('p1', 'square8', 2, 1520.0, 1, 1, 0, 0, 100.0)"
        )
        conn.commit()
    finally:
        conn.close()

    if wal_only_ids:
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("PRAGMA wal_autocheckpoint = 0")
            for i, mid in enumerate(wal_only_ids):
                conn.execute(
                    "INSERT INTO match_history VALUES (?, '[\"p1\",\"p2\"]', 'p2', 'square8', 2, ?, 25, 1.2, 't1', 'gumbel', '{}')",
                    (mid, 200.0 + i),
                )
            conn.commit()
            wal_path = Path(f"{db_path}-wal")
            assert wal_path.exists() and wal_path.stat().st_size > 0
            raw_db = db_path.read_bytes()
            raw_wal = wal_path.read_bytes()
        finally:
            conn.close()
        db_path.write_bytes(raw_db)
        Path(f"{db_path}-wal").write_bytes(raw_wal)


def _read_match_ids(db_path: Path) -> set[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        return {row[0] for row in conn.execute("SELECT id FROM match_history").fetchall()}
    finally:
        conn.close()


def _serve_once(db_path: Path, path: str, monkeypatch) -> tuple[int, bytes]:
    """Start a temporary SyncHandler on loopback and issue one authenticated GET request."""
    from app.config import cluster_auth

    token = "test-secret-token"
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, token)
    monkeypatch.setattr(cluster_auth, "_process_token", "")

    class _TestHandler(elo_db_sync.SyncHandler):
        def log_message(self, format, *args):
            return None

    _TestHandler.db_path = db_path
    server = HTTPServer(("127.0.0.1", 0), _TestHandler)
    server.auth_token = token  # type: ignore[attr-defined]
    port = server.server_address[1]
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    try:
        import urllib.error
        import urllib.request

        req = elo_db_sync.cluster_request(f"http://127.0.0.1:{port}{path}")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read()
    finally:
        thread.join(timeout=5)
        server.server_close()


def test_sync_handler_get_db_includes_uncheckpointed_wal_while_reader_open(
    tmp_path: Path, monkeypatch
) -> None:
    """GET /db must ship committed WAL rows even when another reader blocks wal_checkpoint."""
    db_path = tmp_path / "unified_elo.db"
    _create_elo_db(db_path, ["m_base"], wal_only_ids=["m_wal_only"])

    # Hold a read transaction open on an earlier snapshot (before committing m_after_reader)
    # so PRAGMA wal_checkpoint(TRUNCATE) is busy and cannot fold newer WAL frames into .db.
    reader = sqlite3.connect(str(db_path))
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM match_history").fetchall()

        writer = sqlite3.connect(str(db_path))
        try:
            writer.execute("PRAGMA wal_autocheckpoint = 0")
            writer.execute(
                "INSERT INTO match_history VALUES ("
                "'m_committed_while_reader_open', '[\"p1\",\"p2\"]', 'p1', 'square8', 2, "
                "300.0, 15, 1.0, 't1', 'gumbel', '{}')"
            )
            writer.commit()
        finally:
            writer.close()

        status, body = _serve_once(db_path, "/db", monkeypatch)
    finally:
        reader.close()

    assert status == 200
    downloaded = tmp_path / "downloaded.db"
    downloaded.write_bytes(body)
    assert _read_match_ids(downloaded) == {"m_base", "m_wal_only", "m_committed_while_reader_open"}


def test_sync_handler_get_db_preserves_wal_beside_empty_db_and_returns_500(
    tmp_path: Path, monkeypatch
) -> None:
    """GET /db on a 0-byte DB beside non-empty -wal must return 500 and NOT delete -wal."""
    db_path = tmp_path / "empty_elo.db"
    wal_path = Path(f"{db_path}-wal")
    wal_bytes = b"pending-elo-wal-frames" * 4
    db_path.write_bytes(b"")
    wal_path.write_bytes(wal_bytes)

    status, _body = _serve_once(db_path, "/db", monkeypatch)

    assert status == 500
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_pull_from_coordinator_preserves_wal_beside_empty_local_db(tmp_path: Path) -> None:
    """pull_from_coordinator must not delete a pending -wal beside a 0-byte local DB."""
    coord_db = tmp_path / "coordinator_elo.db"
    _create_elo_db(coord_db, ["m_coord"])

    local_db = tmp_path / "local_empty.db"
    wal_path = Path(f"{local_db}-wal")
    wal_bytes = b"pending-local-elo-wal" * 4
    local_db.write_bytes(b"")
    wal_path.write_bytes(wal_bytes)

    class _FakeResp:
        def read(self) -> bytes:
            return coord_db.read_bytes()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    with patch.object(elo_db_sync.urllib.request, "urlopen", return_value=_FakeResp()):
        elo_db_sync.pull_from_coordinator("127.0.0.1", local_db, port=8766)

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes
    assert local_db.stat().st_size == 0
