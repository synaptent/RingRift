"""Tests for cluster_db_cleanup.py using only disposable temp DBs and fake SSH."""

from __future__ import annotations

import json
import shlex
import sqlite3
import sys
import types
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pytest

from scripts import cluster_db_cleanup as cleanup


def _create_normalized_db(db_path: Path, extra_sql: str = "") -> Path:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                total_moves INTEGER,
                created_at TEXT,
                game_status TEXT,
                source TEXT,
                moves TEXT
            );
            CREATE TABLE game_moves (
                game_id TEXT,
                move_number INTEGER,
                move_json TEXT
            );
            CREATE TABLE game_players (game_id TEXT);
            CREATE TABLE game_initial_state (game_id TEXT);
            CREATE TABLE game_state_snapshots (game_id TEXT, move_number INTEGER, state_json TEXT);
            CREATE TABLE game_history_entries (game_id TEXT, move_number INTEGER, entry_json TEXT);
            CREATE TABLE game_choices (game_id TEXT, move_number INTEGER, choice_json TEXT);
            CREATE TABLE game_nnue_features (game_id TEXT, move_number INTEGER, features BLOB);
            """
            + extra_sql
        )
    return db_path


def _game_ids(db_path: Path, table: str = "games") -> set[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return {row[0] for row in conn.execute(f"SELECT game_id FROM {table}")}


@dataclass
class _FakeSSHResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


@dataclass
class _FakeNode:
    name: str
    status: str = "ready"


def _install_fake_cluster(
    monkeypatch: pytest.MonkeyPatch,
    nodes: dict[str, _FakeNode],
    client_factory,
) -> None:
    fake_ssh_mod = types.ModuleType("app.core.ssh")
    fake_ssh_mod.get_ssh_client = client_factory
    fake_ssh_mod.SSHResult = _FakeSSHResult

    fake_cfg_mod = types.ModuleType("app.config.cluster_config")
    fake_cfg_mod.get_cluster_nodes = lambda: nodes
    fake_cfg_mod.ClusterNode = _FakeNode

    monkeypatch.setitem(sys.modules, "app.core.ssh", fake_ssh_mod)
    monkeypatch.setitem(sys.modules, "app.config.cluster_config", fake_cfg_mod)


# --- Fault (a): local scan deletes/filters recoverable games and >=90% healthy DBs ---


def test_local_scan_keeps_recoverable_play_evidence_and_inline_moves(tmp_path: Path) -> None:
    db = _create_normalized_db(
        tmp_path / "recoverable_only.db",
        """
        INSERT INTO games VALUES ('snap', 'square8', 2, 12, 'now', 'completed', 'selfplay', NULL);
        INSERT INTO game_state_snapshots VALUES ('snap', 12, '{"moveHistory":[]}');

        INSERT INTO games VALUES ('hist', 'square8', 2, 12, 'now', 'completed', 'selfplay', NULL);
        INSERT INTO game_history_entries VALUES ('hist', 1, '{}');

        INSERT INTO games VALUES ('choice', 'square8', 2, 12, 'now', 'completed', 'selfplay', NULL);
        INSERT INTO game_choices VALUES ('choice', 1, '{}');

        INSERT INTO games VALUES ('nnue', 'square8', 2, 12, 'now', 'completed', 'selfplay', NULL);
        INSERT INTO game_nnue_features VALUES ('nnue', 1, X'01');

        INSERT INTO games VALUES ('inline', 'square8', 2, 12, 'now', 'completed', 'selfplay', '[{"moveNumber":1}]');
        """,
    )

    info = cleanup.audit_database(db)
    assert info.recommendation == "keep"
    assert info.error

    rc = cleanup.run_local_scan([tmp_path], execute=True)
    assert rc == 0
    assert db.exists()
    assert list(tmp_path.glob("*.deleted_*")) == []
    assert _game_ids(db, "games") == {"snap", "hist", "choice", "nnue", "inline"}
    assert _game_ids(db, "game_state_snapshots") == {"snap"}
    assert _game_ids(db, "game_history_entries") == {"hist"}
    assert _game_ids(db, "game_choices") == {"choice"}
    assert _game_ids(db, "game_nnue_features") == {"nnue"}


def test_local_scan_90_percent_orphans_filters_instead_of_deleting_healthy_game(tmp_path: Path) -> None:
    inserts = [
        f"INSERT INTO games VALUES ('orphan_{i}', 'square8', 2, 10, 'now', 'completed', 'selfplay', NULL);"
        for i in range(9)
    ]
    inserts.append("INSERT INTO games VALUES ('healthy', 'square8', 2, 10, 'now', 'completed', 'selfplay', NULL);")
    inserts.append("INSERT INTO game_moves VALUES ('healthy', 1, '{\"type\":\"place_ring\"}');")
    db = _create_normalized_db(tmp_path / "ninety_percent_empty.db", "\n".join(inserts))

    info = cleanup.audit_database(db)
    assert info.recommendation == "filter"

    rc = cleanup.run_local_scan([tmp_path], execute=True)
    assert rc == 0
    assert db.exists()
    assert list(tmp_path.glob("*.deleted_*")) == []
    assert _game_ids(db, "games") == {"healthy"}
    assert _game_ids(db, "game_moves") == {"healthy"}


def test_local_scan_refuses_db_missing_move_json_column(tmp_path: Path) -> None:
    db = tmp_path / "missing_move_json.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                total_moves INTEGER,
                created_at TEXT,
                game_status TEXT
            );
            CREATE TABLE game_moves (game_id TEXT, move_number INTEGER);
            CREATE TABLE game_state_snapshots (game_id TEXT, move_number INTEGER, state_json TEXT);
            INSERT INTO games VALUES ('g1', 'square8', 2, 20, 'now', 'completed');
            INSERT INTO game_state_snapshots VALUES ('g1', 20, '{"moves":[1,2]}');
            """
        )
    before = db.read_bytes()

    info = cleanup.audit_database(db)
    assert info.recommendation == "skip"
    assert info.error

    rc = cleanup.run_local_scan([tmp_path], execute=True)
    assert rc == 0
    assert db.exists()
    assert db.read_bytes() == before
    assert _game_ids(db, "game_state_snapshots") == {"g1"}


# --- Fault (b): non-empty -wal or -journal must be refused ---


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
@pytest.mark.parametrize("backup", [True, False])
def test_delete_database_refuses_nonempty_wal_or_journal(tmp_path: Path, suffix: str, backup: bool) -> None:
    db = _create_normalized_db(tmp_path / f"active{suffix.replace('-', '_')}.db")
    sidecar = Path(f"{db}{suffix}")
    sidecar_payload = b"WAL-OR-JOURNAL-CONTAINING-NEWEST-GAMES"
    sidecar.write_bytes(sidecar_payload)
    db_before = db.read_bytes()

    info = cleanup.audit_database(db)
    assert info.recommendation == "skip"
    assert info.error

    ok, msg = cleanup.delete_database(db, backup=backup)
    assert not ok
    assert msg
    assert db.exists()
    assert db.read_bytes() == db_before
    assert sidecar.exists()
    assert sidecar.read_bytes() == sidecar_payload
    assert list(tmp_path.glob("*.deleted_*")) == []


def test_real_sqlite_uncheckpointed_wal_is_refused(tmp_path: Path) -> None:
    db = _create_normalized_db(tmp_path / "live_wal.db")
    conn = sqlite3.connect(db)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute("INSERT INTO games VALUES ('wal_game', 'square8', 2, 1, 'now', 'completed', 'selfplay', NULL)")
        conn.execute("INSERT INTO game_moves VALUES ('wal_game', 1, '{\"type\":\"place_ring\"}')")
        conn.commit()
        wal = Path(f"{db}-wal")
        assert wal.exists() and wal.stat().st_size > 0

        info = cleanup.audit_database(db)
        assert info.recommendation == "skip"
        ok, _ = cleanup.delete_database(db, backup=True)
        assert not ok
        assert db.exists() and wal.exists()
        assert cleanup.run_local_scan([tmp_path], execute=True) == 0
        assert _game_ids(db, "games") == {"wal_game"}
    finally:
        conn.close()


# --- Fault (c): cleanup_database (filter mode) must use batch 6 safe rule ---


def test_cleanup_database_preserves_unfinished_and_saved_positions(tmp_path: Path) -> None:
    db = _create_normalized_db(
        tmp_path / "filter_mixed.db",
        """
        INSERT INTO games VALUES ('healthy', 'square8', 2, 10, 'now', 'completed', 'selfplay', NULL);
        INSERT INTO game_moves VALUES ('healthy', 1, '{"type":"place_ring"}');

        INSERT INTO games VALUES ('active_game', 'square8', 2, 5, 'now', 'active', 'selfplay', NULL);
        INSERT INTO game_players VALUES ('active_game');

        INSERT INTO games VALUES ('snap_game', 'square8', 2, 10, 'now', 'completed', 'selfplay', NULL);
        INSERT INTO game_state_snapshots VALUES ('snap_game', 10, '{"state":"saved"}');

        INSERT INTO games VALUES ('choice_game', 'square8', 2, 10, 'now', 'completed', 'selfplay', NULL);
        INSERT INTO game_choices VALUES ('choice_game', 3, '{"choice":1}');

        INSERT INTO games VALUES ('zero_moves', 'square8', 2, 0, 'now', 'completed', 'selfplay', NULL);

        INSERT INTO games VALUES ('true_orphan', 'square8', 2, 10, 'now', 'completed', 'selfplay', NULL);
        INSERT INTO game_players VALUES ('true_orphan');
        INSERT INTO game_initial_state VALUES ('true_orphan');
        """,
    )

    action, removed = cleanup.cleanup_database(db, dry_run=False)
    assert action == "filtered"
    assert removed == 1
    assert _game_ids(db, "games") == {"healthy", "active_game", "snap_game", "choice_game", "zero_moves"}
    assert _game_ids(db, "game_state_snapshots") == {"snap_game"}
    assert _game_ids(db, "game_choices") == {"choice_game"}
    assert _game_ids(db, "game_players") == {"active_game"}
    assert _game_ids(db, "game_initial_state") == set()


# --- Fault (d) & (e): cluster scan unread errors, shlex.quote, refuse --cluster --execute ---


def test_cluster_scan_unread_remote_db_kept_and_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    commands: list[str] = []

    class FakeClient:
        def run(self, cmd: str, timeout: int = 30) -> _FakeSSHResult:
            commands.append(cmd)
            if "find " in cmd:
                return _FakeSSHResult(
                    0,
                    stdout="/data/locked.db\n/data/timeout.db\n/data/missing_col.db\n",
                )
            if "locked.db" in cmd:
                return _FakeSSHResult(
                    0,
                    stdout=json.dumps({"path": "/data/locked.db", "node": "node-1", "error": "database is locked"}),
                )
            if "timeout.db" in cmd:
                return _FakeSSHResult(124, stdout="", stderr="command timed out")
            if "missing_col.db" in cmd:
                return _FakeSSHResult(
                    0,
                    stdout=json.dumps(
                        {"path": "/data/missing_col.db", "node": "node-1", "error": "no such column: move_json"}
                    ),
                )
            raise AssertionError(f"Unexpected command: {cmd}")

    _install_fake_cluster(monkeypatch, {"node-1": _FakeNode("node-1")}, lambda _name: FakeClient())

    report_path = tmp_path / "cluster_report.json"
    rc = cleanup.run_cluster_scan(execute=False, json_output=report_path)
    assert rc == 0

    out = capsys.readouterr().out
    assert "Useless databases (100% empty): 0" in out
    assert not any(cmd.strip().startswith("mv ") for cmd in commands)

    report = json.loads(report_path.read_text())
    results = report["cluster_results"]
    assert "node-1:/data/locked.db" in results
    assert "node-1:/data/timeout.db" in results
    assert "node-1:/data/missing_col.db" in results
    for key in ("node-1:/data/locked.db", "node-1:/data/timeout.db", "node-1:/data/missing_col.db"):
        assert results[key].get("error")
        assert results[key].get("recommendation") == "skip"


def test_cluster_scan_quotes_remote_paths_and_refuses_execute(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tricky_path = "/data/games/o'brien $(touch pwned).db"
    commands: list[str] = []

    class FakeClient:
        def run(self, cmd: str, timeout: int = 30) -> _FakeSSHResult:
            commands.append(cmd)
            if "find " in cmd:
                return _FakeSSHResult(0, stdout=f"{tricky_path}\n")
            return _FakeSSHResult(
                0,
                stdout=json.dumps(
                    {
                        "path": tricky_path,
                        "node": "node-1",
                        "size_bytes": 4096,
                        "total_games": 1,
                        "games_with_moves": 1,
                        "total_moves": 5,
                        "read_complete": True,
                        "has_sidecar": False,
                    }
                ),
            )

    _install_fake_cluster(monkeypatch, {"node-1": _FakeNode("node-1")}, lambda _name: FakeClient())

    # --cluster --scan must safely shlex.quote tricky remote paths
    rc_scan = cleanup.run_cluster_scan(execute=False)
    assert rc_scan == 0
    audit_cmds = [c for c in commands if "python3 -c" in c]
    assert len(audit_cmds) == 1
    assert shlex.quote(tricky_path) in audit_cmds[0]
    assert f"path = '{tricky_path}'" not in audit_cmds[0]

    # --cluster --execute must refuse with a clear message and issue zero mv/delete commands
    commands.clear()
    rc_exec = cleanup.run_cluster_scan(execute=True)
    out = capsys.readouterr().out
    assert rc_exec != 0
    assert "refus" in out.lower() or "disabled" in out.lower()
    assert commands == []


# --- Fault (f): empty file or missing games table (with or without -wal) ---


@pytest.mark.parametrize("with_wal", [True, False])
def test_empty_file_and_missing_games_table_are_never_deleted(tmp_path: Path, with_wal: bool) -> None:
    empty_db = tmp_path / "empty_zero.db"
    empty_db.write_bytes(b"")

    no_games_db = tmp_path / "no_games_table.db"
    with closing(sqlite3.connect(no_games_db)) as conn:
        conn.execute("CREATE TABLE other_meta (k TEXT, v TEXT)")
        conn.execute("INSERT INTO other_meta VALUES ('a', 'b')")

    for db in (empty_db, no_games_db):
        if with_wal:
            Path(f"{db}-wal").write_bytes(b"NON-EMPTY-WAL-DATA")

    assert cleanup.audit_database(empty_db).recommendation == "skip"
    assert cleanup.audit_database(no_games_db).recommendation == "skip"

    rc = cleanup.run_local_scan([tmp_path], execute=True)
    assert rc == 0
    assert empty_db.exists()
    assert no_games_db.exists()
    assert list(tmp_path.glob("*.deleted_*")) == []
    if with_wal:
        assert Path(f"{empty_db}-wal").read_bytes() == b"NON-EMPTY-WAL-DATA"
        assert Path(f"{no_games_db}-wal").read_bytes() == b"NON-EMPTY-WAL-DATA"


# --- Wanted behaviour: truly empty recognized layout and all-orphan DBs can be deleted ---


def test_local_scan_deletes_empty_recognized_layout_and_all_orphan_db_and_writes_json(tmp_path: Path) -> None:
    empty_recognized = _create_normalized_db(tmp_path / "empty_recognized.db")
    all_orphans = _create_normalized_db(
        tmp_path / "all_orphans.db",
        """
        INSERT INTO games VALUES ('o1', 'square8', 2, 10, 'now', 'completed', 'selfplay', NULL);
        INSERT INTO games VALUES ('o2', 'square8', 2, 15, 'now', 'finished', 'selfplay', NULL);
        """,
    )
    canonical_orphans = _create_normalized_db(
        tmp_path / "canonical_orphans.db",
        "INSERT INTO games VALUES ('o3', 'square8', 2, 10, 'now', 'completed', 'selfplay', NULL);",
    )

    assert cleanup.audit_database(empty_recognized).recommendation == "delete"
    assert cleanup.audit_database(all_orphans).recommendation == "delete"
    assert cleanup.audit_database(canonical_orphans).recommendation == "delete"

    report_path = tmp_path / "report.json"
    rc = cleanup.run_local_scan([tmp_path], execute=True, json_output=report_path)
    assert rc == 0

    assert not empty_recognized.exists()
    assert not all_orphans.exists()
    assert len(list(tmp_path.glob("empty_recognized.db.deleted_*"))) == 1
    assert len(list(tmp_path.glob("all_orphans.db.deleted_*"))) == 1
    # Canonical protected by default
    assert canonical_orphans.exists()
    assert _game_ids(canonical_orphans, "games") == {"o3"}

    report = json.loads(report_path.read_text())
    assert "timestamp" in report
    assert report["summary"]["total_databases"] == 3
    assert report["summary"]["to_delete"] == 2
    assert report["summary"]["skipped_canonical"] == 1
    assert len(report["databases"]) == 3
