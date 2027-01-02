"""Regression tests for scripts/quarantine_non_canonical_games.py."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from scripts import quarantine_non_canonical_games as qnc


def _create_games_db(
    db_path: Path,
    *,
    include_parity_checked_at: bool = True,
    rows: list[tuple[str, str | None, str | None]] | None = None,
) -> None:
    cols = "game_id TEXT PRIMARY KEY, source TEXT, parity_status TEXT"
    if include_parity_checked_at:
        cols += ", parity_checked_at TEXT"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(f"CREATE TABLE games ({cols})")
        conn.execute("CREATE TABLE game_moves (game_id TEXT, phase TEXT)")
        for game_id, source, status in rows or []:
            if include_parity_checked_at:
                conn.execute(
                    "INSERT INTO games (game_id, source, parity_status, parity_checked_at) "
                    "VALUES (?, ?, ?, NULL)",
                    (game_id, source, status),
                )
            else:
                conn.execute(
                    "INSERT INTO games (game_id, source, parity_status) VALUES (?, ?, ?)",
                    (game_id, source, status),
                )
        conn.commit()


def test_quarantine_games_handles_more_than_sqlite_variable_limit(tmp_path: Path) -> None:
    """Source breakdown and UPDATE stay within bounded 500-item batches (no unbatched IN clause)."""
    db_path = tmp_path / "large.db"
    count = 1_250
    rows = [(f"g-{i}", "p2p", "pending") for i in range(count)]
    _create_games_db(db_path, rows=rows)

    sql_statements: list[str] = []
    with closing(sqlite3.connect(db_path)) as conn:
        conn.set_trace_callback(sql_statements.append)
        result = qnc.quarantine_games(conn, dry_run=False)
        conn.set_trace_callback(None)
        quarantined = conn.execute(
            "SELECT COUNT(*) FROM games WHERE parity_status = 'non_canonical_history'"
        ).fetchone()[0]

    assert result.total_games == count
    assert result.non_canonical_games == count
    assert result.games_quarantined == count
    assert quarantined == count
    assert all(stmt.count(",") < 505 for stmt in sql_statements), (
        "Unbounded IN (...) statement detected"
    )


def test_quarantine_games_commit_works_without_parity_checked_at_column(tmp_path: Path) -> None:
    """Legacy DBs without parity_checked_at column must still quarantine cleanly."""
    db_path = tmp_path / "legacy.db"
    _create_games_db(
        db_path,
        include_parity_checked_at=False,
        rows=[
            ("good-1", "soak_test", "pending"),
            ("bad-1", "p2p", "pending"),
        ],
    )

    with closing(sqlite3.connect(db_path)) as conn:
        result = qnc.quarantine_games(conn, dry_run=False)
        statuses = dict(conn.execute("SELECT game_id, parity_status FROM games").fetchall())

    assert result.canonical_games == 1
    assert result.non_canonical_games == 1
    assert result.games_quarantined == 1
    assert statuses == {"good-1": "pending", "bad-1": "non_canonical_history"}


def test_main_rejects_directory_db_and_protects_symlink_target_sidecars_on_commit(
    tmp_path: Path,
) -> None:
    """CLI rejects directory --db with exit 2 and preserves symlink-target -wal/-journal on 0-byte DBs."""
    with pytest.raises(SystemExit) as dir_exc:
        qnc.main(["--db", str(tmp_path)])
    assert dir_exc.value.code == 2

    for suffix in ("-wal", "-journal"):
        real_dir = tmp_path / f"real_{suffix.strip('-')}"
        link_dir = tmp_path / f"link_{suffix.strip('-')}"
        real_dir.mkdir()
        link_dir.mkdir()

        target_db = real_dir / "pending.db"
        target_db.write_bytes(b"")
        sidecar = Path(f"{target_db}{suffix}")
        sidecar_bytes = b"precious-pending-sidecar-bytes"
        sidecar.write_bytes(sidecar_bytes)

        alias_db = link_dir / "alias.db"
        alias_db.symlink_to(target_db)

        with pytest.raises((sqlite3.OperationalError, SystemExit)):
            qnc.main(["--db", str(alias_db), "--commit"])

        assert sidecar.exists()
        assert sidecar.read_bytes() == sidecar_bytes


def test_main_dry_run_and_commit_end_to_end(tmp_path: Path) -> None:
    """Negative control: --dry-run leaves DB untouched; --commit updates only non-canonical rows and timestamp."""
    db_path = tmp_path / "canonical.db"
    _create_games_db(
        db_path,
        include_parity_checked_at=True,
        rows=[
            ("keep-1", "soak_test", "pending"),
            ("drop-1", "p2p", "pending"),
        ],
    )

    assert qnc.main(["--db", str(db_path), "--dry-run"]) == 0
    with closing(sqlite3.connect(db_path)) as conn:
        statuses = dict(conn.execute("SELECT game_id, parity_status FROM games").fetchall())
    assert statuses == {"keep-1": "pending", "drop-1": "pending"}

    assert qnc.main(["--db", str(db_path), "--commit"]) == 0
    with closing(sqlite3.connect(db_path)) as conn:
        rows = {
            gid: (status, checked_at)
            for gid, status, checked_at in conn.execute(
                "SELECT game_id, parity_status, parity_checked_at FROM games"
            ).fetchall()
        }
    assert rows["keep-1"] == ("pending", None)
    assert rows["drop-1"][0] == "non_canonical_history"
    assert rows["drop-1"][1] is not None
