"""Tests for consolidate_selfplay.py script.

These tests prevent the critical bug where existing canonical data was deleted
during consolidation. See incident on Jan 2, 2026 where 235K+ games were lost.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import consolidate_selfplay
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def create_test_db(path: Path, num_games: int = 5, game_status: str = "complete") -> list[str]:
    """Create a test database with games.

    Returns list of game IDs created.
    """
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                game_status TEXT,
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS game_moves (
                game_id TEXT,
                move_number INTEGER,
                move_type TEXT,
                PRIMARY KEY (game_id, move_number)
            )
        """)

        game_ids = []
        for _ in range(num_games):
            game_id = str(uuid.uuid4())
            game_ids.append(game_id)
            conn.execute(
                "INSERT INTO games VALUES (?, ?, ?, ?, ?)",
                (game_id, "hex8", 2, game_status, "2026-01-01"),
            )
            for move_num in range(3):
                conn.execute(
                    "INSERT INTO game_moves VALUES (?, ?, ?)",
                    (game_id, move_num, "place_ring"),
                )

        conn.commit()
        return game_ids
    finally:
        conn.close()


class TrackingConnection:
    """Wrap a real sqlite3.Connection to record close() calls and optionally fail execute()."""

    def __init__(self, real_conn: sqlite3.Connection, *, fail_execute: Exception | None = None) -> None:
        self._conn = real_conn
        self._fail_execute = fail_execute
        self.closed = False

    def execute(self, *args, **kwargs):
        if self._fail_execute is not None:
            raise self._fail_execute
        return self._conn.execute(*args, **kwargs)

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        self.closed = True
        self._conn.close()


class TestConsolidateSelfplay:
    """Test consolidate_selfplay.py behavior."""

    def test_no_destructive_unlink_in_source(self) -> None:
        """Verify the source code NEVER unlinks or removes any database file."""
        script_path = Path(consolidate_selfplay.__file__)
        source = script_path.read_text()
        lines = source.split("\n")

        forbidden_patterns = (
            ".unlink(",
            "os.remove(",
            "os.unlink(",
        )

        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for pattern in forbidden_patterns:
                assert pattern not in line, (
                    f"Found forbidden deletion call {pattern!r} at line {i + 1}: {line}\n"
                    "consolidate_selfplay.py must never delete canonical databases or sidecars."
                )

    def test_has_critical_warning_comment(self) -> None:
        """Verify the source has the critical warning comment."""
        script_path = Path(consolidate_selfplay.__file__)
        source = script_path.read_text()

        assert "CRITICAL: Do NOT add dest_db.unlink() here!" in source, (
            "Missing critical warning comment about not adding unlink"
        )
        assert "235K+ games were lost" in source or "games were lost" in source, (
            "Missing reference to the data loss incident"
        )

    def test_docstring_mentions_merge(self) -> None:
        """Verify docstring explicitly says MERGE, not replace."""
        script_path = Path(consolidate_selfplay.__file__)
        source = script_path.read_text()

        assert "MERGE" in source.upper(), "Docstring should mention MERGE behavior"
        assert "does NOT delete" in source or "does not delete" in source.lower(), (
            "Docstring should explicitly say it does NOT delete existing data"
        )

    def test_existing_db_preserved_during_consolidation(self, tmp_path: Path) -> None:
        """Existing canonical DB data is preserved and new games are merged."""
        canonical_dir = tmp_path / "data" / "games"
        canonical_dir.mkdir(parents=True)
        canonical_db = canonical_dir / "canonical_hex8_2p.db"
        existing_game_ids = create_test_db(canonical_db, num_games=10)

        source_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid" / "hex8_2p" / "node1"
        source_dir.mkdir(parents=True)
        new_game_ids = create_test_db(source_dir / "games.db", num_games=5)

        final_count = consolidate_selfplay.consolidate_config(
            "hex8_2p",
            base_dir=tmp_path / "data" / "selfplay" / "p2p_hybrid",
            dest_dir=canonical_dir,
        )
        assert final_count == 15

        conn = sqlite3.connect(str(canonical_db))
        try:
            remaining_ids = {r[0] for r in conn.execute("SELECT game_id FROM games").fetchall()}
        finally:
            conn.close()

        for gid in existing_game_ids:
            assert gid in remaining_ids, f"Existing game {gid} was deleted during consolidation!"
        for gid in new_game_ids:
            assert gid in remaining_ids, f"New game {gid} was not merged!"

    def test_insert_or_ignore_prevents_duplicates(self, tmp_path: Path) -> None:
        """Test that INSERT OR IGNORE prevents duplicate game IDs."""
        db_path = tmp_path / "test.db"

        game_id = str(uuid.uuid4())
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("""
                CREATE TABLE games (
                    game_id TEXT PRIMARY KEY,
                    game_status TEXT
                )
            """)
            conn.execute("INSERT INTO games VALUES (?, ?)", (game_id, "complete"))
            conn.commit()

            conn.execute("INSERT OR IGNORE INTO games VALUES (?, ?)", (game_id, "different"))
            conn.commit()

            result = conn.execute("SELECT * FROM games").fetchall()
            assert len(result) == 1, "INSERT OR IGNORE should prevent duplicates"
            assert result[0][1] == "complete", "Original data should be preserved"
        finally:
            conn.close()

    def test_only_complete_games_imported(self) -> None:
        """Test that only complete/completed games are imported."""
        script_path = Path(consolidate_selfplay.__file__)
        source = script_path.read_text()

        assert "game_status IN ('complete', 'completed')" in source, (
            "Should only import complete/completed games"
        )


class TestConsolidateSelfplaySafety:
    """Tests for error handling, non-deletion, 0-byte handling, and connection cleanup."""

    def test_locked_db_stops_config_leaves_files_closes_conn_and_main_continues(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A locked canonical DB must not be deleted; other configs still run and main exits non-zero."""
        canonical_dir = tmp_path / "data" / "games"
        canonical_dir.mkdir(parents=True)
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        # hex8_2p: existing canonical DB + sidecars that will raise "database is locked"
        locked_db = canonical_dir / "canonical_hex8_2p.db"
        existing_ids = create_test_db(locked_db, num_games=4)
        locked_bytes = locked_db.read_bytes()
        wal_file = canonical_dir / "canonical_hex8_2p.db-wal"
        shm_file = canonical_dir / "canonical_hex8_2p.db-shm"
        wal_file.write_bytes(b"wal-payload-hex8")
        shm_file.write_bytes(b"shm-payload-hex8")

        hex_src = selfplay_dir / "hex8_2p" / "node1"
        hex_src.mkdir(parents=True)
        create_test_db(hex_src / "games.db", num_games=3)

        # square8_2p: healthy config that must still be consolidated
        sq_src = selfplay_dir / "square8_2p" / "node1"
        sq_src.mkdir(parents=True)
        sq_ids = create_test_db(sq_src / "games.db", num_games=2)

        real_connect = sqlite3.connect
        tracked_conns: list[TrackingConnection] = []

        def fake_connect(path: str, *args, **kwargs):
            conn = real_connect(path, *args, **kwargs)
            fail_exc = (
                sqlite3.OperationalError("database is locked")
                if locked_db.name in str(path)
                else None
            )
            wrapper = TrackingConnection(conn, fail_execute=fail_exc)
            tracked_conns.append(wrapper)
            return wrapper

        monkeypatch.setattr(consolidate_selfplay.sqlite3, "connect", fake_connect)

        exit_code = consolidate_selfplay.main(base_dir=selfplay_dir, dest_dir=canonical_dir)
        captured = capsys.readouterr()

        assert exit_code == 1
        assert "hex8_2p" in captured.err
        assert "database is locked" in captured.err

        # Locked DB and its -wal/-shm sidecars were left completely intact and nothing imported.
        assert locked_db.exists()
        assert locked_db.read_bytes() == locked_bytes
        assert wal_file.read_bytes() == b"wal-payload-hex8"
        assert shm_file.read_bytes() == b"shm-payload-hex8"

        # Restore real connect to verify row counts on both DBs.
        monkeypatch.setattr(consolidate_selfplay.sqlite3, "connect", real_connect)
        conn = real_connect(str(locked_db))
        try:
            assert {r[0] for r in conn.execute("SELECT game_id FROM games").fetchall()} == set(existing_ids)
        finally:
            conn.close()

        sq_db = canonical_dir / "canonical_square8_2p.db"
        assert sq_db.exists()
        conn = real_connect(str(sq_db))
        try:
            assert {r[0] for r in conn.execute("SELECT game_id FROM games").fetchall()} == set(sq_ids)
        finally:
            conn.close()

        # Every opened connection, including the failed one, was closed.
        assert tracked_conns
        assert all(c.closed for c in tracked_conns)

    def test_db_that_can_be_read_but_not_written_is_a_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """While another program writes, counting works but nothing can be imported."""
        canonical_dir = tmp_path / "games"
        canonical_dir.mkdir()
        canonical_db = canonical_dir / "canonical_hex8_2p.db"
        create_test_db(canonical_db, num_games=2)
        src_dir = tmp_path / "source" / "hex8_2p" / "node1"
        src_dir.mkdir(parents=True)
        create_test_db(src_dir / "games.db", num_games=3)

        real_connect = sqlite3.connect
        writer = real_connect(str(canonical_db))
        monkeypatch.setattr(
            consolidate_selfplay.sqlite3, "connect", lambda *a, **kw: real_connect(*a, **{**kw, "timeout": 0})
        )
        try:
            writer.execute("BEGIN IMMEDIATE")
            assert consolidate_selfplay.main(base_dir=tmp_path / "source", dest_dir=canonical_dir) == 1
        finally:
            writer.close()
        assert "hex8_2p" in capsys.readouterr().err

        assert consolidate_selfplay.main(base_dir=tmp_path / "source", dest_dir=canonical_dir) == 0
        reader = real_connect(str(canonical_db))
        try:
            assert reader.execute("SELECT COUNT(*) FROM games").fetchone() == (5,)
        finally:
            reader.close()

    def test_damaged_db_with_readable_games_gets_no_new_ones(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Its list of free pages names pages in use, so that new games would overwrite old ones."""
        canonical_dir = tmp_path / "games"
        canonical_dir.mkdir()
        damaged = canonical_dir / "canonical_hex8_2p.db"
        create_test_db(damaged, num_games=40)
        with closing(sqlite3.connect(damaged)) as conn, conn:
            conn.execute("CREATE TABLE gone (value BLOB)")
            conn.executemany("INSERT INTO gone VALUES (zeroblob(3000))", [()] * 10)
            conn.execute("DROP TABLE gone")
        with closing(sqlite3.connect(damaged)) as conn:
            (page_size,) = conn.execute("PRAGMA page_size").fetchone()
            used = [page for (page,) in conn.execute("SELECT rootpage FROM sqlite_master ORDER BY rootpage")]
        data = bytearray(damaged.read_bytes())
        trunk = (int.from_bytes(data[32:36], "big") - 1) * page_size
        data[trunk + 8 : trunk + 12] = used[-1].to_bytes(4, "big")
        damaged.write_bytes(data)

        for config in ("hex8_2p", "square8_2p"):
            source = tmp_path / "source" / config / "node1"
            source.mkdir(parents=True)
            create_test_db(source / "games.db", num_games=3)

        assert consolidate_selfplay.main(base_dir=tmp_path / "source", dest_dir=canonical_dir) == 1
        assert "it is damaged" in capsys.readouterr().err
        assert damaged.read_bytes() == data
        assert not list(canonical_dir.glob("canonical_hex8_2p.db-*"))
        with closing(sqlite3.connect(damaged)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (40,)
        with closing(sqlite3.connect(canonical_dir / "canonical_square8_2p.db")) as conn:
            assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (3,)

    def test_corrupt_db_left_alone_and_connection_closed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """An unreadable/corrupt canonical DB and its sidecars are left untouched and nothing is imported."""
        canonical_dir = tmp_path / "data" / "games"
        canonical_dir.mkdir(parents=True)
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        corrupt_db = canonical_dir / "canonical_hex8_2p.db"
        corrupt_db.write_bytes(b"not a valid sqlite database")
        wal_file = canonical_dir / "canonical_hex8_2p.db-wal"
        shm_file = canonical_dir / "canonical_hex8_2p.db-shm"
        wal_file.write_bytes(b"wal-bytes")
        shm_file.write_bytes(b"shm-bytes")

        src_dir = selfplay_dir / "hex8_2p" / "node1"
        src_dir.mkdir(parents=True)
        create_test_db(src_dir / "games.db", num_games=3)

        real_connect = sqlite3.connect
        tracked_conns: list[TrackingConnection] = []

        def tracking_connect(path: str, *args, **kwargs):
            wrapper = TrackingConnection(real_connect(path, *args, **kwargs))
            tracked_conns.append(wrapper)
            return wrapper

        monkeypatch.setattr(consolidate_selfplay.sqlite3, "connect", tracking_connect)

        result = consolidate_selfplay.consolidate_config(
            "hex8_2p",
            base_dir=selfplay_dir,
            dest_dir=canonical_dir,
        )
        captured = capsys.readouterr()

        assert result is None
        assert "hex8_2p" in captured.err
        assert corrupt_db.read_bytes() == b"not a valid sqlite database"
        assert wal_file.read_bytes() == b"wal-bytes"
        assert shm_file.exists()
        assert len(tracked_conns) == 1
        assert tracked_conns[0].closed

    def test_wal_mode_db_counts_and_merges_without_losing_wal_games(
        self,
        tmp_path: Path,
    ) -> None:
        """A valid WAL-mode canonical DB with existing games is counted and merged safely."""
        canonical_dir = tmp_path / "data" / "games"
        canonical_dir.mkdir(parents=True)
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        canonical_db = canonical_dir / "canonical_hex8_2p.db"
        conn = sqlite3.connect(str(canonical_db))
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        finally:
            conn.close()
        existing_ids = create_test_db(canonical_db, num_games=3)

        src_dir = selfplay_dir / "hex8_2p" / "node1"
        src_dir.mkdir(parents=True)
        new_ids = create_test_db(src_dir / "games.db", num_games=2)

        result = consolidate_selfplay.consolidate_config(
            "hex8_2p",
            base_dir=selfplay_dir,
            dest_dir=canonical_dir,
        )

        assert result == 5
        conn = sqlite3.connect(str(canonical_db))
        try:
            all_ids = {r[0] for r in conn.execute("SELECT game_id FROM games").fetchall()}
        finally:
            conn.close()
        assert all_ids == set(existing_ids) | set(new_ids)

    def test_zero_byte_db_without_wal_initialized_in_place_without_deleting(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A 0-byte canonical DB with no -wal beside it is initialized in place without unlinking."""
        canonical_dir = tmp_path / "data" / "games"
        canonical_dir.mkdir(parents=True)
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        empty_db = canonical_dir / "canonical_hex8_2p.db"
        empty_db.write_bytes(b"")
        inode_before = empty_db.stat().st_ino

        src_dir = selfplay_dir / "hex8_2p" / "node1"
        src_dir.mkdir(parents=True)
        source_ids = create_test_db(src_dir / "games.db", num_games=4)

        unlinked: list[Path] = []
        real_unlink = Path.unlink

        def spy_unlink(self: Path, *args, **kwargs):
            unlinked.append(self)
            return real_unlink(self, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", spy_unlink)

        result = consolidate_selfplay.consolidate_config(
            "hex8_2p",
            base_dir=selfplay_dir,
            dest_dir=canonical_dir,
        )

        assert result == 4
        assert not unlinked
        assert empty_db.stat().st_ino == inode_before

        conn = sqlite3.connect(str(empty_db))
        try:
            imported_ids = {r[0] for r in conn.execute("SELECT game_id FROM games").fetchall()}
        finally:
            conn.close()
        assert imported_ids == set(source_ids)

    def test_zero_byte_db_with_wal_is_not_treated_as_empty_new_db(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A 0-byte DB with a -wal file beside it is not overwritten as a fresh DB."""
        canonical_dir = tmp_path / "data" / "games"
        canonical_dir.mkdir(parents=True)
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        zero_db = canonical_dir / "canonical_hex8_2p.db"
        zero_db.write_bytes(b"")
        wal_file = canonical_dir / "canonical_hex8_2p.db-wal"
        shm_file = canonical_dir / "canonical_hex8_2p.db-shm"
        wal_file.write_bytes(b"uncheckpointed-wal-data")
        shm_file.write_bytes(b"shm-data")

        src_dir = selfplay_dir / "hex8_2p" / "node1"
        src_dir.mkdir(parents=True)
        create_test_db(src_dir / "games.db", num_games=2)

        result = consolidate_selfplay.consolidate_config(
            "hex8_2p",
            base_dir=selfplay_dir,
            dest_dir=canonical_dir,
        )
        captured = capsys.readouterr()

        assert result is None
        assert "hex8_2p" in captured.err
        assert zero_db.read_bytes() == b""
        assert wal_file.read_bytes() == b"uncheckpointed-wal-data"
        assert shm_file.read_bytes() == b"shm-data"

    def test_source_db_error_closes_all_connections(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An error reading a source DB still closes both source and destination connections."""
        canonical_dir = tmp_path / "data" / "games"
        canonical_dir.mkdir(parents=True)
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        canonical_db = canonical_dir / "canonical_hex8_2p.db"
        create_test_db(canonical_db, num_games=2)

        bad_src_dir = selfplay_dir / "hex8_2p" / "node_bad"
        bad_src_dir.mkdir(parents=True)
        (bad_src_dir / "games.db").write_bytes(b"corrupt source db")

        real_connect = sqlite3.connect
        tracked_conns: list[TrackingConnection] = []

        def tracking_connect(path: str, *args, **kwargs):
            wrapper = TrackingConnection(real_connect(path, *args, **kwargs))
            tracked_conns.append(wrapper)
            return wrapper

        monkeypatch.setattr(consolidate_selfplay.sqlite3, "connect", tracking_connect)

        result = consolidate_selfplay.consolidate_config(
            "hex8_2p",
            base_dir=selfplay_dir,
            dest_dir=canonical_dir,
        )

        assert result == 2
        assert len(tracked_conns) == 3  # existing_conn, dest_conn, bad src_conn
        assert all(c.closed for c in tracked_conns)


@pytest.fixture(scope="module")
def real_played_game():
    """Play 8 real moves on HEX8 2p for real GameReplayDB consolidation tests."""
    initial = state = create_initial_state(BoardType.HEX8, num_players=2)
    moves, states = [], [initial]
    for _ in range(8):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            requirement = GameEngine.get_phase_requirement(state, state.current_player)
            move = GameEngine.synthesize_bookkeeping_move(requirement, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move)
        states.append(state)
    return moves, states


@pytest.fixture
def make_real_db(real_played_game):
    """Create a real GameReplayDB database with real moves."""
    moves, states = real_played_game

    def _make(path: Path, game_move_counts: dict[str, int]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        db = GameReplayDB(str(path))
        for game_id, count in game_move_counts.items():
            db.store_game(
                game_id=game_id,
                initial_state=states[0],
                final_state=states[count],
                moves=moves[:count],
                metadata={"source": "test_consolidate_selfplay"},
            )
        db.close()
        with closing(sqlite3.connect(str(path))) as conn, conn:
            for game_id in game_move_counts:
                conn.execute(
                    "UPDATE games SET game_status = 'completed' WHERE game_id = ?",
                    (game_id,),
                )
        return path

    return _make


def _move_counts(db_path: Path) -> dict[str, int]:
    with closing(sqlite3.connect(str(db_path))) as conn:
        return dict(
            conn.execute(
                "SELECT g.game_id, (SELECT COUNT(*) FROM game_moves m WHERE m.game_id = g.game_id) "
                "FROM games g"
            ).fetchall()
        )


class TestConsolidateSelfplayRealSchemaSafety:
    """Real GameReplayDB tests (with enforce_moves_on_insert trigger) for Batch 18 Item 3."""

    def test_merges_finished_games_into_real_target_with_moves_trigger(
        self, tmp_path: Path, make_real_db
    ) -> None:
        canonical_dir = tmp_path / "data" / "games"
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        canonical_db = make_real_db(canonical_dir / "canonical_hex8_2p.db", {"existing-1": 8})
        make_real_db(selfplay_dir / "hex8_2p" / "node1" / "games.db", {"new-1": 8, "new-2": 6})

        exit_code = consolidate_selfplay.main(base_dir=selfplay_dir, dest_dir=canonical_dir)

        assert exit_code == 0
        assert _move_counts(canonical_db) == {"existing-1": 8, "new-1": 8, "new-2": 6}
        with closing(sqlite3.connect(str(canonical_db))) as conn:
            triggers = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")
            }
            starts = conn.execute("SELECT COUNT(*) FROM game_initial_state").fetchone()[0]
        assert "enforce_moves_on_insert" in triggers
        assert starts == 3

    def test_zero_byte_source_with_wal_first_is_never_opened_and_exits_one(
        self,
        tmp_path: Path,
        make_real_db,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        canonical_dir = tmp_path / "data" / "games"
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        # node_a sorts before node_b so it is source_dbs[0] when schema is created
        bad_dir = selfplay_dir / "hex8_2p" / "node_a"
        bad_dir.mkdir(parents=True)
        bad_db = bad_dir / "games.db"
        bad_wal = bad_dir / "games.db-wal"
        bad_db.write_bytes(b"")
        bad_wal.write_bytes(b"uncheckpointed-source-games")

        make_real_db(selfplay_dir / "hex8_2p" / "node_b" / "games.db", {"good-1": 8})

        opened_paths: list[str] = []
        real_connect = sqlite3.connect

        def spy_connect(path: str, *args, **kwargs):
            opened_paths.append(str(path))
            return real_connect(path, *args, **kwargs)

        monkeypatch.setattr(consolidate_selfplay.sqlite3, "connect", spy_connect)

        exit_code = consolidate_selfplay.main(base_dir=selfplay_dir, dest_dir=canonical_dir)
        captured = capsys.readouterr()

        assert exit_code == 1
        assert str(bad_db) in captured.err
        assert bad_db.read_bytes() == b""
        assert bad_wal.read_bytes() == b"uncheckpointed-source-games"
        assert not any(str(bad_db) in p for p in opened_paths)

        canonical_db = canonical_dir / "canonical_hex8_2p.db"
        assert _move_counts(canonical_db) == {"good-1": 8}

    def test_move_insert_failure_rolls_back_game_savepoint_and_exits_one(
        self,
        tmp_path: Path,
        make_real_db,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        canonical_dir = tmp_path / "data" / "games"
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        canonical_db = make_real_db(canonical_dir / "canonical_hex8_2p.db", {"existing-1": 8})
        make_real_db(
            selfplay_dir / "hex8_2p" / "node1" / "games.db",
            {"bad-move-game": 8, "good-game": 8},
        )

        # Fail inserts into game_moves for 'bad-move-game' on move_number == 3
        with closing(sqlite3.connect(str(canonical_db))) as conn, conn:
            conn.execute("""
                CREATE TRIGGER fail_one_move
                BEFORE INSERT ON game_moves
                WHEN NEW.game_id = 'bad-move-game' AND NEW.move_number = 3
                BEGIN
                    SELECT RAISE(ABORT, 'simulated move write failure');
                END
            """)

        exit_code = consolidate_selfplay.main(base_dir=selfplay_dir, dest_dir=canonical_dir)
        captured = capsys.readouterr()

        assert exit_code == 1
        assert "1 game(s) failed" in captured.err
        assert "bad-move-game" in captured.err
        # The failed game's games row and earlier moves were rolled back; good-game succeeded.
        assert _move_counts(canonical_db) == {"existing-1": 8, "good-game": 8}

    def test_existing_target_game_without_moves_is_reported_not_repaired(
        self,
        tmp_path: Path,
        make_real_db,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        canonical_dir = tmp_path / "data" / "games"
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        canonical_db = make_real_db(canonical_dir / "canonical_hex8_2p.db", {"orphan-1": 8})
        with closing(sqlite3.connect(str(canonical_db))) as conn, conn:
            conn.execute("DELETE FROM game_moves WHERE game_id = 'orphan-1'")
        assert _move_counts(canonical_db) == {"orphan-1": 0}

        make_real_db(
            selfplay_dir / "hex8_2p" / "node1" / "games.db",
            {"orphan-1": 8, "fresh-1": 8},
        )

        exit_code = consolidate_selfplay.main(base_dir=selfplay_dir, dest_dir=canonical_dir)
        captured = capsys.readouterr()

        assert exit_code == 0
        assert "orphan-1" in captured.err
        assert "without any moves" in captured.err
        # Must NOT repair orphan-1; fresh-1 is still added with all 8 moves.
        assert _move_counts(canonical_db) == {"orphan-1": 0, "fresh-1": 8}

    def test_reordered_columns_insert_by_name_not_position(
        self, tmp_path: Path, make_real_db
    ) -> None:
        canonical_dir = tmp_path / "data" / "games"
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        canonical_db = make_real_db(canonical_dir / "canonical_hex8_2p.db", {"base-1": 8})
        template_db = make_real_db(tmp_path / "template.db", {"reordered-1": 8})

        # Rebuild source with games and game_moves columns in reversed order (game_id not col 0)
        src_db = selfplay_dir / "hex8_2p" / "node1" / "games.db"
        src_db.parent.mkdir(parents=True, exist_ok=True)
        with (
            closing(sqlite3.connect(str(template_db))) as tpl,
            closing(sqlite3.connect(str(src_db))) as src,
        ):
            for table in ("games", "game_moves"):
                cols_info = tpl.execute(f"PRAGMA table_info({table})").fetchall()
                rev_cols = list(reversed(cols_info))
                col_defs = ", ".join(f'"{c[1]}" {c[2] or "TEXT"}' for c in rev_cols)
                src.execute(f"CREATE TABLE {table} ({col_defs})")
                col_names = ", ".join(f'"{c[1]}"' for c in rev_cols)
                rows = tpl.execute(f"SELECT {col_names} FROM {table}").fetchall()
                placeholders = ", ".join("?" * len(rev_cols))
                src.executemany(
                    f"INSERT INTO {table} ({col_names}) VALUES ({placeholders})", rows
                )
            src.commit()

        exit_code = consolidate_selfplay.main(base_dir=selfplay_dir, dest_dir=canonical_dir)

        assert exit_code == 0
        assert _move_counts(canonical_db) == {"base-1": 8, "reordered-1": 8}
        with closing(sqlite3.connect(str(canonical_db))) as conn:
            row = conn.execute(
                "SELECT board_type, num_players, game_status FROM games WHERE game_id = 'reordered-1'"
            ).fetchone()
        assert row == ("hex8", 2, "completed")

    def test_missing_target_column_counts_game_failed_names_column_and_exits_one(
        self,
        tmp_path: Path,
        make_real_db,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        canonical_dir = tmp_path / "data" / "games"
        selfplay_dir = tmp_path / "data" / "selfplay" / "p2p_hybrid"

        canonical_db = make_real_db(canonical_dir / "canonical_hex8_2p.db", {"base-1": 8})
        src_db = make_real_db(
            selfplay_dir / "hex8_2p" / "node1" / "games.db",
            {"extra-col-game": 8},
        )
        with closing(sqlite3.connect(str(src_db))) as conn, conn:
            conn.execute("ALTER TABLE games ADD COLUMN extra_metadata_col TEXT DEFAULT 'v1'")

        exit_code = consolidate_selfplay.main(base_dir=selfplay_dir, dest_dir=canonical_dir)
        captured = capsys.readouterr()

        assert exit_code == 1
        assert "extra_metadata_col" in captured.err
        assert "1 game(s) failed" in captured.err
        assert _move_counts(canonical_db) == {"base-1": 8}
