"""Safety tests for SyncPullMixin merge verification, WAL-safe rename, and bounded retries."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.sync_pull_mixin import MAX_UNMERGED_MERGE_RETRIES, SyncPullMixin
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _restrict_to_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


class _DummyStats:
    def __init__(self) -> None:
        self.databases_verified = 0
        self.databases_verification_failed = 0
        self.syncs_completed = 0
        self.games_synced = 0


class _DummyPullDaemon(SyncPullMixin):
    def __init__(self) -> None:
        self.node_id = "coordinator-test"
        stats = _DummyStats()
        self._stats = stats
        self._sync_stats = stats
        self._circuit_breaker = None

    async def _emit_sync_failure(self, target_node: str, db_path: str, error: str) -> None:
        return None

    async def _emit_sync_stalled(
        self,
        target_node: str,
        timeout_seconds: float,
        data_type: str = "game",
        retry_count: int = 0,
    ) -> None:
        return None

    def _validate_database_completeness(self, db_path: Path) -> tuple[bool, str]:
        return True, "OK"


def _create_games_db(
    db_path: Path,
    games: dict[str, int],
    *,
    include_moves_table: bool = True,
    wal_mode: bool = False,
) -> None:
    """Create a game DB mapping game_id -> move count."""
    conn = sqlite3.connect(str(db_path))
    try:
        if wal_mode:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER)"
        )
        if include_moves_table:
            conn.execute(
                "CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_data TEXT, "
                "PRIMARY KEY (game_id, move_number))"
            )
        for game_id, move_count in games.items():
            conn.execute(
                "INSERT INTO games (game_id, board_type, num_players) VALUES (?, 'hex8', 2)",
                (game_id,),
            )
            if include_moves_table:
                for m in range(move_count):
                    conn.execute(
                        "INSERT INTO game_moves (game_id, move_number, move_data) VALUES (?, ?, ?)",
                        (game_id, m, f"move-{m}"),
                    )
        conn.commit()
    finally:
        conn.close()


def _fake_node() -> MagicMock:
    node = MagicMock()
    node.best_ip = "192.0.2.10"
    node.ssh_user = "tester"
    node.ssh_key = "/nonexistent/key"
    return node


class TestMergeCompletenessVerification:
    """_merge_into_canonical must confirm every game and its moves are in canonical."""

    @pytest.mark.asyncio
    async def test_deletes_pulled_db_when_every_game_merged_or_already_exists_with_moves(
        self, tmp_path: Path
    ) -> None:
        games_dir = tmp_path / "data" / "games"
        pull_dir = games_dir / "pulled"
        pull_dir.mkdir(parents=True)
        canonical_db = games_dir / "canonical_hex8_2p.db"
        _create_games_db(canonical_db, {"dup_ok": 6})

        daemon = _DummyPullDaemon()

        async def fake_pull(
            ssh_host, ssh_user, ssh_key, remote_path, remote_db, local_dir, source_node=None
        ):
            assert local_dir == pull_dir
            dest = local_dir / remote_db
            _create_games_db(dest, {"dup_ok": 6, "new_ok": 7})
            return dest

        with (
            patch(
                "app.config.cluster_config.get_cluster_nodes",
                return_value={"peer-1": _fake_node()},
            ),
            patch.object(
                daemon, "_list_remote_databases", new=AsyncMock(return_value=["selfplay_hex8_2p.db"])
            ),
            patch.object(daemon, "_rsync_pull", new=AsyncMock(side_effect=fake_pull)),
        ):
            pulled_count = await daemon._pull_from_node("peer-1", base_dir=tmp_path)

        assert pulled_count == 2
        assert not (pull_dir / "selfplay_hex8_2p.db").exists()
        conn = sqlite3.connect(str(canonical_db))
        try:
            ids = {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
            new_moves = conn.execute(
                "SELECT COUNT(*) FROM game_moves WHERE game_id = 'new_ok'"
            ).fetchone()[0]
        finally:
            conn.close()
        assert ids == {"dup_ok", "new_ok"}
        assert new_moves == 7

    @pytest.mark.asyncio
    async def test_keeps_pulled_db_when_existing_duplicate_has_no_moves(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        games_dir = tmp_path / "data" / "games"
        pull_dir = games_dir / "pulled"
        pull_dir.mkdir(parents=True)
        canonical_db = games_dir / "canonical_hex8_2p.db"
        # Existing duplicate in canonical has 0 moves (orphan), and pulled also has 0 moves.
        _create_games_db(canonical_db, {"orphan_dup": 0})

        daemon = _DummyPullDaemon()

        async def fake_pull(
            ssh_host, ssh_user, ssh_key, remote_path, remote_db, local_dir, source_node=None
        ):
            dest = local_dir / remote_db
            _create_games_db(dest, {"orphan_dup": 0})
            return dest

        with (
            caplog.at_level(logging.WARNING),
            patch(
                "app.config.cluster_config.get_cluster_nodes",
                return_value={"peer-1": _fake_node()},
            ),
            patch.object(
                daemon, "_list_remote_databases", new=AsyncMock(return_value=["selfplay_hex8_2p.db"])
            ),
            patch.object(daemon, "_rsync_pull", new=AsyncMock(side_effect=fake_pull)),
        ):
            pulled_count = await daemon._pull_from_node("peer-1", base_dir=tmp_path)

        left_path = pull_dir / "selfplay_hex8_2p.db"
        assert pulled_count == 0
        assert left_path.exists()
        assert str(left_path) in caplog.text

    @pytest.mark.asyncio
    async def test_keeps_pulled_db_when_existing_duplicate_has_fewer_moves(
        self, tmp_path: Path
    ) -> None:
        games_dir = tmp_path / "data" / "games"
        pull_dir = games_dir / "pulled"
        pull_dir.mkdir(parents=True)
        canonical_db = games_dir / "canonical_hex8_2p.db"
        _create_games_db(canonical_db, {"partial_game": 5})

        pulled_db = pull_dir / "selfplay_hex8_2p.db"
        _create_games_db(pulled_db, {"partial_game": 12})

        daemon = _DummyPullDaemon()
        merged = await daemon._merge_into_canonical(pulled_db, "peer-1", games_dir=games_dir)

        assert merged is False
        assert pulled_db.exists()

    @pytest.mark.asyncio
    async def test_keeps_pulled_db_when_game_refused_for_few_moves_or_missing_table(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        games_dir = tmp_path / "data" / "games"
        pull_dir = games_dir / "pulled"
        pull_dir.mkdir(parents=True)
        canonical_db = games_dir / "canonical_hex8_2p.db"
        _create_games_db(canonical_db, {"existing": 8})

        daemon = _DummyPullDaemon()

        # Case 1: a game has fewer than MIN_MOVES_REQUIRED moves so merge refuses it.
        short_db = pull_dir / "short_hex8_2p.db"
        _create_games_db(short_db, {"good_game": 6, "short_game": 2})
        merged_short = await daemon._merge_into_canonical(short_db, "peer-1", games_dir=games_dir)
        assert merged_short is False
        assert short_db.exists()

        # Case 2: pulled DB has games but no game_moves table.
        no_moves_db = pull_dir / "nomoves_hex8_2p.db"
        _create_games_db(no_moves_db, {"g1": 0}, include_moves_table=False)
        with caplog.at_level(logging.WARNING):
            merged_no_moves = await daemon._merge_into_canonical(
                no_moves_db, "peer-1", games_dir=games_dir
            )
        assert merged_no_moves is False
        assert no_moves_db.exists()
        assert str(no_moves_db) in caplog.text


class TestPromoteToCanonicalWalSafety:
    """Renaming a pulled DB when canonical does not exist must handle -wal safely."""

    @pytest.mark.asyncio
    async def test_refuses_rename_when_stale_canonical_wal_exists(self, tmp_path: Path) -> None:
        games_dir = tmp_path / "data" / "games"
        pull_dir = games_dir / "pulled"
        pull_dir.mkdir(parents=True)
        pulled_db = pull_dir / "selfplay_hex8_2p.db"
        _create_games_db(pulled_db, {"g1": 6})

        stale_wal = games_dir / "canonical_hex8_2p.db-wal"
        stale_wal.write_bytes(b"stale-canonical-wal-bytes")

        daemon = _DummyPullDaemon()
        merged = await daemon._merge_into_canonical(pulled_db, "peer-1", games_dir=games_dir)

        assert merged is False
        assert pulled_db.exists()
        assert not (games_dir / "canonical_hex8_2p.db").exists()
        assert stale_wal.read_bytes() == b"stale-canonical-wal-bytes"

    @pytest.mark.asyncio
    async def test_checkpoints_pulled_wal_before_promoting_to_canonical(
        self, tmp_path: Path
    ) -> None:
        games_dir = tmp_path / "data" / "games"
        pull_dir = games_dir / "pulled"
        pull_dir.mkdir(parents=True)
        pulled_db = pull_dir / "selfplay_hex8_2p.db"
        _create_games_db(pulled_db, {"base_game": 6}, wal_mode=True)

        # Write an extra game while disabling autocheckpoint so it stays in -wal.
        conn = sqlite3.connect(str(pulled_db))
        try:
            conn.execute("PRAGMA wal_autocheckpoint = 0")
            conn.execute(
                "INSERT INTO games (game_id, board_type, num_players) VALUES ('wal_game', 'hex8', 2)"
            )
            for m in range(6):
                conn.execute(
                    "INSERT INTO game_moves (game_id, move_number, move_data) VALUES ('wal_game', ?, ?)",
                    (m, f"m-{m}"),
                )
            conn.commit()
            wal_path = pull_dir / "selfplay_hex8_2p.db-wal"
            assert wal_path.exists() and wal_path.stat().st_size > 0
            # Snapshot raw -wal bytes before closing (SQLite may checkpoint on last close).
            raw_db = pulled_db.read_bytes()
            raw_wal = wal_path.read_bytes()
        finally:
            conn.close()

        # Re-materialize uncheckpointed .db + -wal pair (as if pulled mid-WAL).
        pulled_db.write_bytes(raw_db)
        (pull_dir / "selfplay_hex8_2p.db-wal").write_bytes(raw_wal)

        daemon = _DummyPullDaemon()
        merged = await daemon._merge_into_canonical(pulled_db, "peer-1", games_dir=games_dir)

        canonical_db = games_dir / "canonical_hex8_2p.db"
        assert merged is True
        assert canonical_db.exists()
        assert not pulled_db.exists()
        assert not (pull_dir / "selfplay_hex8_2p.db-wal").exists()

        check_conn = sqlite3.connect(str(canonical_db))
        try:
            ids = {row[0] for row in check_conn.execute("SELECT game_id FROM games").fetchall()}
        finally:
            check_conn.close()
        assert ids == {"base_game", "wal_game"}

    @pytest.mark.asyncio
    async def test_refuses_rename_when_pulled_wal_is_busy(self, tmp_path: Path) -> None:
        games_dir = tmp_path / "data" / "games"
        pull_dir = games_dir / "pulled"
        pull_dir.mkdir(parents=True)
        pulled_db = pull_dir / "selfplay_hex8_2p.db"
        _create_games_db(pulled_db, {"base_game": 6}, wal_mode=True)

        # Keep a reader transaction open while another connection commits to WAL so
        # wal_checkpoint(TRUNCATE) reports busy=1 and cannot truncate the WAL.
        reader = sqlite3.connect(str(pulled_db), isolation_level=None)
        writer = sqlite3.connect(str(pulled_db))
        try:
            reader.execute("BEGIN")
            reader.execute("SELECT COUNT(*) FROM games").fetchall()
            writer.execute("PRAGMA wal_autocheckpoint = 0")
            writer.execute(
                "INSERT INTO games (game_id, board_type, num_players) VALUES ('busy_wal', 'hex8', 2)"
            )
            writer.commit()

            daemon = _DummyPullDaemon()
            merged = await daemon._merge_into_canonical(pulled_db, "peer-1", games_dir=games_dir)
        finally:
            writer.close()
            reader.execute("ROLLBACK")
            reader.close()

        assert merged is False
        assert pulled_db.exists()
        assert not (games_dir / "canonical_hex8_2p.db").exists()


class TestLeftFileNotRepeatedlyPulled:
    """A left-behind pulled DB must not be re-pulled or stored again each round."""

    @pytest.mark.asyncio
    async def test_left_file_is_never_repulled_and_stops_retrying_at_limit(
        self, tmp_path: Path
    ) -> None:
        games_dir = tmp_path / "data" / "games"
        pull_dir = games_dir / "pulled"
        pull_dir.mkdir(parents=True)
        canonical_db = games_dir / "canonical_hex8_2p.db"
        _create_games_db(canonical_db, {"existing": 6})

        daemon = _DummyPullDaemon()
        pull_calls = 0

        async def fake_pull(
            ssh_host, ssh_user, ssh_key, remote_path, remote_db, local_dir, source_node=None
        ):
            nonlocal pull_calls
            pull_calls += 1
            dest = local_dir / remote_db
            # Contains a game with < MIN_MOVES_REQUIRED moves so merge keeps failing.
            _create_games_db(dest, {"too_short": 2})
            return dest

        merge_calls = 0
        real_merge = daemon._merge_into_canonical

        async def counted_merge(pulled_db: Path, source_node: str, games_dir: Path | None = None):
            nonlocal merge_calls
            merge_calls += 1
            return await real_merge(pulled_db, source_node, games_dir=games_dir)

        with (
            patch(
                "app.config.cluster_config.get_cluster_nodes",
                return_value={"peer-1": _fake_node()},
            ),
            patch.object(
                daemon, "_list_remote_databases", new=AsyncMock(return_value=["selfplay_hex8_2p.db"])
            ),
            patch.object(daemon, "_rsync_pull", new=AsyncMock(side_effect=fake_pull)),
            patch.object(daemon, "_merge_into_canonical", new=AsyncMock(side_effect=counted_merge)),
        ):
            for _ in range(MAX_UNMERGED_MERGE_RETRIES + 3):
                await daemon._pull_from_node("peer-1", base_dir=tmp_path)

        # Pulled only ONCE on round 1, never re-pulled or duplicated in pull_dir.
        assert pull_calls == 1
        assert merge_calls == MAX_UNMERGED_MERGE_RETRIES
        assert sorted(p.name for p in pull_dir.iterdir()) == ["selfplay_hex8_2p.db"]

    @pytest.mark.asyncio
    async def test_transient_merge_failure_recovers_locally_without_repulling(
        self, tmp_path: Path
    ) -> None:
        games_dir = tmp_path / "data" / "games"
        pull_dir = games_dir / "pulled"
        pull_dir.mkdir(parents=True)
        canonical_db = games_dir / "canonical_hex8_2p.db"
        _create_games_db(canonical_db, {"existing": 6})

        daemon = _DummyPullDaemon()
        pull_calls = 0

        async def fake_pull(
            ssh_host, ssh_user, ssh_key, remote_path, remote_db, local_dir, source_node=None
        ):
            nonlocal pull_calls
            pull_calls += 1
            dest = local_dir / remote_db
            _create_games_db(dest, {"recovered_game": 6})
            return dest

        real_merge = daemon._merge_into_canonical
        merge_attempts = 0

        async def fail_first_merge(pulled_db: Path, source_node: str, games_dir: Path | None = None):
            nonlocal merge_attempts
            merge_attempts += 1
            if merge_attempts == 1:
                return False
            return await real_merge(pulled_db, source_node, games_dir=games_dir)

        with (
            patch(
                "app.config.cluster_config.get_cluster_nodes",
                return_value={"peer-1": _fake_node()},
            ),
            patch.object(
                daemon, "_list_remote_databases", new=AsyncMock(return_value=["selfplay_hex8_2p.db"])
            ),
            patch.object(daemon, "_rsync_pull", new=AsyncMock(side_effect=fake_pull)),
            patch.object(
                daemon, "_merge_into_canonical", new=AsyncMock(side_effect=fail_first_merge)
            ),
        ):
            round1 = await daemon._pull_from_node("peer-1", base_dir=tmp_path)
            assert round1 == 0
            assert (pull_dir / "selfplay_hex8_2p.db").exists()

            round2 = await daemon._pull_from_node("peer-1", base_dir=tmp_path)

        assert round2 == 1
        assert pull_calls == 1
        assert merge_attempts == 2
        assert not (pull_dir / "selfplay_hex8_2p.db").exists()
        conn = sqlite3.connect(str(canonical_db))
        try:
            ids = {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
        finally:
            conn.close()
        assert ids == {"existing", "recovered_game"}
