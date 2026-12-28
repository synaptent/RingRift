"""Tests for GameReplayDB schema migration.

Tests the migration from v1 to v2 schema, including:
- Fresh database creation with v2 schema
- Migration of existing v1 database
- Backwards compatibility with v1 data
- New v2 field storage and retrieval
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.db.game_replay import (
    DEFAULT_SNAPSHOT_INTERVAL,
    SCHEMA_VERSION,
    GameReplayDB,
)
from app.db.move_data_validator import MoveDataValidator
from app.db.replay_serialization import UnreadableMovesError
from app.models import (
    BoardState,
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    Move,
    MoveType,
    Player,
    Position,
    TimeControl,
)


def create_test_game_state(num_players: int = 2) -> GameState:
    """Create a minimal valid GameState for testing."""
    players = [
        Player(
            id=f"player-{i + 1}",
            username=f"TestPlayer{i + 1}",
            player_number=i + 1,
            type="ai",
            is_ready=True,
            time_remaining=60000,
            rings_in_hand=5,
            eliminated_rings=0,
            territory_spaces=0,
        )
        for i in range(num_players)
    ]

    now = datetime.now(timezone.utc)
    return GameState(
        id="test-game",
        board_type=BoardType.SQUARE8,
        board=BoardState(
            type=BoardType.SQUARE8,
            size=8,
            stacks={},
        ),
        players=players,
        current_player=1,
        current_phase=GamePhase.RING_PLACEMENT,
        game_status=GameStatus.ACTIVE,
        created_at=now,
        last_move_at=now,
        rng_seed=12345,
        victory_threshold=5,
        territory_victory_threshold=20,
        time_control=TimeControl(initial_time=60000, increment=0, type="none"),
        is_rated=False,
        max_players=num_players,
        total_rings_in_play=num_players * 5,
        total_rings_eliminated=0,
    )


def create_test_move(player: int = 1, move_number: int = 0) -> Move:
    """Create a minimal valid Move for testing."""
    return Move(
        id=f"test-move-{move_number}",
        player=player,
        type=MoveType.PLACE_RING,
        from_pos=None,
        to=Position(x=3, y=3),
        timestamp=datetime.now(timezone.utc),
        think_time=100,
        move_number=move_number,
    )


def create_test_moves(count: int = 5) -> list[Move]:
    """Create a canonical-length move list for GameReplayDB tests."""
    return [
        create_test_move(player=(index % 2) + 1, move_number=index)
        for index in range(count)
    ]


class TestFreshDatabaseCreation:
    """Tests for creating a fresh v2 database."""

    def test_creates_v2_schema_on_fresh_db(self, tmp_path: Path):
        """Fresh database should have v2 schema."""
        db_path = tmp_path / "fresh.db"
        db = GameReplayDB(str(db_path))

        # Verify schema version
        stats = db.get_stats()
        assert stats["schema_version"] == SCHEMA_VERSION

    def test_creates_schema_metadata_table(self, tmp_path: Path):
        """Fresh database should have schema_metadata table."""
        db_path = tmp_path / "fresh.db"
        GameReplayDB(str(db_path))

        # Check raw SQL
        conn = sqlite3.connect(str(db_path))
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        table_names = [t[0] for t in tables]
        conn.close()

        assert "schema_metadata" in table_names

    def test_v2_columns_exist_in_games_table(self, tmp_path: Path):
        """Games table should have v2 columns."""
        db_path = tmp_path / "fresh.db"
        GameReplayDB(str(db_path))

        conn = sqlite3.connect(str(db_path))
        columns = conn.execute("PRAGMA table_info(games)").fetchall()
        column_names = [c[1] for c in columns]
        conn.close()

        assert "time_control_type" in column_names
        assert "initial_time_ms" in column_names
        assert "time_increment_ms" in column_names
        # v5: metadata_json column for full recording metadata
        assert "metadata_json" in column_names

    def test_v2_columns_exist_in_game_moves_table(self, tmp_path: Path):
        """game_moves table should have v2 columns."""
        db_path = tmp_path / "fresh.db"
        GameReplayDB(str(db_path))

        conn = sqlite3.connect(str(db_path))
        columns = conn.execute("PRAGMA table_info(game_moves)").fetchall()
        column_names = [c[1] for c in columns]
        conn.close()

        v2_columns = [
            "time_remaining_ms",
            "engine_eval",
            "engine_eval_type",
            "engine_depth",
            "engine_nodes",
            "engine_pv",
            "engine_time_ms",
        ]
        for col in v2_columns:
            assert col in column_names, f"Missing column: {col}"


class TestV1ToV2Migration:
    """Tests for migrating v1 schema to v2."""

    def create_v1_database(self, db_path: str) -> None:
        """Create a v1 schema database with some test data."""
        conn = sqlite3.connect(db_path)

        # Create v1 schema (without schema_metadata table)
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                rng_seed INTEGER,
                created_at TEXT NOT NULL,
                completed_at TEXT,
                game_status TEXT NOT NULL,
                winner INTEGER,
                termination_reason TEXT,
                total_moves INTEGER NOT NULL,
                total_turns INTEGER NOT NULL,
                duration_ms INTEGER,
                source TEXT,
                schema_version INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS game_players (
                game_id TEXT NOT NULL,
                player_number INTEGER NOT NULL,
                player_type TEXT NOT NULL,
                ai_type TEXT,
                ai_difficulty INTEGER,
                ai_profile_id TEXT,
                final_eliminated_rings INTEGER,
                final_territory_spaces INTEGER,
                final_rings_in_hand INTEGER,
                PRIMARY KEY (game_id, player_number)
            );

            CREATE TABLE IF NOT EXISTS game_initial_state (
                game_id TEXT PRIMARY KEY,
                initial_state_json TEXT NOT NULL,
                compressed INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS game_moves (
                game_id TEXT NOT NULL,
                move_number INTEGER NOT NULL,
                turn_number INTEGER NOT NULL,
                player INTEGER NOT NULL,
                phase TEXT NOT NULL,
                move_type TEXT NOT NULL,
                move_json TEXT NOT NULL,
                timestamp TEXT,
                think_time_ms INTEGER,
                PRIMARY KEY (game_id, move_number)
            );

            CREATE TABLE IF NOT EXISTS game_state_snapshots (
                game_id TEXT NOT NULL,
                move_number INTEGER NOT NULL,
                state_json TEXT NOT NULL,
                compressed INTEGER DEFAULT 0,
                PRIMARY KEY (game_id, move_number)
            );

            CREATE TABLE IF NOT EXISTS game_choices (
                game_id TEXT NOT NULL,
                move_number INTEGER NOT NULL,
                choice_type TEXT NOT NULL,
                player INTEGER NOT NULL,
                options_json TEXT NOT NULL,
                selected_option_json TEXT NOT NULL,
                ai_reasoning TEXT,
                PRIMARY KEY (game_id, move_number, choice_type)
            );
            """
        )

        # Insert some test data
        conn.execute(
            """
            INSERT INTO games
            (game_id, board_type, num_players, created_at, game_status,
             total_moves, total_turns, source, schema_version)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "test-v1-game",
                "square8",
                2,
                "2025-01-01T00:00:00Z",
                "completed",
                10,
                5,
                "test",
                1,
            ),
        )

        conn.execute(
            """
            INSERT INTO game_moves
            (game_id, move_number, turn_number, player, phase, move_type, move_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "test-v1-game",
                0,
                0,
                1,
                "placement",
                "placement",
                '{"type": "placement", "player": 1}',
            ),
        )

        conn.commit()
        conn.close()

    def test_migrates_v1_to_v2_on_open(self, tmp_path: Path):
        """Opening v1 database should trigger migration to v2."""
        db_path = tmp_path / "v1.db"
        self.create_v1_database(str(db_path))

        # Open with GameReplayDB (should trigger migration)
        db = GameReplayDB(str(db_path))

        # Verify schema version is now at latest
        stats = db.get_stats()
        assert stats["schema_version"] == SCHEMA_VERSION

    @pytest.mark.parametrize(
        ("setup", "expected"),
        [
            (None, ["game_id", "move_number"]),
            ("ALTER TABLE game_moves ADD COLUMN move_index INTEGER", ["game_id", "move_number"]),
            ("ALTER TABLE game_moves RENAME COLUMN move_number TO move_index", ["game_id", "move_index"]),
            ("ALTER TABLE game_moves RENAME COLUMN move_number TO sequence", []),
            ("CREATE INDEX idx_moves_lookup ON game_moves(game_id, turn_number)", ["game_id", "turn_number"]),
        ],
    )
    def test_move_lookup_survives_upgrade_and_reopen(self, tmp_path, caplog, setup, expected):
        path = tmp_path / "experimental_upgrade.db"
        self.create_v1_database(str(path))
        with closing(sqlite3.connect(path)) as conn:
            if setup:
                conn.execute(setup)
            moves = conn.execute("SELECT game_id, move_json FROM game_moves").fetchall()

        with GameReplayDB(str(path)):
            pass
        with closing(sqlite3.connect(path)) as conn:
            assert [row[2] for row in conn.execute("PRAGMA index_info(idx_moves_lookup)")] == expected
            assert conn.execute("SELECT game_id, move_json FROM game_moves").fetchall() == moves
            version = conn.execute("SELECT value FROM schema_metadata WHERE key='schema_version'").fetchone()
            assert int(version[0]) == SCHEMA_VERSION
            schema = conn.execute("PRAGMA schema_version").fetchone()
        assert ("Could not create idx_moves_lookup" in caplog.text) == (not expected)

        with GameReplayDB(str(path)):
            pass
        with closing(sqlite3.connect(path)) as conn:
            assert conn.execute("PRAGMA schema_version").fetchone() == schema

    @pytest.mark.parametrize("version", [1, 9, 10, 14, 17, 18])
    def test_inline_moves_survive_upgrade_and_reopen(self, tmp_path, caplog, version):
        path = tmp_path / "experimental_inline.db"
        moves = create_test_moves(2)
        payload = json.dumps([move.model_dump(mode="json", by_alias=True) for move in moves])
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript("""
                CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER,
                                    game_status TEXT, total_moves INTEGER, moves TEXT);
                INSERT INTO games VALUES ('bad', 'square8', 2, 'active', 2, 'broken');
            """)
            if version != 1:
                conn.execute("CREATE TABLE schema_metadata (key TEXT PRIMARY KEY, value TEXT)")
                conn.execute("INSERT INTO schema_metadata VALUES ('schema_version', ?)", (str(version),))
            conn.execute("INSERT INTO games VALUES ('good', 'square8', 2, 'active', 2, ?)", (payload,))
            conn.commit()

        for _ in range(2):
            with GameReplayDB(str(path)) as db:
                # Historical reads allow the default opening. Strict reads still require a saved one.
                initial = db.get_initial_state("good")
                assert initial is not None and initial.board.type == BoardType.SQUARE8
                assert db.get_initial_state("good", allow_default=False) is None
                assert db.get_moves("good") == moves
                assert db.get_moves("good", start=1) == moves[1:]
                assert db.get_moves_batch(["good", "bad"]) == {"good": moves}
                with pytest.raises(UnreadableMovesError):
                    db.get_moves("bad")
                assert db.get_move_heuristics("good", 0) is None
                assert db.get_game_heuristics_batch("good") == {}
                assert not db.has_heuristics("good")

        # A new empty move table would hide these inline games from the validator.
        validation = MoveDataValidator.validate_database(path, min_moves=2)
        assert (validation.valid_count, validation.invalid_count) == (1, 1)
        assert not validation.has_game_moves_table
        assert "Could not create idx_moves_lookup" not in caplog.text
        with closing(sqlite3.connect(path)) as conn:
            version_row = conn.execute("SELECT value FROM schema_metadata WHERE key='schema_version'").fetchone()
            assert version_row == (str(SCHEMA_VERSION),)
            assert conn.execute("SELECT moves FROM games ORDER BY game_id").fetchall() == [("broken",), (payload,)]
            assert not conn.execute("PRAGMA index_info(idx_moves_lookup)").fetchall()

    @pytest.mark.parametrize(
        ("layout", "message"),
        [("neither", "game_moves"), ("view", "view"), ("write failure", "write failed")],
    )
    def test_invalid_move_storage_or_failed_upgrade_rolls_back(self, tmp_path, layout, message):
        path = tmp_path / "experimental_invalid.db"
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript("""
                CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER,
                                    game_status TEXT, total_moves INTEGER);
                INSERT INTO games VALUES ('keep', 'square8', 2, 'active', 0);
                CREATE TABLE schema_metadata (key TEXT PRIMARY KEY, value TEXT);
                INSERT INTO schema_metadata VALUES ('schema_version', '14');
            """)
            if layout != "neither":
                conn.execute("ALTER TABLE games ADD COLUMN moves TEXT DEFAULT '[]'")
            if layout == "view":
                conn.execute("CREATE VIEW game_moves AS SELECT game_id FROM games")
            if layout == "write failure":
                conn.execute("""
                    CREATE TRIGGER fail_version BEFORE INSERT ON schema_metadata
                    WHEN NEW.value = '18' BEGIN SELECT RAISE(ABORT, 'write failed'); END
                """)
            before = list(conn.iterdump())
        with pytest.raises(sqlite3.DatabaseError, match=message):
            GameReplayDB(str(path))
        with closing(sqlite3.connect(path)) as conn:
            assert list(conn.iterdump()) == before

    def test_inline_column_does_not_mask_normalized_move_data(self, tmp_path):
        path = tmp_path / "experimental_mixed.db"
        self.create_v1_database(str(path))
        move = create_test_move()
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("ALTER TABLE games ADD COLUMN moves TEXT DEFAULT 'broken'")
            conn.execute("UPDATE game_moves SET move_json = ?", (move.model_dump_json(by_alias=True),))
            conn.commit()
        with GameReplayDB(str(path)) as db:
            assert db.get_moves("test-v1-game") == [move]
        with closing(sqlite3.connect(path)) as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(game_moves)")}
            assert {"move_probs", "search_stats_json", "heuristic_features"} <= columns
            conn.execute("UPDATE game_moves SET heuristic_features = ?", (bytes(4),))
            conn.commit()
        with GameReplayDB(str(path)) as db:
            assert db.has_heuristics("test-v1-game")

    def test_preserves_existing_data_after_migration(self, tmp_path: Path):
        """Migration should preserve existing game data."""
        db_path = tmp_path / "v1.db"
        self.create_v1_database(str(db_path))

        db = GameReplayDB(str(db_path))

        # Check original game still exists
        games = db.query_games()
        assert len(games) == 1
        assert games[0]["game_id"] == "test-v1-game"
        assert games[0]["total_moves"] == 10

    def test_adds_v2_columns_to_existing_tables(self, tmp_path: Path):
        """Migration should add v2 columns to existing tables."""
        db_path = tmp_path / "v1.db"
        self.create_v1_database(str(db_path))

        GameReplayDB(str(db_path))

        conn = sqlite3.connect(str(db_path))

        # Check games table
        game_columns = conn.execute("PRAGMA table_info(games)").fetchall()
        game_column_names = [c[1] for c in game_columns]
        assert "time_control_type" in game_column_names

        # Check game_moves table
        move_columns = conn.execute("PRAGMA table_info(game_moves)").fetchall()
        move_column_names = [c[1] for c in move_columns]
        assert "engine_eval" in move_column_names

        conn.close()

    def test_adds_metadata_json_column_on_migration(self, tmp_path: Path):
        """Migration to latest schema should add metadata_json to games."""
        db_path = tmp_path / "v1_metadata.db"
        self.create_v1_database(str(db_path))

        # Opening should migrate all the way up
        GameReplayDB(str(db_path))

        conn = sqlite3.connect(str(db_path))
        columns = conn.execute("PRAGMA table_info(games)").fetchall()
        column_names = [c[1] for c in columns]
        conn.close()

        assert "metadata_json" in column_names

    def test_existing_moves_have_null_v2_fields(self, tmp_path: Path):
        """Existing moves should have NULL for new v2 fields."""
        db_path = tmp_path / "v1.db"
        self.create_v1_database(str(db_path))

        db = GameReplayDB(str(db_path))

        # Get move records (includes v2 fields)
        moves = db.get_move_records("test-v1-game")

        assert len(moves) == 1
        assert moves[0]["engineEval"] is None
        assert moves[0]["enginePV"] is None
        assert moves[0]["timeRemainingMs"] is None


class TestV2FieldStorage:
    """Tests for storing and retrieving v2 fields."""

    def test_stores_engine_eval_with_move(self, tmp_path: Path):
        """Should store and retrieve engine evaluation with moves."""
        db_path = tmp_path / "v2.db"
        db = GameReplayDB(str(db_path))

        initial_state = create_test_game_state()
        final_state = create_test_game_state()
        final_state.game_status = GameStatus.COMPLETED

        # Store game
        db.store_game(
            game_id="eval-test",
            initial_state=initial_state,
            final_state=final_state,
            moves=create_test_moves(),
            metadata={"source": "test"},
            store_history_entries=False,
            snapshot_interval=0,
        )

        # Now manually update the move to add engine eval
        # (since store_game doesn't yet pass through v2 fields)
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """
            UPDATE game_moves
            SET engine_eval = ?, engine_eval_type = ?, engine_pv = ?
            WHERE game_id = ? AND move_number = ?
            """,
            (0.75, "heuristic", '["e2e4", "e7e5"]', "eval-test", 0),
        )
        conn.commit()
        conn.close()

        # Retrieve and verify
        moves = db.get_move_records("eval-test")
        assert len(moves) == 5
        assert moves[0]["engineEval"] == pytest.approx(0.75)
        assert moves[0]["engineEvalType"] == "heuristic"
        assert moves[0]["enginePV"] == ["e2e4", "e7e5"]

    def test_get_game_count_with_filters(self, tmp_path: Path):
        """Should count games with various filters."""
        db_path = tmp_path / "count.db"
        db = GameReplayDB(str(db_path))

        # Create multiple games
        for i in range(5):
            state = create_test_game_state()
            state.id = f"game-{i}"
            final = create_test_game_state()
            final.game_status = GameStatus.COMPLETED
            final.winner = 1 if i < 3 else 2

            db.store_game(
                game_id=f"game-{i}",
                initial_state=state,
                final_state=final,
                moves=create_test_moves(),
                metadata={
                    "source": "test",
                    "termination_reason": "ring_elimination" if i < 3 else "territory",
                },
                store_history_entries=False,
                snapshot_interval=0,
            )

        # Test counts
        assert db.get_game_count() == 5
        assert db.get_game_count(winner=1) == 3
        assert db.get_game_count(winner=2) == 2
        assert db.get_game_count(source="test") == 5

    def test_get_game_with_players(self, tmp_path: Path):
        """Should retrieve game with player details."""
        db_path = tmp_path / "players.db"
        db = GameReplayDB(str(db_path))

        state = create_test_game_state(num_players=3)
        final = create_test_game_state(num_players=3)
        final.game_status = GameStatus.COMPLETED
        final.winner = 2

        db.store_game(
            game_id="player-test",
            initial_state=state,
            final_state=final,
            moves=create_test_moves(),
            metadata={"source": "test"},
            store_history_entries=False,
            snapshot_interval=0,
        )

        game = db.get_game_with_players("player-test")

        assert game is not None
        assert len(game["players"]) == 3
        assert game["players"][0]["playerNumber"] == 1
        assert game["players"][1]["playerNumber"] == 2
        assert game["players"][2]["playerNumber"] == 3


class TestMigrationIdempotence:
    """Tests that migration is idempotent."""

    def test_reopening_db_does_not_remigrate(self, tmp_path: Path):
        """Opening an already-migrated DB should not fail."""
        db_path = tmp_path / "idempotent.db"

        # Create and migrate
        db1 = GameReplayDB(str(db_path))
        stats1 = db1.get_stats()

        # Open again
        db2 = GameReplayDB(str(db_path))
        stats2 = db2.get_stats()

        assert stats1["schema_version"] == stats2["schema_version"] == SCHEMA_VERSION

    def test_handles_partial_migration_gracefully(self, tmp_path: Path):
        """Should handle case where some columns already exist."""
        db_path = tmp_path / "partial.db"

        # Create v1 schema with some v2 columns already added
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                rng_seed INTEGER,
                created_at TEXT NOT NULL,
                completed_at TEXT,
                game_status TEXT NOT NULL,
                winner INTEGER,
                termination_reason TEXT,
                total_moves INTEGER NOT NULL,
                total_turns INTEGER NOT NULL,
                duration_ms INTEGER,
                source TEXT,
                schema_version INTEGER NOT NULL,
                time_control_type TEXT DEFAULT 'none'
            );

            CREATE TABLE IF NOT EXISTS game_moves (
                game_id TEXT NOT NULL,
                move_number INTEGER NOT NULL,
                turn_number INTEGER NOT NULL,
                player INTEGER NOT NULL,
                phase TEXT NOT NULL,
                move_type TEXT NOT NULL,
                move_json TEXT NOT NULL,
                timestamp TEXT,
                think_time_ms INTEGER,
                PRIMARY KEY (game_id, move_number)
            );
            """
        )
        conn.commit()
        conn.close()

        # Should handle gracefully
        db = GameReplayDB(str(db_path))
        stats = db.get_stats()
        assert stats["schema_version"] == SCHEMA_VERSION  # Migrates to latest version


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
