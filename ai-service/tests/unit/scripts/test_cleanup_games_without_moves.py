"""All cleanup paths, including execute, are restricted to disposable test databases."""

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from scripts import cleanup_games_without_moves as cleanup


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = (tmp_path / "experimental ?# orphan.db").resolve()
    assert target.parent == tmp_path.resolve() and not target.exists()
    connect = sqlite3.connect

    def guarded(path: str, *args, **kwargs):
        allowed = {str(target), *(target.as_uri() + f"?mode={mode}" for mode in ("ro", "rw", "ro&immutable=1"))}
        assert str(path) in allowed
        return connect(path, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", guarded)
    return target


def create(db: Path, extra: str = "") -> None:
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER,
                total_moves INTEGER, created_at TEXT, game_status TEXT, moves TEXT);
            CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_json TEXT);
            CREATE TABLE game_players (game_id TEXT);
            CREATE TABLE game_initial_state (game_id TEXT);
            INSERT INTO games VALUES ('orphan','square8',2,10,'now','completed',NULL);
            INSERT INTO game_players VALUES ('orphan');
            INSERT INTO game_initial_state VALUES ('orphan');
        """
            + extra
        )


def contents(db: Path) -> list[str]:
    with closing(sqlite3.connect(db)) as conn:
        return list(conn.iterdump())


def cli(db: Path, monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["cleanup", "--db", str(db), *args])
    cleanup.main()


def test_mixed_archive_has_one_terminal_orphan(db):
    create(
        db,
        """
        CREATE TABLE game_history_entries (game_id TEXT);
        CREATE TABLE game_choices (game_id TEXT);
        CREATE TABLE game_state_snapshots (game_id TEXT);
        CREATE TABLE game_nnue_features (game_id TEXT);
        CREATE TABLE orphaned_games (game_id TEXT);
        INSERT INTO orphaned_games VALUES ('orphan');
    """,
    )
    with closing(sqlite3.connect(db)) as conn, conn:
        for table in (
            "game_moves",
            "game_history_entries",
            "game_choices",
            "game_state_snapshots",
            "game_nnue_features",
        ):
            conn.execute("INSERT INTO games VALUES (?, 'hex8', 3, 10, 'now', 'completed', NULL)", (table,))
            conn.execute(f"INSERT INTO {table} (game_id) VALUES (?)", (table,))
        for status in ("waiting", "active", "paused", "abandoned", "other", None):
            conn.execute("INSERT INTO games VALUES (?, 'hex8', 3, 10, 'now', ?, NULL)", (str(status), status))
        conn.execute("""INSERT INTO games VALUES ('inline','hex8',3,10,'now','completed','[{"moveNumber":1}]')""")
        conn.execute("INSERT INTO game_players SELECT game_id FROM games WHERE game_id != 'orphan'")
    before = db.read_bytes()
    assert cleanup.list_orphans_by_config(db) == {"square8_2p": 1}
    assert [g.game_id for g in cleanup.find_orphan_games(db)] == ["orphan"]
    preview = cleanup.cleanup_orphan_games(db)
    assert preview.dry_run and preview.games_deleted == 1 and not preview.error
    assert db.read_bytes() == before
    rows = contents(db)
    actual = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert actual.games_deleted == 1 and not actual.error
    assert actual.related_records_deleted == preview.related_records_deleted
    assert contents(db) == [
        row
        for row in rows
        if not (row.startswith("INSERT INTO") and "'orphan'" in row and '"orphaned_games"' not in row)
    ]
    assert cleanup.cleanup_orphan_games(db, dry_run=False).games_deleted == 0


@pytest.mark.parametrize(
    "moves",
    ["", "[]", "[1]", "malformed", b"opaque", '[{"move_number":1,"move_type":"place_ring","to":{"x":1,"y":1}}]'],
)
def test_any_inline_payload_is_retained(db, moves):
    create(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE games SET moves=?", (moves,))
    before = contents(db)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert contents(db) == before
    assert not result.error and result.games_deleted == 0


@pytest.mark.parametrize(
    "schema_change",
    [
        "DROP TABLE game_moves; UPDATE games SET moves='[1]';",
        "DROP TABLE games;",
        "DROP TABLE game_moves; CREATE VIEW game_moves AS SELECT game_id FROM games WHERE 0;",
        "ALTER TABLE games RENAME COLUMN game_status TO state;",
        "ALTER TABLE game_moves RENAME COLUMN game_id TO id;",
        "ALTER TABLE game_moves RENAME COLUMN move_json TO unknown_json;",
        "CREATE TABLE dup AS SELECT * FROM games; DROP TABLE games; ALTER TABLE dup RENAME TO games;",
        "ALTER TABLE game_initial_state RENAME COLUMN game_id TO id;",
        "CREATE TABLE notes (game_id TEXT REFERENCES games(game_id) ON DELETE CASCADE);",
        "CREATE TRIGGER wipe AFTER DELETE ON games BEGIN DELETE FROM game_players; END;",
        "CREATE TRIGGER skip BEFORE DELETE ON game_players BEGIN SELECT RAISE(IGNORE); END;",
    ],
)
def test_refuse_unverifiable_or_unsafe_layout(db, schema_change):
    create(db, schema_change)
    before = contents(db)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert contents(db) == before
    assert result.error and result.games_deleted == 0 and not result.related_records_deleted


@pytest.mark.parametrize(
    "args", [("--dry-run", "--execute"), ("--execute", "--list-orphans"), ("--list-orphans", "--dry-run"), ("--exec",)]
)
def test_conflicting_write_flags_stop_before_open(db, monkeypatch, args):
    create(db)
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: pytest.fail("opened a database"))
    with pytest.raises(SystemExit) as exit_info:
        cli(db, monkeypatch, *args)
    assert exit_info.value.code != 0


@pytest.mark.parametrize("mode", ["--list-orphans", "--dry-run", "--execute"])
def test_scan_errors_are_not_reported_as_success(db, monkeypatch, mode):
    create(db, "DROP TABLE game_moves;")
    with pytest.raises(SystemExit) as exit_info:
        cli(db, monkeypatch, mode)
    assert exit_info.value.code != 0


@pytest.mark.parametrize("dry", [True, False])
def test_missing_file_is_never_created(db, dry):
    result = cleanup.cleanup_orphan_games(db, dry_run=dry)
    assert not db.exists()
    assert result.error


def test_current_schema_keeps_incremental_writes_and_moves_committed_since_preview(db):
    from app.db.game_replay import SCHEMA_SQL, SCHEMA_VERSION

    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript(SCHEMA_SQL)
        conn.executemany(
            "INSERT INTO games (game_id,board_type,num_players,created_at,game_status,total_moves,total_turns,schema_version) "
            "VALUES (?, 'hex8', 3, 'now', 'active', 10, 10, ?)",
            [(name, SCHEMA_VERSION) for name in ("live", "late", "closed")],
        )
        conn.execute("UPDATE games SET game_status='completed' WHERE game_id='closed'")
        conn.execute("UPDATE games SET game_status='finished' WHERE game_id='late'")
    assert cleanup.cleanup_orphan_games(db).games_deleted == 2
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "INSERT INTO game_moves (game_id,move_number,turn_number,player,phase,move_type,move_json) "
            "VALUES ('late',1,1,1,'ring_placement','place_ring','{}')"
        )
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert not result.error and result.games_deleted == 1
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT game_id FROM games ORDER BY game_id").fetchall() == [("late",), ("live",)]
        assert conn.execute("SELECT game_id FROM game_moves").fetchall() == [("late",)]


def test_writer_cannot_add_an_action_between_classification_and_cleanup(db, monkeypatch):
    create(db)
    connect = sqlite3.connect
    attempts = []

    def on_sql(sql):
        if not attempts and "FROM GAMES" in sql.upper() and "SELECT" in sql.upper():
            with closing(connect(db, timeout=0)) as other:
                try:
                    other.execute("INSERT INTO game_moves VALUES ('orphan', 1, '{}')")
                    attempts.append("wrote")
                except sqlite3.OperationalError as error:
                    attempts.append(str(error))

    def observed(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(on_sql)
        return conn

    monkeypatch.setattr(sqlite3, "connect", observed)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert attempts == ["database is locked"]
    assert not result.error and result.games_deleted == 1


def test_parent_delete_error_rolls_back_children_and_reports_failure(db, monkeypatch):
    create(db)
    before = contents(db)
    connect = sqlite3.connect
    deleted = []

    def reject_parent(action, name, _column, _database, _source):
        if action == sqlite3.SQLITE_DELETE:
            deleted.append(name)
            if name == "games":
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def observed(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_authorizer(reject_parent)
        return conn

    monkeypatch.setattr(sqlite3, "connect", observed)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert "game_players" in deleted and deleted.index("game_players") < deleted.index("games")
    assert contents(db) == before
    assert result.error and result.games_deleted == 0 and not result.related_records_deleted
    with pytest.raises(SystemExit) as exit_info:
        cli(db, monkeypatch, "--execute")
    assert exit_info.value.code != 0 and contents(db) == before


def test_handles_more_orphans_than_one_sql_parameter_list(db, monkeypatch):
    create(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executemany(
            "INSERT INTO games VALUES (?, 'hex8', 2, 10, 'now', 'completed', NULL)", [(str(i),) for i in range(35)]
        )
    connect = sqlite3.connect

    def small_limit(*args, **kwargs):
        conn = connect(*args, **kwargs)
        if hasattr(conn, "setlimit"):
            conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 16)
        return conn

    monkeypatch.setattr(sqlite3, "connect", small_limit)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert not result.error and result.games_deleted == 36
    assert not cleanup.find_orphan_games(db)


def test_preserves_empty_games_and_normalized_moves_regardless_of_quantity(db):
    create(
        db,
        """
        INSERT INTO games VALUES ('empty','square8',2,0,'now','completed',NULL);
        INSERT INTO game_moves VALUES ('orphan', 1, '{}');
    """,
    )
    before = contents(db)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert not result.games_deleted and not result.error
    assert contents(db) == before


def test_child_failure_does_not_leave_half_a_game(db, monkeypatch):
    create(db)
    before = contents(db)
    connect = sqlite3.connect

    def observed(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_authorizer(
            lambda action, name, *_: sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_DELETE and name == "game_players"
            else sqlite3.SQLITE_OK
        )
        return conn

    monkeypatch.setattr(sqlite3, "connect", observed)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert contents(db) == before
    assert result.error and not result.games_deleted and not result.related_records_deleted


def test_aggregated_json_survives_in_a_mixed_layout(db):
    create(
        db,
        """ALTER TABLE games ADD COLUMN Moves_JSON TEXT;
        UPDATE games SET moves_json='[{"type":"place_ring"}]';""",
    )
    before = contents(db)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert contents(db) == before
    assert not result.error and result.games_deleted == 0


def test_conflicting_preview_and_execute_cannot_delete_the_synthetic_row(db, monkeypatch):
    create(db)
    before = contents(db)
    try:
        with pytest.raises(SystemExit) as exit_info:
            cli(db, monkeypatch, "--dry-run", "--execute")
        assert exit_info.value.code != 0
    finally:
        assert contents(db) == before


# Different legacy key declarations can let the same WHERE match two games.
_COLLISIONS = [("TEXT COLLATE NOCASE", "abc", "ABC"), ("TEXT COLLATE RTRIM", "abc", "abc ")]


def games_with_similar_ids(db, first, second):
    create(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        for table in ("games", "game_initial_state", "game_players"):
            conn.execute(f"UPDATE {table} SET game_id=?", (first,))
        conn.execute("INSERT INTO games VALUES (?, 'square8', 2, 1, 'now', 'completed', NULL)", (second,))
        conn.execute("INSERT INTO game_moves VALUES (?, 0, '{}')", (second,))


@pytest.mark.parametrize("table", ["game_players", "game_initial_state"])
@pytest.mark.parametrize("key,first,second", [*_COLLISIONS, ("INTEGER", "01", "1")])
def test_refuses_setup_that_also_matches_a_different_game(db, table, key, first, second):
    games_with_similar_ids(db, first, second)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(f"DROP TABLE {table}")
        conn.execute(f"CREATE TABLE {table} (game_id {key} PRIMARY KEY)")
        conn.execute(f"INSERT INTO {table} VALUES (?)", (second,))
    before = contents(db)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert contents(db) == before
    assert result.error and result.games_deleted == 0 and not result.related_records_deleted


@pytest.mark.parametrize(
    "table", ["game_moves", "game_history_entries", "game_choices", "game_state_snapshots", "game_nnue_features"]
)
@pytest.mark.parametrize("key,first,second", _COLLISIONS)
def test_preserves_play_match_using_the_child_collation(db, table, key, first, second):
    create(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        for setup in ("games", "game_players", "game_initial_state"):
            conn.execute(f"UPDATE {setup} SET game_id=?", (first,))
        conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.execute(
            f"CREATE TABLE {table} (game_id {key}, move_number INTEGER, move_json TEXT, PRIMARY KEY (game_id, move_number))"
        )
        conn.execute(f"INSERT INTO {table} VALUES (?, 0, '{{}}')", (second,))
    before = contents(db)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert contents(db) == before
    assert not result.error and result.games_deleted == 0


def test_legacy_setup_is_refused_before_reporting_candidates(db):
    create(
        db,
        """
        DROP TABLE game_players;
        CREATE TABLE game_players (game_id TEXT COLLATE NOCASE);
        INSERT INTO game_players VALUES ('ORPHAN');
    """,
    )
    before = contents(db)
    for scan in (cleanup.find_orphan_games, cleanup.list_orphans_by_config):
        with pytest.raises(sqlite3.DatabaseError, match="game_players"):
            scan(db)
    result = cleanup.cleanup_orphan_games(db)
    assert result.error and not result.orphan_games and result.games_deleted == 0
    assert contents(db) == before


def test_distinct_text_ids_delete_only_the_matching_setup(db):
    games_with_similar_ids(db, "abc", "ABC")
    with closing(sqlite3.connect(db)) as conn, conn:
        for table in ("game_players", "game_initial_state"):
            conn.execute(f"INSERT INTO {table} VALUES ('ABC')")
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert not result.error and result.games_deleted == 1
    with closing(sqlite3.connect(db)) as conn:
        for table in ("games", "game_moves", "game_players", "game_initial_state"):
            assert conn.execute(f"SELECT game_id FROM {table}").fetchall() == [("ABC",)]


def test_exact_nocase_setup_is_still_eligible(db):
    create(
        db,
        """
        DROP TABLE game_players;
        CREATE TABLE game_players (game_id TEXT COLLATE NOCASE);
        INSERT INTO game_players VALUES ('orphan');
    """,
    )
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert not result.error and result.games_deleted == 1
    assert result.related_records_deleted == {"game_players": 1, "game_initial_state": 1}


def test_numeric_play_alias_already_protects_the_game(db):
    games_with_similar_ids(db, "01", "1")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DROP TABLE game_moves")
        conn.execute("CREATE TABLE game_moves (game_id INTEGER, move_number INTEGER, move_json TEXT)")
        conn.execute("INSERT INTO game_moves VALUES (1, 0, '{}')")
    before = contents(db)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert not result.error and result.games_deleted == 0
    assert contents(db) == before


@pytest.mark.parametrize("child", ["game_players", "game_initial_state"])
def test_parent_collation_cannot_leave_an_ambiguous_setup_row(db, child):
    create(
        db,
        """
        DROP TABLE games;
        CREATE TABLE games (game_id TEXT COLLATE NOCASE PRIMARY KEY, board_type TEXT, num_players INTEGER,
            total_moves INTEGER, created_at TEXT, game_status TEXT);
        INSERT INTO games VALUES ('orphan','square8',2,10,'now','completed');
    """,
    )
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(f"UPDATE {child} SET game_id='ORPHAN'")
    before = contents(db)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert contents(db) == before
    assert result.error and result.games_deleted == 0


@pytest.mark.parametrize("unread", [False, True])
def test_preview_of_a_closed_wal_database(db, unread):
    create(db)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        conn.execute("INSERT INTO game_moves VALUES ('orphan', 0, '{}')")
        if unread:
            conn.commit()
            pending = Path(f"{db}-wal").read_bytes()
        conn.rollback()
    for suffix in ("-wal", "-shm"):
        Path(f"{db}{suffix}").unlink(missing_ok=True)
    if unread:
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("DELETE FROM game_moves")
            conn.commit()
        Path(f"{db}-shm").unlink(missing_ok=True)
        Path(f"{db}-wal").write_bytes(pending)
    before = {path.name: path.read_bytes() for path in db.parent.iterdir()}
    result = cleanup.cleanup_orphan_games(db)
    # The move is only in the -wal file. Ignoring that file would condemn the game.
    assert result.games_deleted == (0 if unread else 1)
    assert unread or result.error is None
    after = {path.name: path.read_bytes() for path in db.parent.iterdir()}
    after.pop(f"{db.name}-shm", None)  # SQLite's own index of the -wal file, not data.
    assert after == before
