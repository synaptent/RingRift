"""Use the replay schema, not just the historical zero-based inline format."""

import sqlite3
from contextlib import closing

import pytest

from app.analysis import GameBalanceAnalyzer, analyze_game_balance
from app.db.game_replay import SCHEMA_SQL, SCHEMA_VERSION


@pytest.fixture
def replay_db(tmp_path):
    db = tmp_path / "experimental_replays #1?.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript(SCHEMA_SQL)
        for i, (board, players, winner, status) in enumerate(
            [
                ("hex8", 3, 1, "completed"),
                ("hex8", 3, 3, "finished"),
                ("hex8", 3, 0, "completed"),
                ("hex8", 3, None, "completed"),
                ("hex8", 3, 2, "active"),
                ("hex8", 3, 2, "abandoned"),
                ("square8", 3, 2, "completed"),
                ("hex8", 2, 2, "completed"),
            ]
        ):
            date = f"2026-01-{i + 1:02}"
            conn.execute(
                """INSERT INTO games
                   (game_id, board_type, num_players, winner, game_status, total_moves,
                    total_turns, created_at, completed_at, schema_version)
                   VALUES (?, ?, ?, ?, 'active', ?, 3, ?, ?, ?)""",
                (str(i), board, players, winner, 5 + i, date, date, SCHEMA_VERSION),
            )
            conn.executemany(
                """INSERT INTO game_moves
                   (game_id, move_number, turn_number, player, phase, move_type, move_json)
                   VALUES (?, ?, 1, 1, 'movement', 'move_stack', '{}')""",
                [(str(i), n) for n in range(1, 6 + i)],
            )
            conn.execute("UPDATE games SET game_status = ? WHERE game_id = ?", (status, str(i)))
    return db


def test_documented_analysis_reads_completed_replays_without_changing_the_input(replay_db, tmp_path):
    original = replay_db.read_bytes()
    output = tmp_path / "results" / "hex.txt"
    report = analyze_game_balance(replay_db, "hex8", 3, output)
    assert report.total_games == 4
    assert report.draw_rate == 0.5
    assert report.win_distribution == {0: 1, 1: 0, 2: 1}
    assert report.first_player_stats.wins == 1
    assert report.first_player_stats.losses == 1
    assert report.first_player_stats.draws == 2
    assert report.first_player_advantage == pytest.approx(0.25 - 1 / 3)
    assert report.length_distribution == [8, 7, 6, 5]
    assert report.game_length_stats.mean == report.avg_game_length == 6.5
    assert report.summary in output.read_text()
    assert replay_db.read_bytes() == original


def test_cross_config_includes_hex8_without_mixing_board_or_seat_counts(replay_db):
    reports = GameBalanceAnalyzer(replay_db, "square8", 2).analyze_all_configs().per_config_stats
    assert reports["hex8_3p"].total_games == 4
    assert reports["hex8_2p"].win_distribution == {0: 0, 1: 1}
    assert reports["square8_3p"].win_distribution == {0: 0, 1: 1, 2: 0}


def test_trends_are_oldest_first_with_the_right_multiplayer_baseline(replay_db):
    analyzer = GameBalanceAnalyzer(replay_db, "hex8", 3)
    early, late = analyzer.track_balance_over_time(window_size=2, step_size=2)
    assert early["first_game_date"] == "2026-01-01"
    assert early["last_game_date"] == "2026-01-02"
    assert early["first_player_advantage"] == pytest.approx(0.5 - 1 / 3)
    assert late["first_player_advantage"] == pytest.approx(-1 / 3)
    assert late["draw_rate"] == 1
    assert [g["game_id"] for g in analyzer._load_games(limit=1)] == ["3"]


def test_bad_seat_number_cannot_disappear_from_a_report(replay_db):
    with closing(sqlite3.connect(replay_db)) as conn, conn:
        conn.execute("UPDATE games SET winner = 4 WHERE game_id = '1'")
    with pytest.raises(ValueError, match="winner"):
        GameBalanceAnalyzer(replay_db, "hex8", 3).analyze()


def test_missing_input_is_not_created(tmp_path):
    db = tmp_path / "missing.db"
    with pytest.raises(sqlite3.Error):
        analyze_game_balance(db)
    assert not db.exists()


@pytest.fixture
def inline_db(tmp_path):
    db = tmp_path / "experimental_inline.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("""CREATE TABLE games
            (game_id TEXT, board_type TEXT, num_players INTEGER, winner INTEGER, status TEXT,
             move_history TEXT, created_at TEXT, completed_at TEXT)""")
        conn.executemany(
            """INSERT INTO games VALUES (?, 'square8', 2, ?, 'completed', ?, '2025', '2025')""",
            [("a", 0, "[{}, {}]"), ("b", 1, "{}"), ("c", None, '"broken"')],
        )
    return db


def test_legacy_winners_stay_zero_based_and_only_arrays_have_move_counts(inline_db):
    report = analyze_game_balance(inline_db)
    assert report.win_distribution == {0: 1, 1: 1}
    assert report.draw_rate == pytest.approx(1 / 3)
    assert report.length_distribution == [2]
    assert report.avg_game_length == 2


@pytest.mark.parametrize("kind", ["direct", "symlink", "hardlink", "wal"])
def test_report_cannot_replace_its_input_or_sidecars(inline_db, kind):
    original = inline_db.read_bytes()
    output = inline_db.with_suffix(".txt")
    if kind == "direct":
        output = inline_db
    elif kind == "symlink":
        output.symlink_to(inline_db)
    elif kind == "hardlink":
        output.hardlink_to(inline_db)
    else:
        output = inline_db.with_name(inline_db.name + "-wal")
    with pytest.raises(ValueError, match="input"):
        GameBalanceAnalyzer(inline_db).generate_report(output)
    assert inline_db.read_bytes() == original
    if kind == "wal":
        assert not output.exists()


def test_saved_summary_and_returned_result_use_one_read(inline_db, tmp_path, monkeypatch):
    reads = []
    load = GameBalanceAnalyzer._load_games

    def record(self, *args, **kwargs):
        reads.append(self.db_path)
        return load(self, *args, **kwargs)

    monkeypatch.setattr(GameBalanceAnalyzer, "_load_games", record)
    output = tmp_path / "report.txt"
    report = analyze_game_balance(inline_db, output_path=output)
    assert reads == [inline_db]
    assert report.summary in output.read_text()


def test_old_replay_dates_and_mixed_seat_windows(tmp_path):
    db = tmp_path / "experimental_old.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("""CREATE TABLE games (
            game_id TEXT, board_type TEXT, num_players INTEGER, game_status TEXT,
            winner INTEGER, total_moves INTEGER, created_at TEXT)""")
        conn.executemany(
            "INSERT INTO games VALUES (?, 'hex8', ?, 'completed', ?, 24, ?)",
            [("first", 2, 2, "2025-01-01"), ("second", 4, 1, "2025-01-02")],
        )
    analyzer = GameBalanceAnalyzer(db)
    [window] = analyzer.track_balance_over_time(2, 1)
    assert window["first_game_date"] == "2025-01-01"
    assert window["first_player_advantage"] == pytest.approx((1 - 0.5 - 0.25) / 2)
    assert analyzer._load_games(limit=0) == []
    with pytest.raises(ValueError):
        analyzer._load_games(limit=-1)
    with pytest.raises(ValueError):
        analyzer.track_balance_over_time(0, 1)


def test_bad_schema_cannot_masquerade_as_an_empty_cross_config_analysis(tmp_path):
    db = tmp_path / "experimental_other.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE games (id INTEGER)")
    with pytest.raises(sqlite3.OperationalError):
        GameBalanceAnalyzer(db).analyze_all_configs()


def test_failed_publication_preserves_previous_report(inline_db, tmp_path, monkeypatch):
    output = tmp_path / "report.txt"
    output.write_text("earlier report")

    def fail(*args):
        raise OSError("simulated rename failure")

    monkeypatch.setattr("app.utils.file_utils.os.replace", fail)
    with pytest.raises(OSError, match="simulated"):
        analyze_game_balance(inline_db, output_path=output)
    assert output.read_text() == "earlier report"
