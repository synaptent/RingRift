"""Rebuilding ratings from older match_history layouts.

Typed-out history used by every "applies" test (square8, two players, start 1500,
K = 32 * 1.5 for players with fewer than 30 games, as EloService has it,
expected score E = 1 / (1 + 10 ** ((Rb - Ra) / 400))):

  g1 alpha beats beta : E = 0.5                  alpha 1524.000  beta 1476.000
  g2 alpha beats beta : E = 1/(1+10**(-48/400)) = 0.56864
                        alpha += 48*(1-0.56864) = +20.705  -> 1544.705
                        beta  -= 20.705                    -> 1455.295
  g3 alpha draws gamma: E = 1/(1+10**(-44.705/400)) = 0.56398
                        alpha += 48*(0.5-0.56398) = -3.071 -> 1541.634
                        gamma += 3.071                     -> 1503.071

Final: alpha 1541.634 (2 wins, 1 draw), beta 1455.295 (2 losses), gamma 1503.071 (1 draw).
"""

import sqlite3
from pathlib import Path

import pytest

from app.training.elo_rebuild import RebuildReport, rebuild_ratings

LAYOUTS = {
    "current": """CREATE TABLE match_history (
        id INTEGER PRIMARY KEY, participant_a TEXT, participant_b TEXT, winner TEXT,
        board_type TEXT, num_players INTEGER, timestamp REAL,
        participant_ids TEXT, winner_id TEXT)""",
    "no_board_type": """CREATE TABLE match_history (
        id INTEGER PRIMARY KEY, participant_a TEXT, participant_b TEXT, winner TEXT,
        num_players INTEGER, timestamp REAL,
        participant_ids TEXT, winner_id TEXT)""",
    "no_num_players": """CREATE TABLE match_history (
        id INTEGER PRIMARY KEY, participant_a TEXT, participant_b TEXT, winner TEXT,
        board_type TEXT, timestamp REAL,
        participant_ids TEXT, winner_id TEXT)""",
    "no_participant_ids": """CREATE TABLE match_history (
        id INTEGER PRIMARY KEY, participant_a TEXT, participant_b TEXT, winner TEXT,
        board_type TEXT, num_players INTEGER, timestamp REAL, winner_id TEXT)""",
    "no_winner_id": """CREATE TABLE match_history (
        id INTEGER PRIMARY KEY, participant_a TEXT, participant_b TEXT, winner TEXT,
        board_type TEXT, num_players INTEGER, timestamp REAL, participant_ids TEXT)""",
    "no_winner": """CREATE TABLE match_history (
        id INTEGER PRIMARY KEY, participant_a TEXT, participant_b TEXT,
        board_type TEXT, num_players INTEGER, timestamp REAL,
        participant_ids TEXT, winner_id TEXT)""",
    "no_winner_and_no_winner_id": """CREATE TABLE match_history (
        id INTEGER PRIMARY KEY, participant_a TEXT, participant_b TEXT,
        board_type TEXT, num_players INTEGER, timestamp REAL, participant_ids TEXT)""",
    "no_pair_columns": """CREATE TABLE match_history (
        id INTEGER PRIMARY KEY, winner TEXT,
        board_type TEXT, num_players INTEGER, timestamp REAL,
        participant_ids TEXT, winner_id TEXT)""",
    "no_pair_and_no_participant_ids": """CREATE TABLE match_history (
        id INTEGER PRIMARY KEY, winner TEXT,
        board_type TEXT, num_players INTEGER, timestamp REAL, winner_id TEXT)""",
}

ELO_RATINGS_SQL = """CREATE TABLE elo_ratings (
    participant_id TEXT NOT NULL, board_type TEXT NOT NULL, num_players INTEGER NOT NULL,
    rating REAL, games_played INTEGER, wins INTEGER, losses INTEGER, draws INTEGER,
    rating_deviation REAL, last_update REAL,
    PRIMARY KEY (participant_id, board_type, num_players))"""

SENTINEL_ROW = ("zeta", "square8", 2, 1234.5, 7, 3, 3, 1, 111.0, 5.0)

HISTORY = [
    ("alpha", "beta", "alpha", 1.0),
    ("alpha", "beta", "alpha", 2.0),
    ("alpha", "gamma", "draw", 3.0),
]

EXPECTED = {
    "alpha": (1541.634, 3, 2, 0, 1),
    "beta": (1455.295, 2, 0, 2, 0),
    "gamma": (1503.071, 1, 0, 0, 1),
}


def history_rows(history=HISTORY):
    return [
        {
            "participant_a": a,
            "participant_b": b,
            "winner": winner,
            "board_type": "square8",
            "num_players": 2,
            "timestamp": ts,
            "participant_ids": f'["{a}", "{b}"]',
            "winner_id": winner,
        }
        for a, b, winner, ts in history
    ]


def build_database(tmp_path: Path, layout: str, rows: list[dict]) -> Path:
    """Create a layout-specific database in tmp_path."""
    db_path = tmp_path / "elo.db"
    conn = sqlite3.connect(db_path)
    conn.execute(LAYOUTS[layout])
    conn.execute(ELO_RATINGS_SQL)
    conn.execute("INSERT INTO elo_ratings VALUES (?,?,?,?,?,?,?,?,?,?)", SENTINEL_ROW)
    columns = {r[1] for r in conn.execute("PRAGMA table_info(match_history)")}
    for row in rows:
        kept = {k: v for k, v in row.items() if k in columns}
        names = ", ".join(kept)
        marks = ", ".join("?" for _ in kept)
        conn.execute(f"INSERT INTO match_history ({names}) VALUES ({marks})", tuple(kept.values()))
    conn.commit()
    conn.close()
    return db_path


def rebuild(db_path: Path) -> tuple[RebuildReport, dict[str, tuple]]:
    """Rebuild, and return the report and the ratings."""
    report = rebuild_ratings(db_path, apply=True, drop_unexplained=True)
    return report, read_ratings(db_path)


def read_ratings(db_path: Path) -> dict[str, tuple]:
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT participant_id, rating, games_played, wins, losses, draws FROM elo_ratings"
    ).fetchall()
    conn.close()
    return {row[0]: row[1:] for row in rows}


def assert_expected_ratings(ratings):
    assert set(ratings) == set(EXPECTED)
    for name, (rating, games, wins, losses, draws) in EXPECTED.items():
        assert ratings[name][0] == pytest.approx(rating, abs=1e-3)
        assert ratings[name][1:] == (games, wins, losses, draws)


def assert_sentinel_untouched(ratings):
    assert ratings == {"zeta": (1234.5, 7, 3, 3, 1)}


@pytest.mark.parametrize(
    "layout", ["current", "no_participant_ids", "no_winner_id", "no_winner", "no_pair_columns"]
)
def test_ratings_equal_typed_out_values(tmp_path, layout):
    db = build_database(tmp_path, layout, history_rows())
    report, ratings = rebuild(db)
    assert_expected_ratings(ratings)
    assert (report.rated, report.left_out) == (3, 0)
    assert report.changes[("zeta", "square8", 2)] == ((1234.5, 7), None)
    assert read_ratings(report.backup) == {"zeta": (1234.5, 7, 3, 3, 1)}


@pytest.mark.parametrize(
    ("layout", "missing"),
    [
        ("no_board_type", "board_type"),
        ("no_num_players", "num_players"),
        ("no_winner_and_no_winner_id", "winner"),
        ("no_pair_and_no_participant_ids", "participant column"),
    ],
)
def test_layouts_that_cannot_support_it_are_refused(tmp_path, layout, missing):
    db = build_database(tmp_path, layout, history_rows())
    with pytest.raises(ValueError, match=missing):
        rebuild_ratings(db, apply=True, drop_unexplained=True)
    assert_sentinel_untouched(read_ratings(db))
    assert [path.name for path in tmp_path.iterdir()] == [db.name]


def test_rows_without_participants_are_counted_and_left_out(tmp_path):
    blank = {**history_rows()[0], "participant_a": None, "participant_b": None, "participant_ids": None}
    rows = [*history_rows(), {**blank, "timestamp": 0.5}, {**blank, "timestamp": 0.6}]
    report, ratings = rebuild(build_database(tmp_path, "current", rows))
    assert_expected_ratings(ratings)
    assert (report.rated, report.left_out) == (3, 2)


@pytest.mark.parametrize(("layout", "rows"), [
    ("current", []),
    ("no_participant_ids", history_rows([("alpha", "beta", None, 1.0)])),
    ("current", history_rows([("alpha", "beta", "unknown", 1.0)])),
    ("current", history_rows([("alpha", "alpha", "alpha", 1.0)])),
    ("current", history_rows([("candidate_a", "candidate_b", "candidate_a", 1.0)])),
    ("no_pair_columns", [dict(history_rows()[0], participant_ids='[[],{}]')]),
])
def test_no_usable_match_preserves_ratings(tmp_path, layout, rows):
    db = build_database(tmp_path, layout, rows)
    report, ratings = rebuild(db)
    assert (report.rated, report.backup) == (0, None)
    assert_sentinel_untouched(ratings)
    assert [path.name for path in tmp_path.iterdir()] == [db.name]


def test_bad_winner_does_not_create_phantom_ratings(tmp_path):
    rows = history_rows() + history_rows([("ghost", "other", "absent", 4.0)])
    _, ratings = rebuild(build_database(tmp_path, "current", rows))
    assert_expected_ratings(ratings)


def test_the_other_columns_of_a_rating_stay(tmp_path):
    db = build_database(tmp_path, "current", history_rows())
    with sqlite3.connect(db) as conn:
        conn.execute("ALTER TABLE elo_ratings RENAME COLUMN rating_deviation TO peak_rating")
        conn.execute("ALTER TABLE elo_ratings ADD COLUMN archived_at REAL")
        conn.execute("UPDATE elo_ratings SET participant_id = 'alpha', archived_at = 7, peak_rating = 1900")
    conn.close()
    rebuild(db)
    conn = sqlite3.connect(db)
    peak, archived_at = conn.execute(
        "SELECT peak_rating, archived_at FROM elo_ratings WHERE participant_id = 'alpha'"
    ).fetchone()
    conn.close()
    assert peak == pytest.approx(1544.705, abs=1e-3)
    assert archived_at == 7


def test_an_error_while_writing_changes_nothing(tmp_path):
    db = build_database(tmp_path, "current", history_rows())
    conn = sqlite3.connect(db)
    conn.execute("""CREATE TRIGGER reject_beta BEFORE INSERT ON elo_ratings
        WHEN NEW.participant_id = 'gamma' BEGIN SELECT RAISE(ABORT, 'failed'); END""")
    conn.close()
    with pytest.raises(sqlite3.IntegrityError):
        rebuild_ratings(db, apply=True, drop_unexplained=True)
    assert_sentinel_untouched(read_ratings(db))


def test_boards_without_matches_keep_their_ratings(tmp_path):
    db = build_database(tmp_path, "current", history_rows())
    conn = sqlite3.connect(db)
    conn.execute("UPDATE elo_ratings SET board_type = 'hex8'")
    conn.commit()
    conn.close()
    _, ratings = rebuild(db)
    assert ratings.pop("zeta") == (1234.5, 7, 3, 3, 1)
    assert_expected_ratings(ratings)
