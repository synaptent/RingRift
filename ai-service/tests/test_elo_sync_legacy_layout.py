"""Rating recalculation after an Elo merge on older match_history layouts.

Typed-out history used by every "applies" test (square8, two players, K=32,
start 1500, expected score E = 1 / (1 + 10 ** ((Rb - Ra) / 400))):

  g1 alpha beats beta : E = 0.5                  alpha 1516.000  beta 1484.000
  g2 alpha beats beta : E = 1/(1+10**(-32/400))
                          = 1/(1+0.83176) = 0.54592
                        alpha += 32*(1-0.54592) = +14.5305 -> 1530.5305
                        beta  -= 32*0.45408     = -14.5305 -> 1469.4695
  g3 alpha draws gamma: E = 1/(1+10**(-30.5305/400))
                          = 1/(1+0.83888) = 0.54382
                        alpha += 32*(0.5-0.54382) = -1.4019 -> 1529.1281
                        gamma += 32*(0.5-0.45618) = +1.4024 -> 1501.4024

Final: alpha 1529.128 (2 wins, 1 draw), beta 1469.470 (2 losses),
gamma 1501.402 (1 draw).
"""

import re
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from app.tournament.elo_sync_manager import EloSyncManager

ALL_OPTIONAL = ("winner", "board_type", "num_players", "participant_ids", "winner_id")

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
    "alpha": (1529.128, 3, 2, 0, 1),
    "beta": (1469.470, 2, 0, 2, 0),
    "gamma": (1501.402, 1, 0, 0, 1),
}


REFUSED_LAYOUTS = {
    "no_board_type",
    "no_num_players",
    "no_winner_and_no_winner_id",
    "no_pair_and_no_participant_ids",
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


def build_manager(tmp_path: Path, layout: str, rows: list[dict]):
    """Create a layout-specific database in tmp_path and a manager over it."""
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
    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        manager = EloSyncManager(db_path=db_path, coordinator_host="test", sync_interval=60)
    return manager, db_path


def recalc(manager: EloSyncManager, db_path: Path, tmp_path: Path):
    """Run the recalculation; return (result, statements, ratings, files before/after)."""
    before = sorted(p.name for p in tmp_path.iterdir())
    statements: list[str] = []
    conn = sqlite3.connect(db_path)
    conn.set_trace_callback(statements.append)
    result = manager._recalculate_ratings_from_history_sync(conn)
    conn.close()
    check = sqlite3.connect(db_path)
    ratings = {
        r[0]: r[1:]
        for r in check.execute(
            "SELECT participant_id, rating, games_played, wins, losses, draws FROM elo_ratings"
        )
    }
    check.close()
    after = sorted(p.name for p in tmp_path.iterdir())
    return result, statements, ratings, before, after


def assert_expected_ratings(ratings):
    assert set(ratings) == set(EXPECTED)
    for name, (rating, games, wins, losses, draws) in EXPECTED.items():
        assert ratings[name][0] == pytest.approx(rating, abs=1e-3)
        assert ratings[name][1:] == (games, wins, losses, draws)


def assert_sentinel_untouched(ratings):
    assert ratings == {"zeta": (1234.5, 7, 3, 3, 1)}


class TestRecalculationAppliesOnLayoutsWithOptionalColumnsMissing:
    @pytest.mark.parametrize(
        "layout",
        [
            "current",
            "no_participant_ids",
            "no_winner_id",
            "no_winner",
            "no_pair_columns",
        ],
    )
    def test_ratings_equal_typed_out_values(self, tmp_path, layout, caplog):
        manager, db_path = build_manager(tmp_path, layout, history_rows())
        with caplog.at_level("INFO"):
            result, _, ratings, before, after = recalc(manager, db_path, tmp_path)
        assert result is True
        assert_expected_ratings(ratings)
        assert before == after
        assert "skipped" not in caplog.text
        assert "Recalculated 3 ratings from 3 matches" in caplog.text

    @pytest.mark.parametrize("layout", list(LAYOUTS))
    def test_sql_never_names_a_column_the_table_lacks(self, tmp_path, layout):
        manager, db_path = build_manager(tmp_path, layout, history_rows())
        _, statements, _, _, _ = recalc(manager, db_path, tmp_path)
        conn = sqlite3.connect(db_path)
        real = {r[1] for r in conn.execute("PRAGMA table_info(match_history)")}
        conn.close()
        selects = [s for s in statements if "FROM match_history" in s]
        assert bool(selects) == (layout not in REFUSED_LAYOUTS)
        for statement in selects:
            bare = re.sub(r"NULL AS \w+", "", statement)
            used = set(re.findall(r"[A-Za-z_]+", bare))
            for name in (*ALL_OPTIONAL, "participant_a", "participant_b"):
                if name not in real:
                    assert name not in used, (layout, name, statement)


class TestRecalculationRefusesLayoutsThatCannotSupportIt:
    @pytest.mark.parametrize(
        ("layout", "missing"),
        [
            ("no_board_type", "board_type"),
            ("no_num_players", "num_players"),
            ("no_winner_and_no_winner_id", "winner (or winner_id)"),
            (
                "no_pair_and_no_participant_ids",
                "participant_ids (or a participant column pair)",
            ),
        ],
    )
    def test_warns_once_naming_missing_column_and_leaves_ratings(
        self, tmp_path, layout, missing, caplog
    ):
        manager, db_path = build_manager(tmp_path, layout, history_rows())
        with caplog.at_level("INFO"):
            result, statements, ratings, before, after = recalc(manager, db_path, tmp_path)
        assert result is False
        assert_sentinel_untouched(ratings)
        assert before == after
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert warnings == [
            "[EloSync] Cannot recalculate ratings: match_history lacks required "
            f"column(s): {missing}; ratings left unchanged"
        ]
        assert not [s for s in statements if "FROM match_history" in s]
        assert not [s for s in statements if "DELETE" in s]


class TestRowsWithoutParticipants:
    def test_mixed_history_skips_exact_count_and_applies_the_rest(self, tmp_path, caplog):
        rows = history_rows()
        # Two extra rows with a winner but no participants at all, earlier than g1.
        blank = {
            "participant_a": None,
            "participant_b": None,
            "winner": "alpha",
            "board_type": "square8",
            "num_players": 2,
            "timestamp": 0.5,
            "participant_ids": None,
            "winner_id": "alpha",
        }
        rows += [blank, {**blank, "timestamp": 0.6}]
        manager, db_path = build_manager(tmp_path, "current", rows)
        with caplog.at_level("INFO"):
            result, _, ratings, before, after = recalc(manager, db_path, tmp_path)
        assert result is True
        assert_expected_ratings(ratings)
        assert before == after
        assert "Recalculated 3 ratings from 5 matches (2 skipped - missing participants)" in caplog.text

    def test_every_row_skipped_is_reported_not_done_and_ratings_stay(self, tmp_path, caplog):
        rows = history_rows()
        for row in rows:
            row["participant_a"] = row["participant_b"] = None
        manager, db_path = build_manager(tmp_path, "no_participant_ids", rows)
        with caplog.at_level("INFO"):
            result, statements, ratings, before, after = recalc(manager, db_path, tmp_path)
        assert result is False
        assert_sentinel_untouched(ratings)
        assert before == after
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert warnings == [
            "[EloSync] Ratings NOT recalculated: all 3 matches skipped - "
            "missing participants or winner; ratings left unchanged"
        ]
        assert not [s for s in statements if "DELETE" in s]
        assert "Recalculated" not in caplog.text


@pytest.mark.parametrize("layout,rows", [
    ("current", []),
    ("no_participant_ids", history_rows([("alpha", "beta", None, 1.0)])),
    ("current", history_rows([("alpha", "beta", "unknown", 1.0)])),
    ("current", history_rows([("alpha", "alpha", "alpha", 1.0)])),
    ("current", history_rows([("candidate_a", "candidate_b", "candidate_a", 1.0)])),
    ("no_pair_columns", [dict(history_rows()[0], participant_ids='["a","b","c"]', winner_id="a")]),
    ("no_pair_columns", [dict(history_rows()[0], participant_ids='[[],{}]')]),
])
def test_no_usable_replacement_preserves_ratings(tmp_path, layout, rows):
    manager, db = build_manager(tmp_path, layout, rows)
    result, statements, ratings, _, _ = recalc(manager, db, tmp_path)
    assert result is False
    assert_sentinel_untouched(ratings)
    assert not any("DELETE" in sql for sql in statements)


def test_bad_winner_does_not_create_phantom_ratings(tmp_path):
    rows = history_rows() + history_rows([("ghost", "other", "absent", 4.0)])
    manager, db = build_manager(tmp_path, "current", rows)
    result, _, ratings, _, _ = recalc(manager, db, tmp_path)
    assert result is True
    assert_expected_ratings(ratings)


def test_json_service_draw_and_peak_layout(tmp_path):
    rows = history_rows() + history_rows([("alpha", "beta", None, 4.0)])
    manager, db = build_manager(tmp_path, "no_pair_columns", rows)
    with sqlite3.connect(db) as conn:
        conn.execute("ALTER TABLE match_history DROP COLUMN winner")
        conn.execute("ALTER TABLE elo_ratings RENAME COLUMN rating_deviation TO peak_rating")
        conn.execute("ALTER TABLE elo_ratings ADD COLUMN harness_type TEXT")
        conn.execute("UPDATE elo_ratings SET participant_id='alpha', harness_type='mcts'")
    result, _, ratings, _, _ = recalc(manager, db, tmp_path)
    assert result and ratings["alpha"][1:] == (4, 2, 0, 2)
    with sqlite3.connect(db) as conn:
        peak, harness = conn.execute(
            "SELECT peak_rating, harness_type FROM elo_ratings WHERE participant_id='alpha'"
        ).fetchone()
    assert peak > ratings["alpha"][0]
    assert harness == "mcts"


def test_rebuild_rollback_even_if_caller_commits_after_insert_error(tmp_path):
    manager, db = build_manager(tmp_path, "current", history_rows())
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TRIGGER reject_beta BEFORE INSERT ON elo_ratings
            WHEN NEW.participant_id='beta' BEGIN SELECT RAISE(ABORT, 'failed'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            manager._recalculate_ratings_from_history_sync(conn)
        conn.commit()
        assert conn.execute("SELECT * FROM elo_ratings").fetchall() == [SENTINEL_ROW]


def test_rebuild_preserves_unrepresented_configurations(tmp_path):
    manager, db = build_manager(tmp_path, "current", history_rows())
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE elo_ratings SET board_type='hex8'")
    result, _, ratings, _, _ = recalc(manager, db, tmp_path)
    assert result
    assert ratings.pop("zeta") == (1234.5, 7, 3, 3, 1)
    assert_expected_ratings(ratings)
