"""Regression tests for app.tournament.unified_elo_db.

Covers:
- str db_path support and complete schema creation (peak_rating, winner_id)
- Legacy schema migration adding missing peak_rating and winner_id columns
- update_rating / update_ratings_batch working on fresh DBs, NaN rejection, atomic rollback
- record_match / record_match_and_update working on fresh DBs, RD and peak_rating updates
- 2-player draw and multiplayer 1st-place tie recording winner=None (not first player)
- Multiplayer tie Elo symmetry via update_multiplayer_with_ties
- Input validation and safe rollback when BEGIN IMMEDIATE fails
- Exact participant membership in get_head_to_head and get_match_history (no SQL `_` wildcard)
- Legacy NULL participant_ids row handling in get_match_history
- get_ratings_batch NULL rating_deviation fallback and negative games_played clamping
- NULL rating safety in verify_database_integrity and reset_pinned_baselines
- check_winner_consistency verifying winner is in the match's own participant_ids
- Validation of negative limit / min_games parameters
"""

from __future__ import annotations

import json
import sqlite3
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from app.tournament.unified_elo_db import EloDatabase, UnifiedEloRating


class TestUnifiedEloDbParity:
    """Parity and correctness regressions for app.tournament.unified_elo_db."""

    def test_init_accepts_str_db_path_and_creates_complete_schema(self, tmp_path: Path) -> None:
        """EloDatabase must accept a str db_path and include peak_rating and winner_id columns."""
        db_file = tmp_path / "nested" / "elo.db"
        db = EloDatabase(str(db_file))  # type: ignore[arg-type]
        try:
            conn = db._get_connection()
            elo_info = {
                row[1]: row[4] for row in conn.execute("PRAGMA table_info(elo_ratings)").fetchall()
            }
            match_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(match_history)").fetchall()
            }
            assert "peak_rating" in elo_info
            assert elo_info["peak_rating"] == "1500.0"
            assert "winner_id" in match_cols

            # Inserting a row without peak_rating must default peak_rating to 1500.0
            conn.execute(
                "INSERT INTO elo_ratings (participant_id, board_type, num_players) "
                "VALUES ('default_peak_model', 'square8', 2)"
            )
            conn.commit()
            row = conn.execute(
                "SELECT rating, peak_rating FROM elo_ratings WHERE participant_id = 'default_peak_model'"
            ).fetchone()
            assert row["rating"] == pytest.approx(1500.0)
            assert row["peak_rating"] == pytest.approx(1500.0)
            # Missing initial rating lookup via get_rating defaults to 1500.0
            assert db.get_rating("unseen_model", "square8", 2).rating == pytest.approx(1500.0)
        finally:
            db.close()

    def test_update_rating_and_batch_succeed_on_fresh_db_and_track_peak_rating(
        self, tmp_path: Path
    ) -> None:
        """update_rating and update_ratings_batch must succeed on a fresh DB and track peak_rating."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            db.update_rating(UnifiedEloRating("m1", "square8", 2, rating=1650.0, games_played=5, wins=4, losses=1))
            db.update_rating(UnifiedEloRating("m1", "square8", 2, rating=1600.0, games_played=6, wins=4, losses=2))
            db.update_ratings_batch(
                [
                    UnifiedEloRating("m2", "square8", 2, rating=1550.0, games_played=2, wins=1, losses=1),
                    UnifiedEloRating("m3", "square8", 2, rating=1450.0, games_played=2, wins=1, losses=1),
                ]
            )
            row = db._get_connection().execute(
                "SELECT rating, peak_rating FROM elo_ratings WHERE participant_id = 'm1'"
            ).fetchone()
            assert row["rating"] == pytest.approx(1600.0)
            assert row["peak_rating"] == pytest.approx(1650.0)
            assert db.get_rating("m2", "square8", 2).rating == pytest.approx(1550.0)
        finally:
            db.close()

    def test_record_match_and_update_succeed_on_fresh_db_and_update_rd_and_peak(
        self, tmp_path: Path
    ) -> None:
        """record_match and record_match_and_update must work on fresh DB and update RD/peak_rating."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            mid1 = db.record_match(["a", "b"], [0, 1], "square8", 2, "t0")
            assert mid1 > 0

            mid2, ratings1 = db.record_match_and_update(["a", "b"], [0, 1], "square8", 2, "t1")
            assert mid2 > 0
            assert ratings1["a"] > 1500.0 > ratings1["b"]

            # Record a second match so ON CONFLICT DO UPDATE runs and RD decays
            _, ratings2 = db.record_match_and_update(["a", "b"], [0, 1], "square8", 2, "t1")
            assert ratings2["a"] > ratings1["a"]

            r_a = db.get_rating("a", "square8", 2)
            assert r_a.games_played == 2
            assert r_a.rating_deviation < UnifiedEloRating.INITIAL_RD
            row = db._get_connection().execute(
                "SELECT peak_rating FROM elo_ratings WHERE participant_id = 'a'"
            ).fetchone()
            assert row["peak_rating"] == pytest.approx(ratings2["a"])
        finally:
            db.close()

    def test_two_player_draw_records_winner_none_not_first_player(self, tmp_path: Path) -> None:
        """A 2-player draw (rankings=[0, 0]) must store winner=None, never participant_ids[0]."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            mid1 = db.record_match(["alice", "bob"], [0, 0], "square8", 2, "t_draw")
            mid2, _ = db.record_two_player_result(
                "alice", "bob", "square8", 2, "t_draw", is_draw=True
            )
            conn = db._get_connection()
            for mid in (mid1, mid2):
                row = conn.execute(
                    "SELECT winner, winner_id FROM match_history WHERE id = ?", (mid,)
                ).fetchone()
                assert row["winner"] is None
                assert row["winner_id"] is None
        finally:
            db.close()

    def test_multiplayer_ties_update_ratings_symmetrically_and_winner_none_on_first_place_tie(
        self, tmp_path: Path
    ) -> None:
        """Multiplayer tie for 1st ([0, 0, 2]) must give tied leaders equal Elo and winner=None."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            mid, new_ratings = db.record_match_and_update(
                ["p1", "p2", "p3"], [0, 0, 2], "square8", 3, "t_mp"
            )
            assert new_ratings["p1"] == pytest.approx(new_ratings["p2"], abs=1e-9)
            assert new_ratings["p1"] > 1500.0
            assert new_ratings["p3"] < 1500.0
            row = db._get_connection().execute(
                "SELECT winner, winner_id FROM match_history WHERE id = ?", (mid,)
            ).fetchone()
            assert row["winner"] is None
            assert row["winner_id"] is None
        finally:
            db.close()

    def test_record_match_and_update_validates_inputs_and_safe_rollback(
        self, tmp_path: Path
    ) -> None:
        """Invalid match inputs raise ValueError before DB writes, and BEGIN failure does not mask error."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            with pytest.raises(ValueError, match="2"):
                db.record_match_and_update(["solo"], [0], "square8", 2, "t1")
            with pytest.raises(ValueError, match="length"):
                db.record_match_and_update(["a", "b"], [0], "square8", 2, "t1")
            with pytest.raises(ValueError, match="uplicate"):
                db.record_match_and_update(["a", "a"], [0, 1], "square8", 2, "t1")
            with pytest.raises(ValueError, match="k_factor"):
                db.record_match_and_update(["a", "b"], [0, 1], "square8", 2, "t1", k_factor=float("nan"))
            with pytest.raises(ValueError, match="rank"):
                db.record_match_and_update(
                    ["a", "b"], [float("nan"), 1], "square8", 2, "t1"  # type: ignore[list-item]
                )

            # Simulate BEGIN IMMEDIATE raising OperationalError: must raise original error, not rollback error
            fake_conn = MagicMock()
            fake_conn.in_transaction = False
            fake_conn.execute.side_effect = sqlite3.OperationalError("database is locked")
            with (
                patch.object(db, "_get_connection", return_value=fake_conn),
                patch.object(db, "ensure_participant"),
                pytest.raises(sqlite3.OperationalError, match="database is locked"),
            ):
                db.record_match_and_update(["a", "b"], [0, 1], "square8", 2, "t1")
        finally:
            db.close()

    def test_get_head_to_head_avoids_sql_wildcard_and_uses_multiplayer_rankings(
        self, tmp_path: Path
    ) -> None:
        """get_head_to_head must not match `_` wildcards and must compare rankings in 3p games."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            # Wildcard decoy: modelX1 vs modelX2 must NOT match model_1 vs model_2
            db.record_match_and_update(["modelX1", "modelX2"], [0, 1], "square8", 2, "t_decoy")
            # 3p match where model_3 won (rank 0), model_1 placed 2nd (rank 1), model_2 placed 3rd (rank 2)
            db.record_match_and_update(
                ["model_1", "model_2", "model_3"], [1, 2, 0], "square8", 3, "t_3p"
            )

            h2h = db.get_head_to_head("model_1", "model_2")
            assert h2h["total_games"] == 1
            assert h2h["a_wins"] == 1
            assert h2h["b_wins"] == 0
            assert h2h["draws"] == 0
        finally:
            db.close()

    def test_get_match_history_avoids_wildcard_and_handles_legacy_null_participant_ids(
        self, tmp_path: Path
    ) -> None:
        """get_match_history must avoid `_` wildcard matches and handle NULL participant_ids rows."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            db.record_match_and_update(["modelX1", "modelX2"], [0, 1], "square8", 2, "t_decoy")
            db.record_match_and_update(["model_1", "model_2"], [0, 1], "square8", 2, "t_real")
            # Insert a legacy row where participant_ids is NULL
            conn = db._get_connection()
            conn.execute(
                """
                INSERT INTO match_history
                (participant_a, participant_b, participant_ids, rankings, winner, board_type,
                 num_players, timestamp, tournament_id)
                VALUES ('legacy_a', 'legacy_b', NULL, NULL, 'legacy_a', 'square8', 2, 12345.0, 't_legacy')
                """
            )
            conn.commit()

            filtered = db.get_match_history(participant_id="model_1")
            assert len(filtered) == 1
            assert filtered[0]["tournament_id"] == "t_real"

            all_rows = db.get_match_history(limit=10)
            legacy_rows = [r for r in all_rows if r["tournament_id"] == "t_legacy"]
            assert len(legacy_rows) == 1
            assert legacy_rows[0]["participant_ids"] == ["legacy_a", "legacy_b"]
        finally:
            db.close()

    def test_update_rating_rejects_nan_and_batch_rolls_back_atomically(
        self, tmp_path: Path
    ) -> None:
        """NaN rating must raise ValueError and batch failure must roll back earlier writes."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            with pytest.raises(ValueError, match="rating"):
                db.update_rating(UnifiedEloRating("bad", "square8", 2, rating=float("nan")))

            with pytest.raises(ValueError, match="rating"):
                db.update_ratings_batch(
                    [
                        UnifiedEloRating("good_before_fail", "square8", 2, rating=1700.0, games_played=5),
                        UnifiedEloRating("bad_second", "square8", 2, rating=float("inf"), games_played=5),
                    ]
                )
            # Atomic rollback: good_before_fail must NOT have been persisted
            assert db.get_rating("good_before_fail", "square8", 2).games_played == 0
        finally:
            db.close()

    def test_get_ratings_batch_coerces_null_rd_and_negative_games_clamped(
        self, tmp_path: Path
    ) -> None:
        """get_ratings_batch must default NULL rating_deviation to 350.0; negative games clamp RD/win_rate."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            conn = db._get_connection()
            conn.execute(
                """
                INSERT INTO elo_ratings
                (participant_id, board_type, num_players, rating, games_played,
                 wins, losses, draws, rating_deviation)
                VALUES ('m_null_rd', 'square8', 2, 1600.0, 10, 6, 4, 0, NULL)
                """
            )
            conn.commit()
            batch = db.get_ratings_batch(["m_null_rd"], "square8", 2)
            assert batch["m_null_rd"].rating_deviation == 350.0

            neg = UnifiedEloRating("neg", "square8", 2, games_played=-5, wins=1)
            assert neg.calculated_rd == neg.INITIAL_RD
            assert neg.win_rate == 0.0
        finally:
            db.close()

    def test_verify_integrity_and_reset_pinned_baselines_handle_null_rating(
        self, tmp_path: Path
    ) -> None:
        """NULL rating on a pinned baseline row must not crash verify_database_integrity or reset."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            conn = db._get_connection()
            conn.execute(
                """
                INSERT INTO elo_ratings
                (participant_id, board_type, num_players, rating, games_played, wins, losses, draws)
                VALUES ('baseline_random', 'square8', 2, NULL, 10, 0, 10, 0)
                """
            )
            conn.commit()

            integrity = db.verify_database_integrity()
            assert integrity["pinned_baselines"]["is_valid"] is False

            reset_count = db.reset_pinned_baselines()
            assert reset_count == 1
            assert db.get_rating("baseline_random", "square8", 2).rating == pytest.approx(400.0)
        finally:
            db.close()

    def test_check_winner_consistency_detects_winner_not_in_match_participants(
        self, tmp_path: Path
    ) -> None:
        """Winner present in participants table but NOT in the match's participant_ids must be flagged."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            for pid in ("a", "b", "outsider"):
                db.register_participant(pid)
            conn = db._get_connection()
            conn.execute(
                """
                INSERT INTO match_history
                (participant_a, participant_b, participant_ids, rankings, winner, winner_id,
                 board_type, num_players, timestamp, tournament_id)
                VALUES ('a', 'b', ?, '[0, 1]', 'outsider', 'outsider', 'square8', 2, 100.0, 't_corrupt')
                """,
                (json.dumps(["a", "b"]),),
            )
            conn.commit()

            issues = db.check_winner_consistency()
            assert len(issues) == 1
            assert issues[0]["winner_id"] == "outsider"
        finally:
            db.close()

    def test_upgrade_schema_adds_peak_rating_and_winner_id_to_legacy_db(
        self, tmp_path: Path
    ) -> None:
        """Opening EloDatabase on a legacy DB missing peak_rating & winner_id must migrate both."""
        db_path = tmp_path / "legacy.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE participants (
                participant_id TEXT PRIMARY KEY,
                participant_type TEXT NOT NULL DEFAULT 'model',
                model_path TEXT,
                metadata TEXT,
                created_at REAL,
                last_seen REAL
            );
            CREATE TABLE elo_ratings (
                participant_id TEXT NOT NULL,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                rating REAL DEFAULT 1500.0,
                games_played INTEGER DEFAULT 0,
                wins INTEGER DEFAULT 0,
                losses INTEGER DEFAULT 0,
                draws INTEGER DEFAULT 0,
                rating_deviation REAL DEFAULT 350.0,
                last_update REAL,
                PRIMARY KEY (participant_id, board_type, num_players)
            );
            CREATE TABLE match_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_a TEXT,
                participant_b TEXT,
                winner TEXT,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                game_length INTEGER,
                duration_sec REAL,
                timestamp REAL NOT NULL,
                tournament_id TEXT,
                metadata TEXT
            );
            CREATE TABLE rating_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_id TEXT NOT NULL,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                rating REAL NOT NULL,
                games_played INTEGER NOT NULL,
                timestamp REAL NOT NULL,
                tournament_id TEXT
            );
            """
        )
        conn.commit()
        conn.close()

        db = EloDatabase(db_path)
        try:
            conn_up = db._get_connection()
            elo_info = {
                row[1]: row[4] for row in conn_up.execute("PRAGMA table_info(elo_ratings)").fetchall()
            }
            assert elo_info["peak_rating"] == "1500.0"
            conn_up.execute(
                "INSERT INTO elo_ratings (participant_id, board_type, num_players) "
                "VALUES ('legacy_default_peak', 'square8', 2)"
            )
            conn_up.commit()
            peak_row = conn_up.execute(
                "SELECT peak_rating FROM elo_ratings WHERE participant_id = 'legacy_default_peak'"
            ).fetchone()
            assert peak_row["peak_rating"] == pytest.approx(1500.0)
            db.update_rating(UnifiedEloRating("m1", "square8", 2, rating=1600.0, games_played=1, wins=1))
            mid, _ = db.record_match_and_update(["m1", "m2"], [0, 1], "square8", 2, "t_mig")
            assert mid > 0
        finally:
            db.close()

    def test_query_methods_validate_negative_limit_and_min_games(self, tmp_path: Path) -> None:
        """Negative limit or min_games must raise ValueError instead of returning unbounded rows."""
        db = EloDatabase(tmp_path / "elo.db")
        try:
            with pytest.raises(ValueError, match="limit"):
                db.get_leaderboard(limit=-1)
            with pytest.raises(ValueError, match="min_games"):
                db.get_leaderboard(min_games=-1)
            with pytest.raises(ValueError, match="limit"):
                db.get_match_history(limit=-1)
            with pytest.raises(ValueError, match="limit"):
                db.get_rating_history("a", "square8", 2, limit=-1)
        finally:
            db.close()
