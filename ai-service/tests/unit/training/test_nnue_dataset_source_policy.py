"""Tests for shared source-policy filtering in app/training/nnue_dataset.py."""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from app.ai.nnue import get_feature_dim
from app.models import BoardType
from app.training import training_exclusions as exclusions
from app.training.nnue_dataset import (
    NNUEDatasetConfig,
    NNUESQLiteDataset,
    _training_games,
    count_available_samples,
    list_training_games,
)


def _config() -> NNUEDatasetConfig:
    """The made-up games here have no moves, so they can't pass the replay check. test_checked_games.py tests both."""
    return NNUEDatasetConfig(
        board_type=BoardType.SQUARE8, num_players=2, min_game_length=10, allow_unchecked_games=True
    )


def _create_nnue_db(
    path: Path,
    rows: list[tuple[str, str | None, str | None, int, str | None]],
    *,
    with_cached_features: bool = False,
) -> Path:
    """Create a synthetic SQLite DB with games, snapshots, and optional cached NNUE features."""
    dim = get_feature_dim(BoardType.SQUARE8)
    features = np.zeros(dim, dtype=np.float32)
    features[0] = 1  # The loader treats an all-zero vector as a failed extraction.
    blob = gzip.compress(features.tobytes())
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                game_status TEXT,
                winner INTEGER,
                total_moves INTEGER,
                excluded_from_training INTEGER DEFAULT 0,
                schema_version INTEGER DEFAULT 14,
                source TEXT,
                metadata_json TEXT,
                parity_status TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE game_state_snapshots (
                game_id TEXT,
                move_number INTEGER,
                state_json TEXT,
                compressed INTEGER DEFAULT 0,
                PRIMARY KEY (game_id, move_number)
            )
            """
        )
        if with_cached_features:
            conn.execute(
                """
                CREATE TABLE game_nnue_features (
                    game_id TEXT,
                    board_type TEXT,
                    move_number INTEGER,
                    player_perspective INTEGER,
                    features BLOB,
                    value REAL,
                    feature_dim INTEGER
                )
                """
            )
        for game_id, source, metadata_json, excluded, parity_status in rows:
            conn.execute(
                """
                INSERT INTO games (
                    game_id, board_type, num_players, game_status, winner, total_moves,
                    excluded_from_training, schema_version, source, metadata_json, parity_status
                ) VALUES (?, 'square8', 2, 'completed', 1, 20, ?, 14, ?, ?, ?)
                """,
                (game_id, excluded, source, metadata_json, parity_status),
            )
            conn.execute(
                "INSERT INTO game_state_snapshots VALUES (?, 0, '{}', 0)",
                (game_id,),
            )
            if with_cached_features:
                conn.execute(
                    "INSERT INTO game_nnue_features VALUES (?, 'square8', 0, 1, ?, 1.0, ?)",
                    (game_id, blob, dim),
                )
        conn.commit()
    return path


def _mixed_rows(reserved_id: str) -> list[tuple[str, str | None, str | None, int, str | None]]:
    return [
        # Allowed selfplay sources
        ("ok_selfplay", "selfplay", None, 0, None),
        ("ok_whole_turn", "whole_turn_selfplay", None, 0, None),
        ("ok_gumbel", "gumbel_selfplay", None, 0, None),
        ("ok_null_source", None, None, 0, None),
        # All four rating-game spellings (column and hidden inside metadata_json)
        ("bad_gauntlet", "gauntlet", None, 0, None),
        ("bad_gauntlet_prog", "gauntlet_gumbel", None, 0, None),
        ("bad_gauntlet_eval", "gauntlet_eval", None, 0, None),
        ("bad_baseline", "baseline_calibration", None, 0, None),
        ("bad_meta_baseline", "selfplay", json.dumps({"source": "baseline_calibration"}), 0, None),
        ("bad_meta_gauntlet", "selfplay", json.dumps({"source": "gauntlet_mcts"}), 0, None),
        # Other non-selfplay / excluded / reserved sources
        ("bad_tournament", "tournament", None, 0, None),
        ("bad_soak", "soak_test", None, 0, None),
        ("bad_human", "human_vs_ai", None, 0, None),
        ("bad_human_meta", "selfplay", json.dumps({"playerTypes": ["human", "ai"]}), 0, None),
        ("bad_quarantine", "quarantine", None, 0, None),
        ("bad_sandbox", "sandbox", json.dumps({"playerTypes": ["ai", "ai"]}), 0, "passed"),
        ("bad_excluded_meta", "selfplay", json.dumps({"excluded_from_training": True}), 0, None),
        (reserved_id, "selfplay", None, 0, None),
    ]


@pytest.fixture
def reserved_game_id(monkeypatch) -> str:
    exclusions.is_reserved_id.cache_clear()
    monkeypatch.setattr(
        exclusions,
        "EVALUATION_IDS",
        {hashlib.sha256(b"held_eval_game").hexdigest()},
    )
    yield "held_eval_game"
    exclusions.is_reserved_id.cache_clear()


def test_training_games_list_and_count_exclude_rating_and_reserved_sources(
    tmp_path: Path, reserved_game_id: str
) -> None:
    db = _create_nnue_db(tmp_path / "canonical.db", _mixed_rows(reserved_game_id))
    cfg = _config()
    expected = ["ok_gumbel", "ok_null_source", "ok_selfplay", "ok_whole_turn"]

    with sqlite3.connect(db) as conn:
        selected = [row[0] for row in _training_games(conn, cfg)]
    assert selected == expected
    assert list_training_games([str(db)], cfg) == expected
    counts = count_available_samples([str(db)], cfg)
    assert counts["total"] == len(expected)


def test_cached_nnue_features_query_excludes_rating_and_reserved_sources(
    tmp_path: Path, reserved_game_id: str
) -> None:
    db = _create_nnue_db(
        tmp_path / "canonical_cached.db",
        _mixed_rows(reserved_game_id),
        with_cached_features=True,
    )
    cfg = _config()
    dataset = NNUESQLiteDataset([str(db)], config=cfg)
    assert sorted(dataset.get_game_ids()) == ["ok_gumbel", "ok_null_source", "ok_selfplay", "ok_whole_turn"]


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("options_key", ["rulesOptions", "rules_options"])
def test_unchecked_replay_cannot_mix_joined_boards_into_nnue(
    tmp_path: Path, compressed: bool, options_key: str
) -> None:
    from app.training.initial_state import create_initial_state
    from app.training.training_rules import OTHER_RULES, training_problem

    # Cached features do not pass through the Python board decoder.
    openings = {
        "classic": ({}, {}),
        "unset": ({"boardEdges": None, "territoryJoins": None}, {"edges": None}),
        "joined": ({"boardEdges": "joined"}, {}),
        "corners": ({"territoryJoins": "corners"}, {}),
        "board_only": ({}, {"edges": "joined"}),
        "board_corners": ({}, {"territoryJoins": "corners"}),
        "leave_ring": ({"leaveRing": "either"}, {}),
    }
    db = _create_nnue_db(
        tmp_path / "experimental_rules.db",
        [(key, "selfplay", None, 0, None) for key in openings],
        with_cached_features=True,
    )
    state = create_initial_state(BoardType.SQUARE8, num_players=2).model_dump(mode="json", by_alias=True)
    state.pop("rulesOptions", None)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE game_initial_state (game_id TEXT PRIMARY KEY, initial_state_json BLOB, compressed INT)"
        )
        for key, (options, board) in openings.items():
            raw = json.dumps({**state, options_key: options, "board": {**state["board"], **board}})
            conn.execute(
                "INSERT INTO game_initial_state VALUES (?, ?, ?)",
                (key, gzip.compress(raw.encode()) if compressed else raw, int(compressed)),
            )
    paths = [str(db)]
    assert sorted(NNUESQLiteDataset(paths, config=_config()).get_game_ids()) == ["classic", "unset"]
    assert list_training_games(paths, _config()) == ["classic", "unset"]
    with sqlite3.connect(db) as conn:
        for key in openings:
            # Even a replay previously marked as checked needs the right rules.
            reason = training_problem(conn, key, marked={key}, allow_unchecked=False)
            assert reason == (None if key in ("classic", "unset") else OTHER_RULES)


@pytest.mark.parametrize("with_cached", [False, True])
def test_cross_db_reserved_game_id_is_excluded_in_either_order(
    tmp_path: Path, with_cached: bool
) -> None:
    db_a = _create_nnue_db(
        tmp_path / "a.db",
        [
            ("shared_rated", "selfplay", None, 0, None),
            ("clean_a", "selfplay", None, 0, None),
        ],
        with_cached_features=with_cached,
    )
    db_b = _create_nnue_db(
        tmp_path / "b.db",
        [
            ("shared_rated", "baseline_calibration", None, 0, None),
            ("clean_b", "selfplay", None, 0, None),
        ],
        with_cached_features=with_cached,
    )
    cfg = _config()

    for order in ([str(db_a), str(db_b)], [str(db_b), str(db_a)]):
        assert list_training_games(order, cfg) == ["clean_a", "clean_b"]
        if with_cached:
            ds = NNUESQLiteDataset(order, config=cfg)
            assert sorted(ds.get_game_ids()) == ["clean_a", "clean_b"]


def test_minimal_games_schema_without_source_columns_still_works(tmp_path: Path) -> None:
    db = tmp_path / "minimal.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                game_status TEXT,
                winner INTEGER,
                total_moves INTEGER,
                excluded_from_training INTEGER DEFAULT 0,
                schema_version INTEGER DEFAULT 14
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES ('legacy_ok', 'square8', 2, 'completed', 1, 20, 0, 14)"
        )
        conn.commit()
    cfg = _config()
    assert list_training_games([str(db)], cfg) == ["legacy_ok"]


@pytest.mark.parametrize("problem", ["wrong_board", "truncated", "invalid_deflate"])
def test_cached_features_skip_only_the_damaged_row(tmp_path: Path, problem: str) -> None:
    db = _create_nnue_db(
        tmp_path / "mixed_cache.db",
        [(name, "selfplay", None, 0, None) for name in ("first", "bad", "last")],
        with_cached_features=True,
    )
    with sqlite3.connect(db) as conn:
        if problem == "wrong_board":
            # The cached feature still advertises square8, but its game is hex8.
            conn.execute("UPDATE games SET board_type = 'hex8' WHERE game_id = 'bad'")
        else:
            (blob,) = conn.execute(
                "SELECT features FROM game_nnue_features WHERE game_id = 'bad'"
            ).fetchone()
            # Remove the trailer or set the first DEFLATE block type to reserved.
            damaged = blob[:-4] if problem == "truncated" else blob[:10] + b"\x07" + blob[11:]
            conn.execute("UPDATE game_nnue_features SET features = ? WHERE game_id = 'bad'", (damaged,))

    dataset = NNUESQLiteDataset([str(db)], config=_config())
    assert sorted(dataset.get_game_ids()) == ["first", "last"]
    selected = NNUESQLiteDataset([str(db)], config=_config(), only_games={"last"})
    assert selected.get_game_ids() == ["last"]
