"""End-to-end tests for Capability 22: Pool Builder, DB Consolidation, PER & Distributed Tournament.

Exercises real entrypoints and negative controls across:
1. ``scripts/consolidate_jsonl_databases.py`` (atomic SAVEPOINT per game, replay check of
   whole games rejecting corrupt JSON, missing/empty coords & missing moves, counts of the
   games left out, excluded_from_training filtering, schema column intersection).
2. ``scripts/build_canonical_training_pool_db.py`` (excluded_from_training exclusion,
   holdout_db != quarantine_db guard, URI-quoted paths with ``?``/``#``, transaction
   rollback + foreign_keys restoration in ``_attach_copy_detach``).
3. ``scripts/prioritized_replay.py`` (canonical ``GameReplayDB`` schema support,
   1-based player vs winner label parity for P1 & P2 & draws, out-of-range winner rejection,
   empty/invalid ``sample()`` guards, non-finite/bool/OOB ``update_priorities()`` rejection,
   atomic ``save()``/``load()``).
4. ``scripts/distributed_tournament.py`` (empty-node sharding, local-node staging/execution
   without SSH, remote mkdir failure fail-closed, skipping tournament execution when shard
   transfer fails, invalid config rejection).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

from app.db.replay_serialization import _serialize_move
from app.models import MoveType
from scripts import (
    build_canonical_training_pool_db,
    consolidate_jsonl_databases,
    distributed_tournament,
    prioritized_replay,
)
from tests.unit.coordination.test_canonical_replay_check import game


def _insert_whole_game(conn, game, game_id: str, *, first_number: int = 0, excluded: int = 0) -> None:
    _, moves, final = game
    conn.execute(
        "INSERT INTO games VALUES (?,'hex8',2,'2026-12-23T00:00:00Z','completed',?,?,?,?,'x')",
        (game_id, final.winner, len(moves), len(moves), excluded),
    )
    conn.executemany(
        "INSERT INTO game_moves VALUES (?, ?, ?, ?, ?, 'extra')",
        [
            (game_id, number, move.player, move.type.value, _serialize_move(move))
            for number, move in enumerate(moves, first_number)
        ],
    )


def _moves(db_path: Path, game_id: str) -> list:
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute(
            "SELECT move_number, player, move_json FROM game_moves WHERE game_id = ? ORDER BY move_number", (game_id,)
        ).fetchall()
    finally:
        conn.close()


CORRUPT = dict.fromkeys(("corrupt-empty-pos", "corrupt-json"), "unreadable_moves")


def _create_consolidate_source_db(db_path: Path, game) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            board_type TEXT NOT NULL,
            num_players INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            game_status TEXT NOT NULL,
            winner INTEGER,
            total_moves INTEGER NOT NULL,
            total_turns INTEGER NOT NULL,
            excluded_from_training INTEGER DEFAULT 0,
            extra_src_only_col TEXT
        );
        CREATE TABLE game_moves (
            game_id TEXT NOT NULL,
            move_number INTEGER NOT NULL,
            player INTEGER NOT NULL,
            move_type TEXT,
            move_json TEXT,
            extra_move_col TEXT,
            PRIMARY KEY (game_id, move_number)
        );
        """
    )
    # 1. Valid game
    _insert_whole_game(conn, game, "good-1")

    # 2. Corrupt game: a place_ring after some valid moves has to={} (must NOT half-insert!)
    _insert_whole_game(conn, game, "corrupt-empty-pos")
    number, move = next((n, m) for n, m in enumerate(game[1]) if n >= 4 and m.type == MoveType.PLACE_RING)
    conn.execute(
        "UPDATE game_moves SET move_json = ? WHERE game_id = 'corrupt-empty-pos' AND move_number = ?",
        (json.dumps({**json.loads(_serialize_move(move)), "to": {}}), number),
    )

    # 3. Corrupt game: malformed JSON on move 2 (must NOT silently pass!)
    _insert_whole_game(conn, game, "corrupt-json")
    conn.execute(
        "UPDATE game_moves SET move_json = '{broken json' WHERE game_id = 'corrupt-json' AND move_number = 2"
    )

    # 4. Excluded game (excluded_from_training=1)
    _insert_whole_game(conn, game, "excluded-1", excluded=1)

    conn.commit()
    conn.close()


def test_consolidate_jsonl_databases_atomic_validation_and_schema_intersection(
    tmp_path: Path,
    game,
) -> None:
    """consolidate_jsonl_databases never half-inserts corrupt games and filters excluded games."""
    src_db = tmp_path / "src_jsonl.db"
    dest_db = tmp_path / "canonical_hex8_2p.db"
    _create_consolidate_source_db(src_db, game)
    consolidate_jsonl_databases.ensure_canonical_schema(dest_db)

    existing: set[str] = set()
    stats = consolidate_jsonl_databases.merge_games(
        source_db=src_db,
        dest_db=dest_db,
        board_type="hex8",
        num_players=2,
        existing_ids=existing,
    )
    assert stats.games_merged == 1
    assert stats.games_left_out == CORRUPT
    assert existing == {"good-1"}

    conn = sqlite3.connect(str(dest_db))
    try:
        dest_games = [r[0] for r in conn.execute("SELECT game_id FROM games ORDER BY game_id").fetchall()]
        assert dest_games == ["good-1"]
        move_ids = {r[0] for r in conn.execute("SELECT DISTINCT game_id FROM game_moves").fetchall()}
        assert move_ids == {"good-1"}
    finally:
        conn.close()
    assert len(_moves(dest_db, "good-1")) == len(game[1])
    assert _moves(dest_db, "good-1") == _moves(src_db, "good-1")


def test_consolidate_jsonl_databases_tells_a_person_how_many_games_it_left_out(
    tmp_path: Path, game, monkeypatch, capsys, caplog,
) -> None:
    source_dir = tmp_path / "in"
    source_dir.mkdir()
    _create_consolidate_source_db(source_dir / "jsonl_aggregated.db", game)
    monkeypatch.setattr(sys, "argv", [
        "consolidate_jsonl_databases.py", "--config", "hex8_2p",
        "--source-dir", str(source_dir), "--dest-dir", str(tmp_path / "out"),
    ])
    for added in (1, 0):  # The second run has nothing to add, but the refused games are still counted
        caplog.clear()
        consolidate_jsonl_databases.main()
        printed = capsys.readouterr().out
        assert f"Total games added: {added}" in printed
        assert "Left out 2 games that fail the replay check" in printed
        assert "2 games fail the replay check (unreadable_moves 2)" in caplog.text


def test_consolidate_jsonl_databases_move_count_trigger_and_missing_required_col(
    tmp_path: Path,
    game,
) -> None:
    """Reject partial child counts, BEFORE INSERT RAISE(IGNORE), and missing required total_turns."""
    # Control 1: move 4 of good-1 is missing -> rejected & retryable
    src_missing_move = tmp_path / "c1_src.db"
    dest_c1 = tmp_path / "c1_dest.db"
    _create_consolidate_source_db(src_missing_move, game)
    consolidate_jsonl_databases.ensure_canonical_schema(dest_c1)
    c = sqlite3.connect(str(src_missing_move))
    move_4 = c.execute("SELECT * FROM game_moves WHERE game_id = 'good-1' AND move_number = 4").fetchone()
    c.execute("DELETE FROM game_moves WHERE game_id = 'good-1' AND move_number = 4")
    c.commit()
    c.close()

    existing_c1: set[str] = set()
    s1 = consolidate_jsonl_databases.merge_games(
        source_db=src_missing_move,
        dest_db=dest_c1,
        board_type="hex8",
        num_players=2,
        existing_ids=existing_c1,
    )
    assert s1.games_merged == 0
    assert s1.games_left_out == {"good-1": "incomplete", **CORRUPT}
    assert existing_c1 == set()
    d1 = sqlite3.connect(str(dest_c1))
    assert d1.execute("SELECT COUNT(*) FROM games").fetchone()[0] == 0
    assert d1.execute("SELECT COUNT(*) FROM game_moves").fetchone()[0] == 0
    d1.close()

    # Restore move 4 -> retry with same existing_c1 succeeds exactly once
    c = sqlite3.connect(str(src_missing_move))
    c.execute("INSERT INTO game_moves VALUES (?, ?, ?, ?, ?, ?)", move_4)
    c.commit()
    c.close()
    s1_retry = consolidate_jsonl_databases.merge_games(
        source_db=src_missing_move,
        dest_db=dest_c1,
        board_type="hex8",
        num_players=2,
        existing_ids=existing_c1,
    )
    assert s1_retry.games_merged == 1
    assert s1_retry.games_left_out == CORRUPT
    assert _moves(dest_c1, "good-1") == _moves(src_missing_move, "good-1")
    assert existing_c1 == {"good-1"}

    # Control 2: BEFORE INSERT trigger RAISE(IGNORE) on move 4 of good-1 + clean good-2 (1-based!)
    src_trig = tmp_path / "c2_src.db"
    dest_c2 = tmp_path / "c2_dest.db"
    _create_consolidate_source_db(src_trig, game)
    c = sqlite3.connect(str(src_trig))
    _insert_whole_game(c, game, "good-2", first_number=1)  # Legitimate 1-based sequence
    c.commit()
    c.close()

    consolidate_jsonl_databases.ensure_canonical_schema(dest_c2)
    d2 = sqlite3.connect(str(dest_c2))
    d2.execute(
        """
        CREATE TRIGGER ignore_good1_move4
        BEFORE INSERT ON game_moves
        WHEN NEW.game_id = 'good-1' AND NEW.move_number = 4
        BEGIN
            SELECT RAISE(IGNORE);
        END;
        """
    )
    d2.commit()
    d2.close()

    existing_c2: set[str] = set()
    s2 = consolidate_jsonl_databases.merge_games(
        source_db=src_trig,
        dest_db=dest_c2,
        board_type="hex8",
        num_players=2,
        existing_ids=existing_c2,
    )
    assert s2.games_merged == 1  # good-2 merged cleanly despite good-1 rollback
    assert s2.games_duplicate == 0
    assert s2.errors  # explicit error recorded for good-1
    assert existing_c2 == {"good-2"}
    d2 = sqlite3.connect(str(dest_c2))
    assert [r[0] for r in d2.execute("SELECT game_id FROM games").fetchall()] == ["good-2"]
    assert d2.execute("SELECT COUNT(*) FROM game_moves WHERE game_id = 'good-1'").fetchone()[0] == 0
    assert _moves(dest_c2, "good-2") == _moves(src_trig, "good-2")
    d2.execute("DROP TRIGGER ignore_good1_move4")
    d2.commit()
    d2.close()

    # Removing trigger makes good-1 eligible for retry; good-2 counted as true duplicate
    s2_retry = consolidate_jsonl_databases.merge_games(
        source_db=src_trig,
        dest_db=dest_c2,
        board_type="hex8",
        num_players=2,
        existing_ids=existing_c2,
    )
    assert s2_retry.games_merged == 1
    assert s2_retry.games_duplicate == 1
    assert existing_c2 == {"good-1", "good-2"}

    # Control 3: source lacking required total_turns must fail as schema error, NOT duplicate
    src_no_turns = tmp_path / "c3_src_no_turns.db"
    dest_c3 = tmp_path / "c3_dest.db"
    consolidate_jsonl_databases.ensure_canonical_schema(dest_c3)
    c3 = sqlite3.connect(str(src_no_turns))
    c3.executescript(
        """
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            board_type TEXT NOT NULL,
            num_players INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            game_status TEXT NOT NULL,
            winner INTEGER,
            total_moves INTEGER NOT NULL
        );
        CREATE TABLE game_moves (
            game_id TEXT NOT NULL,
            move_number INTEGER NOT NULL,
            player INTEGER NOT NULL,
            move_type TEXT,
            move_json TEXT,
            PRIMARY KEY (game_id, move_number)
        );
        """
    )
    # A whole game that passes the replay check, so that only the missing column can keep it out
    _, moves, final = game
    c3.execute(
        "INSERT INTO games VALUES ('good-1','hex8',2,'2026-12-23T00:00:00Z','completed',?,?)",
        (final.winner, len(moves)),
    )
    c3.executemany(
        "INSERT INTO game_moves VALUES ('good-1', ?, ?, ?, ?)",
        [(n, move.player, move.type.value, _serialize_move(move)) for n, move in enumerate(moves)],
    )
    c3.commit()
    c3.close()

    existing_c3: set[str] = set()
    s3 = consolidate_jsonl_databases.merge_games(
        source_db=src_no_turns,
        dest_db=dest_c3,
        board_type="hex8",
        num_players=2,
        existing_ids=existing_c3,
    )
    assert s3.games_merged == 0
    assert s3.games_duplicate == 0
    assert s3.games_left_out == {}
    assert s3.errors and any("total_turns" in e for e in s3.errors)
    assert _moves(dest_c3, "good-1") == []
    assert existing_c3 == set()

    # Compatible source retry succeeds cleanly; second compatible retry IS classified as duplicate
    src_compat = tmp_path / "c3_src_compat.db"
    _create_consolidate_source_db(src_compat, game)
    s3_ok = consolidate_jsonl_databases.merge_games(
        source_db=src_compat,
        dest_db=dest_c3,
        board_type="hex8",
        num_players=2,
        existing_ids=existing_c3,
    )
    assert s3_ok.games_merged == 1
    assert s3_ok.games_duplicate == 0
    assert existing_c3 == {"good-1"}

    # Fresh existing_ids set against destination still detects real DB duplicate cleanly
    s3_dup = consolidate_jsonl_databases.merge_games(
        source_db=src_compat,
        dest_db=dest_c3,
        board_type="hex8",
        num_players=2,
        existing_ids=set(),
    )
    assert s3_dup.games_merged == 0
    assert s3_dup.games_duplicate == 1


def test_build_canonical_training_pool_guards_and_uri_quoting(tmp_path: Path) -> None:
    """build_canonical_training_pool_db filters excluded games, guards holdout==quarantine, quotes URI paths."""
    special_dir = tmp_path / "pool#1?test"
    special_dir.mkdir(parents=True)
    src_db = special_dir / "source.db"
    conn = sqlite3.connect(str(src_db))
    conn.executescript(
        """
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            board_type TEXT,
            num_players INTEGER,
            game_status TEXT,
            source TEXT,
            excluded_from_training INTEGER DEFAULT 0
        );
        CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, PRIMARY KEY (game_id, move_number));
        CREATE TABLE game_initial_state (game_id TEXT PRIMARY KEY, initial_state_json TEXT);
        INSERT INTO games VALUES ('keep-1','square8',2,'completed','selfplay',0);
        INSERT INTO games VALUES ('drop-excl','square8',2,'completed','selfplay',1);
        INSERT INTO game_moves VALUES ('keep-1', 0);
        INSERT INTO game_initial_state VALUES ('keep-1', '{}');
        """
    )
    conn.commit()
    conn.close()

    assert build_canonical_training_pool_db._looks_like_game_replay_db(src_db) is True
    listed = build_canonical_training_pool_db._list_games(
        src_db, board_type="square8", num_players=2, require_completed=True
    )
    assert set(listed.keys()) == {"keep-1"}

    # Negative control: holdout_db == quarantine_db must fail closed
    out_db = tmp_path / "out.db"
    same_hq = tmp_path / "same_hq.db"
    with pytest.raises(SystemExit, match="--quarantine-db must be different from --holdout-db"):
        build_canonical_training_pool_db.build_pool(
            input_dbs=[src_db],
            output_db=out_db,
            holdout_db=same_hq,
            quarantine_db=same_hq,
            board_type="square8",
            num_players=2,
            require_completed=True,
            holdout_source_substrings=("tournament",),
            report_json=None,
            recheck_existing=False,
        )

    # _attach_copy_detach restores PRAGMA foreign_keys=ON and copies cleanly
    dest_db = tmp_path / "dest.db"
    dconn = sqlite3.connect(str(dest_db))
    dconn.executescript(
        """
        CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, game_status TEXT, source TEXT);
        CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, PRIMARY KEY (game_id, move_number));
        CREATE TABLE game_initial_state (game_id TEXT PRIMARY KEY, initial_state_json TEXT);
        """
    )
    dconn.commit()
    dconn.close()

    copied = build_canonical_training_pool_db._attach_copy_detach(
        dest_db=dest_db, src_db=src_db, game_ids=["keep-1"]
    )
    assert copied.get("games") == 1
    assert copied.get("game_moves") == 1


def test_prioritized_replay_canonical_schema_1based_winners_and_nan_guards(tmp_path: Path) -> None:
    """prioritized_replay reads GameReplayDB schema, labels P2 winners accurately, rejects NaN/empty sample."""
    db_path = tmp_path / "replay.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            board_type TEXT,
            num_players INTEGER,
            game_status TEXT,
            winner INTEGER,
            excluded_from_training INTEGER DEFAULT 0
        );
        CREATE TABLE game_moves (
            game_id TEXT,
            move_number INTEGER,
            player INTEGER,
            move_json TEXT,
            PRIMARY KEY (game_id, move_number)
        );
        INSERT INTO games VALUES ('p2-wins', 'square8', 2, 'completed', 2, 0);
        INSERT INTO game_moves VALUES ('p2-wins', 0, 1, '{"action_idx": 11}');
        INSERT INTO game_moves VALUES ('p2-wins', 1, 2, '{"action_idx": 22}');
        INSERT INTO games VALUES ('draw-game', 'square8', 2, 'completed', NULL, 0);
        INSERT INTO game_moves VALUES ('draw-game', 0, 1, '{"action_idx": 33}');
        INSERT INTO games VALUES ('bad-seat', 'square8', 2, 'completed', 3, 0);
        INSERT INTO game_moves VALUES ('bad-seat', 0, 1, '{"action_idx": 44}');
        INSERT INTO games VALUES ('excl-game', 'square8', 2, 'completed', 1, 1);
        INSERT INTO game_moves VALUES ('excl-game', 0, 1, '{"action_idx": 55}');
        """
    )
    conn.commit()
    conn.close()

    buf = prioritized_replay.build_buffer_from_database(db_path, board_type="square8", num_players=2)
    assert len(buf) == 3  # p2-wins (2 moves) + draw-game (1 move); bad-seat & excl-game excluded

    entries = [buf.tree.data[i] for i in range(len(buf))]
    by_key = {(e.game_id, e.move_idx): e.value_target for e in entries}
    assert by_key[("p2-wins", 0)] == 0.0  # P1 lost
    assert by_key[("p2-wins", 1)] == 1.0  # P2 won (was wrongly 0.0 before 1-based fix!)
    assert by_key[("draw-game", 0)] == 0.5

    # Empty buffer & non-positive batch_size fail closed
    empty_buf = prioritized_replay.PrioritizedReplayBuffer(capacity=8)
    with pytest.raises(ValueError, match="empty"):
        empty_buf.sample(2)
    with pytest.raises(ValueError, match="positive integer"):
        buf.sample(0)
    with pytest.raises(ValueError, match="positive integer"):
        buf.sample(True)

    # Sample + update_priorities rejects NaN/inf/bool/OOB without poisoning SumTree
    indices, experiences, weights = buf.sample(2)
    assert len(experiences) == 2 and np.all(np.isfinite(weights))
    before_total = float(buf.tree.total())
    with pytest.raises(ValueError, match="Non-finite"):
        buf.update_priorities([indices[0]], np.array([float("nan")]))
    with pytest.raises(ValueError, match="Boolean"):
        buf.update_priorities([indices[0]], [True])
    with pytest.raises(ValueError, match="leaf index"):
        buf.update_priorities([0], np.array([0.5]))
    assert buf.tree.total() == before_total

    # Atomic save + load round-trip
    out_pkl = tmp_path / "buf.pkl"
    buf.save(out_pkl)
    reloaded = prioritized_replay.PrioritizedReplayBuffer.load(out_pkl)
    assert len(reloaded) == 3


def test_distributed_tournament_guards_failed_transfers_and_local_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """distributed_tournament handles empty nodes, local staging, and skips nodes on transfer failure."""
    model_a = tmp_path / "m_a.pth"
    model_b = tmp_path / "m_b.pth"
    model_a.write_bytes(b"a")
    model_b.write_bytes(b"b")

    assert distributed_tournament.shard_models([model_a], [], "hex8_2p") == []

    # Invalid config fails cleanly inside run_node_tournament
    bad_shard = distributed_tournament.ModelShard(node_name="local", models=[model_a], config="badcfg")
    bad_res = distributed_tournament.run_node_tournament(
        {"name": "local", "local": True, "workers": 1}, bad_shard, ["random"], 2
    )
    assert bad_res.error is not None and "Invalid config" in bad_res.error

    # Local node transfer_shard copies without invoking ssh/rsync
    local_node = {"name": "local-test", "local": True, "workers": 1}
    remote_node = {"name": "remote-fail", "ssh_user": "u", "ssh_host": "127.0.0.1", "ringrift_path": "/tmp", "workers": 1}
    good_shard = distributed_tournament.ModelShard(node_name="local-test", models=[model_a], config="hex8_2p")
    assert distributed_tournament.transfer_shard(local_node, good_shard, dest_dir=str(tmp_path / "staged")) is True
    assert (tmp_path / "staged" / "hex8_2p" / "m_a.pth").exists()

    # run_distributed_tournament skips executing on remote_node when transfer_shard returns False
    executed_nodes: list[str] = []

    monkeypatch.setattr(distributed_tournament, "AI_SERVICE_ROOT", tmp_path)
    monkeypatch.setattr(distributed_tournament, "get_available_nodes", lambda: [local_node, remote_node])

    async def _fake_scan(_path: Path):
        return {"hex8_2p": [model_a, model_b]}

    monkeypatch.setattr(distributed_tournament, "scan_models", _fake_scan)
    monkeypatch.setattr(
        distributed_tournament,
        "transfer_shard",
        lambda node, shard: node["name"] == "local-test",
    )

    def _fake_run(node, shard, baselines, games_per_pairing):
        executed_nodes.append(node["name"])
        return distributed_tournament.NodeResult(
            node_name=node["name"],
            config=shard.config,
            games_played=2,
            results=[{"winner": "m_a"}],
            ratings={"m_a": 1200.0},
            duration_seconds=0.1,
        )

    monkeypatch.setattr(distributed_tournament, "run_node_tournament", _fake_run)
    monkeypatch.setattr(distributed_tournament, "aggregate_results", lambda nrs: {"m_a": 1200.0})

    ratings = asyncio.run(
        distributed_tournament.run_distributed_tournament(
            source_path=tmp_path,
            configs=["hex8_2p"],
            baselines=["random"],
            games_per_pairing=2,
        )
    )
    assert executed_nodes == ["local-test"]
    assert ratings == {"hex8_2p": {"m_a": 1200.0}}
    saved_json = json.loads((tmp_path / "results" / "distributed_tournament" / "hex8_2p_results.json").read_text())
    node_errors = {r["node"]: r["error"] for r in saved_json["node_results"]}
    assert node_errors["local-test"] is None
    assert "Shard transfer failed" in str(node_errors["remote-fail"])
