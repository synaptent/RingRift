import sqlite3

import pytest

from app.db.game_replay import GameReplayDB
from app.evaluation.search_pairs import legal
from app.game_engine import GameEngine
from app.training.initial_state import create_initial_state
from scripts.audit_closed_replays import audit, digest


def test_readonly_never_creates_or_migrates(tmp_path):
    path = tmp_path / "absent.db"
    with pytest.raises(FileNotFoundError):
        GameReplayDB(str(path), read_only_snapshot=True)
    assert not path.exists()
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE legacy(a)")
    original = digest(path)
    with GameReplayDB(str(path), read_only_snapshot=True) as db, db._get_conn() as conn:
        assert conn.execute("SELECT name FROM sqlite_master").fetchone()[0] == "legacy"
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO legacy VALUES(1)")
    assert digest(path) == original


def test_audit_preserves_denominator_and_refuses_missing_start(tmp_path):
    path = tmp_path / "experimental_closed.db"
    with GameReplayDB(str(path), journal_mode="DELETE") as db:
        initial = create_initial_state()
        after = initial
        moves = []
        for _ in range(5):
            moves.append(legal(after)[0])
            after = GameEngine.apply_move(after, moves[-1])
        for gid in ("a", "b"):
            db.store_game(gid, initial, after, moves)
        with db._get_conn() as conn:
            conn.execute("DELETE FROM game_initial_state WHERE game_id='a'")
            conn.execute("UPDATE games SET total_moves=7 WHERE game_id='b'")
    with GameReplayDB(str(path), read_only_snapshot=True) as inspected:
        assert len(inspected.get_moves("b")) == 5
    before = digest(path)
    result = audit(path)
    assert digest(path) == result["sha256"] == before
    assert result["games"] == 2 and not result["clean"]
    assert result["records"][0]["issues"] == ["missing_initial"]
    assert "move_count" in result["records"][1]["issues"]
    assert result["eligible_for_training"] is False


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_dont_ignore_pending_writes(tmp_path, suffix):
    path = tmp_path / "experimental_open.db"
    path.write_bytes(b"fixture")
    (tmp_path / (path.name + suffix)).write_bytes(b"pending")
    with pytest.raises(ValueError, match="closed"):
        GameReplayDB(str(path), read_only_snapshot=True)
    with pytest.raises(ValueError, match="closed"):
        audit(path)


@pytest.mark.parametrize("change_cursor", [False, True])
def test_audit_checks_hidden_fields_with_and_without_an_ordered_hash_mismatch(
    tmp_path, monkeypatch, change_cursor
):
    from types import SimpleNamespace

    from app.db.replay_serialization import _compute_state_hash, _serialize_state

    # This test isolates the Python comparison. A full cross-language comparison
    # cannot detect corruption in a snapshot ignored by both replay engines.
    monkeypatch.setattr(
        "scripts.audit_closed_replays.check_game_parity",
        lambda *_a, **_kw: SimpleNamespace(
            structure="good", mismatch_kinds=[], diverged_at=None
        ),
    )
    path = tmp_path / "experimental_snapshot.db"
    initial = create_initial_state()
    state = initial
    moves = []
    for _ in range(5):
        moves.append(legal(state)[0])
        state = GameEngine.apply_move(state, moves[-1], trace_mode=True)
    damaged = state.model_copy(deep=True)
    damaged.lps_consecutive_exclusive_rounds += 2
    if change_cursor:
        damaged.must_move_from_stack_key = "impossible"
    damaged.players[0].id = "unrelated"
    damaged.move_history[0] = moves[0].model_copy(update={"player": 2})
    assert (_compute_state_hash(damaged) != _compute_state_hash(state)) is change_cursor
    with GameReplayDB(str(path), journal_mode="DELETE") as db:
        db.store_game("sample", initial, state, moves)
        with db._get_conn() as conn:
            cursor = conn.execute(
                "UPDATE game_state_snapshots SET state_json=?, compressed=0 "
                "WHERE game_id='sample' AND move_number=4",
                (_serialize_state(damaged),),
            )
            assert cursor.rowcount == 1
            conn.commit()
    before = digest(path)
    row = audit(path)["records"][0]
    assert ("snapshot_hash" in row["issues"]) is change_cursor
    assert ("snapshot_cursor" in row["issues"]) is change_cursor
    assert {
        "snapshot_history",
        "snapshot_lps",
        "snapshot_players",
    } <= set(row["issues"])
    assert row["first_issue_ply"] == 1
    assert digest(path) == before


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_audit_rejects_symlink_with_pending_symlink_sidecar(tmp_path, suffix):
    target_dir = tmp_path / "target"
    link_dir = tmp_path / "link"
    target_dir.mkdir()
    link_dir.mkdir()

    real_db = target_dir / "real.db"
    with GameReplayDB(str(real_db), journal_mode="DELETE"):
        pass
    alias = link_dir / "alias.db"
    alias.symlink_to(real_db)
    (link_dir / f"{alias.name}{suffix}").write_bytes(b"pending-writes")

    with pytest.raises(ValueError, match="pending writes"):
        audit(alias)


def test_audit_classifies_corrupt_compressed_snapshot_as_snapshot_unreadable(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "scripts.audit_closed_replays.check_game_parity",
        lambda *_a, **_kw: SimpleNamespace(
            structure="good", mismatch_kinds=[], diverged_at=None
        ),
    )
    path = tmp_path / "experimental_corrupt_zlib.db"
    initial = create_initial_state()
    state = initial
    moves = []
    for _ in range(5):
        moves.append(legal(state)[0])
        state = GameEngine.apply_move(state, moves[-1], trace_mode=True)
    # Valid gzip header followed by invalid deflate block triggers zlib.error on decompress.
    corrupt_gzip = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\x05\xff\xff\xff\xff\xff"
    with GameReplayDB(str(path), journal_mode="DELETE") as db:
        db.store_game("sample", initial, state, moves)
        with db._get_conn() as conn:
            cursor = conn.execute(
                "UPDATE game_state_snapshots SET state_json=?, compressed=1 "
                "WHERE game_id='sample' AND move_number=4",
                (corrupt_gzip,),
            )
            assert cursor.rowcount == 1
            conn.commit()

    row = audit(path)["records"][0]
    assert "snapshot_unreadable" in row["issues"]
    assert "python_replay" not in row["issues"]


def test_audit_raises_value_error_when_schema_version_missing(tmp_path):
    path = tmp_path / "experimental_missing_version.db"
    with GameReplayDB(str(path), journal_mode="DELETE") as db, db._get_conn() as conn:
        conn.execute("DELETE FROM schema_metadata WHERE key='schema_version'")
        conn.commit()

    with pytest.raises(ValueError, match="schema_version"):
        audit(path)
