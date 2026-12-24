"""Tests for RingRift PR #542 v9: content_sha256 recording and merge resolution."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import pytest

from app.tournament.unified_elo_db import EloDatabase
from app.training.elo_service import EloBackendType, EloService
from scripts import elo_db_sync

BEST = "ringrift_best_square8_2p"


def _svc(db_path: Path) -> EloService:
    return EloService(db_path=db_path, enforce_single_writer=False, use_raft=False)


def _all_ratings_rows(db_path: Path) -> list[tuple]:
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT * FROM elo_ratings ORDER BY participant_id, board_type, num_players"
        ).fetchall()


def _rating_summary(db_path: Path) -> dict[str, tuple[float, int, int, int, int]]:
    with sqlite3.connect(db_path) as conn:
        return {
            row[0]: (round(row[1], 8), row[2], row[3], row[4], row[5])
            for row in conn.execute(
                "SELECT participant_id, rating, games_played, wins, losses, draws FROM elo_ratings"
            ).fetchall()
        }


def _match_metadata_rows(db_path: Path) -> list[tuple[str, str | None]]:
    with sqlite3.connect(db_path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(match_history)").fetchall()}
        id_col = "id" if "id" in cols else "game_id"
        return conn.execute(f"SELECT {id_col}, metadata FROM match_history ORDER BY rowid").fetchall()


def _promote(svc: EloService, folder: Path, name: str, data: bytes | None = None) -> Path:
    src = folder / f"{name}.pth"
    if data is not None or not src.exists():
        src.write_bytes(data if data is not None else name.encode() * 1000)
    svc.register_model(name, "square8", 2, model_path=str(src))
    best = folder / f"{BEST}.pth"
    svc.handle_model_promotion(str(src), str(best), name, BEST, "square8", 2)
    best.write_bytes(src.read_bytes())
    svc.register_model(BEST, "square8", 2, model_path=str(best))
    return src


@pytest.fixture(autouse=True)
def _stub_player_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(EloService, "_validate_model_player_count", lambda *a, **k: (True, 2))


def test_late_matches_from_old_best_rate_v13_not_v14(tmp_path: Path) -> None:
    """Late matches by best=v13 merged after v14 promotion go to v13 and leave v14 and best untouched."""
    coord_dir = tmp_path / "coord"
    worker_dir = tmp_path / "worker"
    ref_dir = tmp_path / "ref"
    for d in (coord_dir, worker_dir, ref_dir):
        d.mkdir()

    coord = _svc(coord_dir / "elo.db")
    worker = _svc(worker_dir / "elo.db")
    ref = _svc(ref_dir / "elo.db")

    for svc, d in ((coord, coord_dir), (ref, ref_dir)):
        _promote(svc, d, "v13")
        for _ in range(3):
            svc.record_match("v13", "opp13", "v13", "square8", 2)
        _promote(svc, d, "v14")
        for _ in range(4):
            svc.record_match("v14", "opp14", "v14", "square8", 2)

    # Worker still has v13 promoted as BEST and records matches (even with timestamps after coord's promotion).
    _promote(worker, worker_dir, "v13")
    caller_meta = {"source": "worker_eval"}
    worker.record_match(BEST, "late_opp", BEST, "square8", 2, metadata=caller_meta)
    worker.record_match(BEST, "late_opp", "late_opp", "square8", 2)
    assert caller_meta == {"source": "worker_eval"}  # caller dict not mutated

    # Reference applies those exact two matches directly to v13.
    ref.record_match("v13", "late_opp", "v13", "square8", 2)
    ref.record_match("v13", "late_opp", "late_opp", "square8", 2)

    before_coord = _rating_summary(coord_dir / "elo.db")
    merged = elo_db_sync.merge_matches_into_db(
        coord_dir / "elo.db", elo_db_sync.get_new_matches(worker_dir / "elo.db", 0)
    )
    assert merged == 2

    after_coord = _rating_summary(coord_dir / "elo.db")
    after_ref = _rating_summary(ref_dir / "elo.db")
    assert after_coord["v13"] == after_ref["v13"]
    assert after_coord["late_opp"] == after_ref["late_opp"]
    assert after_coord["v14"] == before_coord["v14"]
    assert after_coord[BEST] == before_coord[BEST]


def test_promotion_cycle_v13_v14_v13_routes_every_period_correctly(tmp_path: Path) -> None:
    """When best holds v13, then v14, then v13 again, matches from each period go to the right model."""
    coord_dir, w1_dir, w2_dir, w3_dir, ref_dir = [tmp_path / n for n in ("c", "w1", "w2", "w3", "r")]
    for d in (coord_dir, w1_dir, w2_dir, w3_dir, ref_dir):
        d.mkdir()

    coord, ref = _svc(coord_dir / "elo.db"), _svc(ref_dir / "elo.db")
    for svc, d in ((coord, coord_dir), (ref, ref_dir)):
        _promote(svc, d, "v13")
        _promote(svc, d, "v14")
        _promote(svc, d, "v13")  # rolled back to v13

    w1, w2, w3 = _svc(w1_dir / "elo.db"), _svc(w2_dir / "elo.db"), _svc(w3_dir / "elo.db")
    _promote(w1, w1_dir, "v13")
    w1.record_match(BEST, "opp_a", BEST, "square8", 2)

    _promote(w2, w2_dir, "v14")
    w2.record_match(BEST, "opp_b", BEST, "square8", 2)

    _promote(w3, w3_dir, "v13")
    w3.record_match(BEST, "opp_c", "opp_c", "square8", 2)

    ref.record_match("v13", "opp_a", "v13", "square8", 2)
    ref.record_match("v14", "opp_b", "v14", "square8", 2)
    ref.record_match("v13", "opp_c", "opp_c", "square8", 2)

    # Merge out of order: v14 period, then period 1 v13, then period 3 v13.
    for w_dir in (w2_dir, w1_dir, w3_dir):
        assert elo_db_sync.merge_matches_into_db(
            coord_dir / "elo.db", elo_db_sync.get_new_matches(w_dir / "elo.db", 0)
        ) == 1

    got = _rating_summary(coord_dir / "elo.db")
    exp = _rating_summary(ref_dir / "elo.db")
    for key in ("v13", "v14", "opp_a", "opp_b", "opp_c"):
        assert got[key] == exp[key]


def test_v14_vs_old_best_v13_rates_as_two_distinct_models_not_self_play(tmp_path: Path) -> None:
    """v14 vs best=v13 merged after v14's promotion rates v14 against v13 (not v14 vs v14)."""
    coord_dir, worker_dir, ref_dir = tmp_path / "coord", tmp_path / "worker", tmp_path / "ref"
    for d in (coord_dir, worker_dir, ref_dir):
        d.mkdir()

    coord, worker, ref = _svc(coord_dir / "elo.db"), _svc(worker_dir / "elo.db"), _svc(ref_dir / "elo.db")
    for svc, d in ((coord, coord_dir), (ref, ref_dir)):
        _promote(svc, d, "v13")
        _promote(svc, d, "v14")

    # Worker has best=v13 and candidate v14, and runs gauntlet v14 vs best.
    _promote(worker, worker_dir, "v13")
    v14_w = worker_dir / "v14.pth"
    v14_w.write_bytes(b"v14" * 1000)
    worker.register_model("v14", "square8", 2, model_path=str(v14_w))
    worker.record_match("v14", BEST, "v14", "square8", 2)

    ref.record_match("v14", "v13", "v14", "square8", 2)

    assert elo_db_sync.merge_matches_into_db(
        coord_dir / "elo.db", elo_db_sync.get_new_matches(worker_dir / "elo.db", 0)
    ) == 1

    got, exp = _rating_summary(coord_dir / "elo.db"), _rating_summary(ref_dir / "elo.db")
    assert got["v14"] == exp["v14"]
    assert got["v13"] == exp["v13"]
    assert got["v14"][0] > 1500.0
    assert got["v13"][0] < 1500.0


def test_same_model_via_hash_keeps_self_play_conservation(tmp_path: Path) -> None:
    """v13 vs best=v13 merged after v14 promotion keeps self-play Elo conservation on v13 only."""
    coord_dir, worker_dir = tmp_path / "coord", tmp_path / "worker"
    coord_dir.mkdir()
    worker_dir.mkdir()

    coord, worker = _svc(coord_dir / "elo.db"), _svc(worker_dir / "elo.db")
    _promote(coord, coord_dir, "v13")
    coord.record_match("v13", "seed", "v13", "square8", 2)
    _promote(coord, coord_dir, "v14")
    before_v13 = _rating_summary(coord_dir / "elo.db")["v13"]
    before_v14 = _rating_summary(coord_dir / "elo.db")["v14"]
    before_best = _rating_summary(coord_dir / "elo.db")[BEST]

    _promote(worker, worker_dir, "v13")
    worker.record_match("v13", BEST, "v13", "square8", 2)

    assert elo_db_sync.merge_matches_into_db(
        coord_dir / "elo.db", elo_db_sync.get_new_matches(worker_dir / "elo.db", 0)
    ) == 1
    after = _rating_summary(coord_dir / "elo.db")
    assert after["v13"][0] == pytest.approx(before_v13[0], abs=1e-6)
    assert after["v13"][1] == before_v13[1] + 2
    assert after["v14"] == before_v14
    assert after[BEST] == before_best


def test_hashless_match_for_linked_or_reused_name_is_saved_marked_and_leaves_ratings_untouched(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Hashless matches (e.g. written by main) for linked or multi-content names are marked elo_unrated with zero rating changes."""
    coord_dir = tmp_path / "coord"
    coord_dir.mkdir()
    coord = _svc(coord_dir / "elo.db")
    _promote(coord, coord_dir, "v13")
    _promote(coord, coord_dir, "v14")
    before_rows = _all_ratings_rows(coord_dir / "elo.db")

    # Hashless match from an older node where BEST or v14 has no content_sha256 metadata.
    legacy_match = {
        "id": "legacy-best-1",
        "participant_ids": json.dumps([BEST, "brand_new_opp"]),
        "winner_id": BEST,
        "board_type": "square8",
        "num_players": 2,
        "timestamp": "2026-12-24T00:00:00+00:00",
        "metadata": None,
    }
    with caplog.at_level(logging.INFO, logger="scripts.elo_db_sync"):
        assert elo_db_sync.merge_matches_into_db(coord_dir / "elo.db", [legacy_match]) == 1

    assert _all_ratings_rows(coord_dir / "elo.db") == before_rows  # no row modified or added!
    saved_meta = dict(_match_metadata_rows(coord_dir / "elo.db"))["legacy-best-1"]
    assert saved_meta is not None
    parsed = json.loads(saved_meta)
    assert "elo_unrated" in parsed and BEST in parsed["elo_unrated"]
    assert any("1 left unrated" in rec.message for rec in caplog.records)

    # Also test a reused file with ALL links deleted: file held >1 content => still unrated without hash!
    with sqlite3.connect(coord_dir / "elo.db") as conn:
        conn.execute("DELETE FROM participant_aliases")
    legacy_match2 = {
        "id": "legacy-reused-no-links",
        "participant_ids": json.dumps([BEST, "another_new_opp"]),
        "winner_id": BEST,
        "board_type": "square8",
        "num_players": 2,
        "timestamp": "2026-12-24T00:01:00+00:00",
    }
    assert elo_db_sync.merge_matches_into_db(coord_dir / "elo.db", [legacy_match2]) == 1
    assert _all_ratings_rows(coord_dir / "elo.db") == before_rows
    parsed2 = json.loads(dict(_match_metadata_rows(coord_dir / "elo.db"))["legacy-reused-no-links"])
    assert "elo_unrated" in parsed2 and BEST in parsed2["elo_unrated"]


def test_pinned_baseline_and_names_without_files_rate_as_main(tmp_path: Path) -> None:
    """Matches against pinned baselines or between names without files rate identically to EloService/main."""
    coord_db, worker_db, ref_db = tmp_path / "coord.db", tmp_path / "worker.db", tmp_path / "ref.db"
    coord, worker, ref = _svc(coord_db), _svc(worker_db), _svc(ref_db)

    for svc in (worker, ref):
        svc.record_match("plain_a", "random", "plain_a", "square8", 2)
        svc.record_match("plain_a", "plain_b", "plain_b", "square8", 2)
        svc.record_match("plain_b", "heuristic", None, "square8", 2)

    assert elo_db_sync.merge_matches_into_db(coord_db, elo_db_sync.get_new_matches(worker_db, 0)) == 3
    assert _rating_summary(coord_db) == _rating_summary(ref_db)
    assert _rating_summary(coord_db)["random"][0] == pytest.approx(400.0)
    assert coord.get_rating("plain_a", "square8", 2).games_played == 2


def test_one_unknown_player_in_three_player_match_rates_nobody(tmp_path: Path) -> None:
    """All-or-nothing for 3-player matches: one unknown player leaves every elo_ratings row unchanged."""
    coord_dir = tmp_path / "coord"
    coord_dir.mkdir()
    coord = _svc(coord_dir / "elo.db")
    _promote(coord, coord_dir, "v13")
    _promote(coord, coord_dir, "v14")
    before_rows = _all_ratings_rows(coord_dir / "elo.db")

    three_player = {
        "game_id": "mp-3p-unknown",
        "participant_ids": json.dumps(["known_p1", "known_p2", BEST]),
        "participant_a": "known_p1",
        "participant_b": "known_p2",
        "rankings": json.dumps([0, 1, 2]),
        "winner": "known_p1",
        "board_type": "square8",
        "num_players": 3,
        "timestamp": 1700000000.0,
        "metadata": None,
    }
    assert elo_db_sync.merge_matches_into_db(coord_dir / "elo.db", [three_player]) == 1
    assert _all_ratings_rows(coord_dir / "elo.db") == before_rows
    meta = json.loads(dict(_match_metadata_rows(coord_dir / "elo.db"))["mp-3p-unknown"])
    assert "elo_unrated" in meta and BEST in meta["elo_unrated"]


def test_unknown_model_hash_saved_and_marked_while_unseen_name_goes_by_name(tmp_path: Path) -> None:
    """When a known/linked name carries an unknown hash, save & mark; when the name has no known content or link here, rate by name."""
    coord_dir = tmp_path / "coord"
    coord_dir.mkdir()
    coord = _svc(coord_dir / "elo.db")
    _promote(coord, coord_dir, "v14")
    before_rows = _all_ratings_rows(coord_dir / "elo.db")

    unknown_best_match = {
        "id": "unknown-hash-best",
        "participant_ids": json.dumps([BEST, "opp_u"]),
        "winner_id": BEST,
        "board_type": "square8",
        "num_players": 2,
        "timestamp": "2026-12-24T01:00:00+00:00",
        "metadata": json.dumps({"content_sha256": {BEST: "deadbeef" * 8}}),
    }
    assert elo_db_sync.merge_matches_into_db(coord_dir / "elo.db", [unknown_best_match]) == 1
    assert _all_ratings_rows(coord_dir / "elo.db") == before_rows
    meta = json.loads(dict(_match_metadata_rows(coord_dir / "elo.db"))["unknown-hash-best"])
    assert "elo_unrated" in meta and BEST in meta["elo_unrated"]

    # Control: brand-new unlinked name with no known contents in coord goes by name, as main does.
    fresh_match = {
        "id": "fresh-candidate-1",
        "participant_ids": json.dumps(["candidate_new", "opp_f"]),
        "winner_id": "candidate_new",
        "board_type": "square8",
        "num_players": 2,
        "timestamp": "2026-12-24T01:01:00+00:00",
        "metadata": json.dumps({"content_sha256": {"candidate_new": "cafebabe" * 8}}),
    }
    assert elo_db_sync.merge_matches_into_db(coord_dir / "elo.db", [fresh_match]) == 1
    assert _rating_summary(coord_dir / "elo.db")["candidate_new"][1] == 1
    assert "elo_unrated" not in json.loads(dict(_match_metadata_rows(coord_dir / "elo.db"))["fresh-candidate-1"])


def test_merging_same_matches_again_changes_nothing(tmp_path: Path) -> None:
    """Re-merging already-merged rated and unrated matches returns 0 and leaves DB unchanged."""
    coord_dir, worker_dir = tmp_path / "coord", tmp_path / "worker"
    coord_dir.mkdir()
    worker_dir.mkdir()
    coord, worker = _svc(coord_dir / "elo.db"), _svc(worker_dir / "elo.db")
    _promote(coord, coord_dir, "v14")
    _promote(worker, worker_dir, "v14")
    worker.record_match(BEST, "opp_r", BEST, "square8", 2)

    batch = [
        *elo_db_sync.get_new_matches(worker_dir / "elo.db", 0),
        {
            "id": "unrated-dup",
            "participant_ids": json.dumps([BEST, "opp_u"]),
            "winner_id": BEST,
            "board_type": "square8",
            "num_players": 2,
            "timestamp": "2026-12-24T02:00:00+00:00",
            "metadata": None,
        },
    ]
    assert elo_db_sync.merge_matches_into_db(coord_dir / "elo.db", batch) == 2
    ratings_once = _all_ratings_rows(coord_dir / "elo.db")
    matches_once = _match_metadata_rows(coord_dir / "elo.db")

    assert elo_db_sync.merge_matches_into_db(coord_dir / "elo.db", batch) == 0
    assert _all_ratings_rows(coord_dir / "elo.db") == ratings_once
    assert _match_metadata_rows(coord_dir / "elo.db") == matches_once


def test_unusual_metadata_values_save_cleanly_in_recording_and_merging(tmp_path: Path) -> None:
    """Missing, non-JSON, list, number, and string metadata all save cleanly for recording (SQLite, Raft, EloDatabase) and merging."""
    # 1. Recording via EloService (SQLite path) with both known-hash and unknown-hash players.
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    svc = _svc(rec_dir / "elo.db")
    _promote(svc, rec_dir, "v13")
    for idx, meta in enumerate([None, "{not json", [1, 2], 42, "plain-string"]):
        svc.record_match("plain_a", f"plain_b_{idx}", "plain_a", "square8", 2, metadata=meta)
        svc.record_match("v13", f"opp_{idx}", "v13", "square8", 2, metadata=meta)

    saved = _match_metadata_rows(rec_dir / "elo.db")
    assert len(saved) == 10
    # Every v13 match recorded v13's real content_sha256 without crashing.
    v13_sha = svc._compute_model_hash(str(rec_dir / "v13.pth"))
    for _, raw_meta in saved[1::2]:
        parsed = json.loads(raw_meta)
        assert parsed["content_sha256"] == {"v13": v13_sha}

    # 2. Recording via EloService Raft path also attaches content_sha256 without mutating caller dict.
    raft_dir = tmp_path / "raft"
    raft_dir.mkdir()
    raft_svc = _svc(raft_dir / "elo.db")
    _promote(raft_svc, raft_dir, "v13")
    raft_svc._backend = EloBackendType.RAFT
    raft_svc._record_match_raft = lambda **kw: (
        {kw["participant_a"]: 1500.0, kw["participant_b"]: 1500.0},
        {kw["participant_a"]: 1516.0, kw["participant_b"]: 1484.0},
        {kw["participant_a"]: 16.0, kw["participant_b"]: -16.0},
    )
    raft_caller_meta = {"tag": "raft"}
    raft_svc.record_match("v13", "raft_opp", "v13", "square8", 2, metadata=raft_caller_meta)
    assert raft_caller_meta == {"tag": "raft"}
    raft_meta = json.loads(_match_metadata_rows(raft_dir / "elo.db")[0][1])
    assert raft_meta["tag"] == "raft"
    assert raft_meta["content_sha256"] == {"v13": v13_sha}

    # 3. Recording via EloDatabase.record_match_and_update on a shared DB attaches content_sha256.
    edb = EloDatabase(rec_dir / "elo.db")
    try:
        edb_meta_in = {"from": "edb"}
        edb.record_match_and_update(["v13", "edb_opp"], [0, 1], "square8", 2, "t", metadata=edb_meta_in, game_id="edb-1")
        assert edb_meta_in == {"from": "edb"}
    finally:
        edb.close()
    edb_saved = json.loads(dict(_match_metadata_rows(rec_dir / "elo.db"))["edb-1"])
    assert edb_saved["from"] == "edb"
    assert edb_saved["content_sha256"] == {"v13": v13_sha}

    # 4. Merging unusual metadata (missing, non-JSON, list, number, string) for BOTH rated and unrated matches.
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    target = _svc(target_dir / "elo.db")
    _promote(target, target_dir, "v14")
    before_unrated_check = _all_ratings_rows(target_dir / "elo.db")

    unrated_inputs = [
        ("u-none", None),
        ("u-badjson", "{not json"),
        ("u-list", "[1, 2]"),
        ("u-num", "42"),
        ("u-str", '"hello"'),
        ("u-rawlist", [1, 2]),
        ("u-rawnum", 99),
    ]
    unrated_batch = [
        {
            "id": mid,
            "participant_ids": json.dumps([BEST, f"u_opp_{mid}"]),
            "winner_id": BEST,
            "board_type": "square8",
            "num_players": 2,
            "timestamp": f"2026-12-24T03:00:0{i}+00:00",
            "metadata": raw,
        }
        for i, (mid, raw) in enumerate(unrated_inputs)
    ]
    assert elo_db_sync.merge_matches_into_db(target_dir / "elo.db", unrated_batch) == len(unrated_batch)
    assert _all_ratings_rows(target_dir / "elo.db") == before_unrated_check

    saved_target = dict(_match_metadata_rows(target_dir / "elo.db"))
    for mid, raw in unrated_inputs:
        parsed = json.loads(saved_target[mid])
        assert "elo_unrated" in parsed and BEST in parsed["elo_unrated"]
        if raw is None:
            assert "unreadable_metadata" not in parsed
        elif isinstance(raw, str):
            assert parsed["unreadable_metadata"] == raw
        else:
            assert parsed["unreadable_metadata"] == json.dumps(raw)

    # Also merge unusual metadata for plain unlinked names -> saved AND rated!
    rated_batch = [
        {
            "id": f"r-{i}",
            "participant_ids": json.dumps(["plain_x", "plain_y"]),
            "winner_id": "plain_x",
            "board_type": "square8",
            "num_players": 2,
            "timestamp": f"2026-12-24T04:00:0{i}+00:00",
            "metadata": raw,
        }
        for i, raw in enumerate([None, "{not json", "[1, 2]", "42", '"hello"'])
    ]
    assert elo_db_sync.merge_matches_into_db(target_dir / "elo.db", rated_batch) == 5
    assert _rating_summary(target_dir / "elo.db")["plain_x"][1] == 5

    # Incoming remote elo_unrated mark is dropped when this DB CAN resolve the hash.
    v14_sha = target._compute_model_hash(str(target_dir / "v14.pth"))
    remote_marked = {
        "id": "remote-marked-now-known",
        "participant_ids": json.dumps([BEST, "opp_remote"]),
        "winner_id": BEST,
        "board_type": "square8",
        "num_players": 2,
        "timestamp": "2026-12-24T05:00:00+00:00",
        "metadata": json.dumps({
            "elo_unrated": "unknown on sender",
            "content_sha256": {BEST: v14_sha},
            "keep": True,
        }),
    }
    assert elo_db_sync.merge_matches_into_db(target_dir / "elo.db", [remote_marked]) == 1
    saved_remote = json.loads(dict(_match_metadata_rows(target_dir / "elo.db"))["remote-marked-now-known"])
    assert "elo_unrated" not in saved_remote
    assert saved_remote["keep"] is True
    assert _rating_summary(target_dir / "elo.db")["v14"][1] == 1


def test_several_unlinked_names_with_same_hash_pick_deterministic_winner(tmp_path: Path) -> None:
    """Multiple unlinked names holding the same hash pick the same deterministic winner regardless of row order, including equal created_at."""
    from app.training.elo_aliases import find_participant_by_hash

    sha = "a" * 64
    chosen = []
    for order in (
        [("model_z", 100.0), ("model_a", 100.0), ("model_m", 100.0)],
        [("model_m", 100.0), ("model_z", 100.0), ("model_a", 100.0)],
        [("model_a", 100.0), ("model_m", 100.0), ("model_z", 100.0)],
    ):
        db_path = tmp_path / f"tie_{len(chosen)}.db"
        svc = _svc(db_path)
        with svc._transaction() as conn:
            conn.execute(
                "INSERT INTO model_identities (model_path, content_sha256, file_size, last_verified_at) "
                "VALUES ('/models/shared.pth', ?, 100, 1.0)",
                (sha,),
            )
            for pid, ts in order:
                conn.execute(
                    "INSERT INTO participants (participant_id, model_path, created_at) VALUES (?, '/models/shared.pth', ?)",
                    (pid, ts),
                )
        found = svc._find_participant_by_hash(sha)
        assert found == "model_a"
        with sqlite3.connect(db_path) as conn:
            assert find_participant_by_hash(conn, sha) == "model_a"

        # Merge a match from another name carrying sha -> always rates model_a!
        match = {
            "id": f"m-{len(chosen)}",
            "participant_ids": json.dumps(["remote_alias", "opp"]),
            "winner_id": "remote_alias",
            "board_type": "square8",
            "num_players": 2,
            "timestamp": "2026-12-24T06:00:00+00:00",
            "metadata": json.dumps({"content_sha256": {"remote_alias": sha}}),
        }
        assert elo_db_sync.merge_matches_into_db(db_path, [match]) == 1
        summary = _rating_summary(db_path)
        assert "model_a" in summary and summary["model_a"][1] == 1
        assert "model_m" not in summary and "model_z" not in summary
        chosen.append(found)

    assert chosen == ["model_a", "model_a", "model_a"]


def test_binary_metadata_does_not_stop_a_merge(tmp_path: Path) -> None:
    """SQLite can hold bytes in a text column. One such row must not undo the whole batch."""
    source, target = tmp_path / "source.db", tmp_path / "target.db"
    node = EloService(db_path=source, enforce_single_writer=False, use_raft=False)
    EloService(db_path=target, enforce_single_writer=False, use_raft=False)
    for _ in range(2):
        node.record_match("a", "b", "a", "square8", 2)
    matches = elo_db_sync.get_new_matches(source, 0)
    matches[0]["metadata"] = b"\x00\xff"

    assert elo_db_sync.merge_matches_into_db(target, matches) == 2
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT games_played FROM elo_ratings WHERE participant_id = 'a'").fetchone() == (2,)


# =========================================================================
# Version 10 (Rule 6): Refresh stale on-disk model files before rating
# =========================================================================


def test_copy2_replaced_file_without_registration_credits_new_model_and_local_rating(tmp_path: Path) -> None:
    """Worker's file replaced via shutil.copy2 without registration credits the new model locally and on merge."""
    import os
    import shutil

    recv_dir, work_dir = tmp_path / "recv", tmp_path / "work"
    recv_dir.mkdir()
    work_dir.mkdir()
    recv = _svc(recv_dir / "recv.db")
    work = _svc(work_dir / "work.db")

    _promote(recv, recv_dir, "v13")
    _promote(recv, recv_dir, "v14")

    _promote(work, work_dir, "v13")
    v14_work = work_dir / "v14.pth"
    v14_work.write_bytes(b"v14" * 1000)
    work.register_model("v14", "square8", 2, model_path=str(v14_work))
    # Set an old mtime on v14_work so copy2 preserves an older mtime (only ctime advances).
    os.utime(v14_work, (1_600_000_000, 1_600_000_000))

    best_work = work_dir / f"{BEST}.pth"
    shutil.copy2(v14_work, best_work)

    work_v13_before = _rating_summary(work_dir / "work.db")["v13"]
    work_v14_before = _rating_summary(work_dir / "work.db")["v14"]
    work.record_match(BEST, "rival", BEST, "square8", 2)
    work_after = _rating_summary(work_dir / "work.db")
    # Local rating updated v14 (re-linked before reading ratings), not v13.
    assert work_after["v13"] == work_v13_before
    assert work_after["v14"][1] == work_v14_before[1] + 1

    match = elo_db_sync.get_new_matches(work_dir / "work.db", 0)[-1]
    recv_before = _rating_summary(recv_dir / "recv.db")
    assert elo_db_sync.merge_matches_into_db(recv_dir / "recv.db", [match]) == 1
    recv_after = _rating_summary(recv_dir / "recv.db")
    assert recv_after["v13"] == recv_before["v13"]
    assert recv_after["v14"][1] == recv_before["v14"][1] + 1
    assert recv_after["v14"][0] > recv_before["v14"][0]


def test_changed_symlink_without_registration_credits_new_model(tmp_path: Path) -> None:
    """Replacing a symlink to point at an older file (only lstat ctime advances) credits the new model on merge."""
    import os

    recv_dir, work_dir = tmp_path / "recv", tmp_path / "work"
    recv_dir.mkdir()
    work_dir.mkdir()
    recv = _svc(recv_dir / "recv.db")
    work = _svc(work_dir / "work.db")

    _promote(recv, recv_dir, "v13")
    _promote(recv, recv_dir, "v14")

    # Create both target files BEFORE registering best symlink -> v13 so v14's stat().st_ctime is older.
    f13 = work_dir / "v13.pth"
    f13.write_bytes(b"v13" * 1000)
    f14 = work_dir / "v14.pth"
    f14.write_bytes(b"v14" * 1000)
    best_link = work_dir / f"{BEST}.pth"
    os.symlink(f13, best_link)
    work.register_model("v13", "square8", 2, model_path=str(f13))
    work.register_model(BEST, "square8", 2, model_path=str(best_link))

    # Atomically retarget symlink -> older f14 without registering.
    tmp_link = work_dir / f"{BEST}.pth.new"
    os.symlink(f14, tmp_link)
    os.replace(tmp_link, best_link)

    work.record_match(BEST, "rival", BEST, "square8", 2)
    match = elo_db_sync.get_new_matches(work_dir / "work.db", 0)[-1]

    recv_before = _rating_summary(recv_dir / "recv.db")
    assert elo_db_sync.merge_matches_into_db(recv_dir / "recv.db", [match]) == 1
    recv_after = _rating_summary(recv_dir / "recv.db")
    assert recv_after["v13"] == recv_before["v13"]
    assert recv_after["v14"][1] == recv_before["v14"][1] + 1


def test_deleted_model_file_leaves_hash_out_and_merges_unrated(tmp_path: Path) -> None:
    """If the worker's file is gone when recording, the match is saved without a hash and merged unrated."""
    recv_dir, work_dir = tmp_path / "recv", tmp_path / "work"
    recv_dir.mkdir()
    work_dir.mkdir()
    recv = _svc(recv_dir / "recv.db")
    work = _svc(work_dir / "work.db")

    _promote(recv, recv_dir, "v13")
    _promote(recv, recv_dir, "v14")
    _promote(work, work_dir, "v13")

    (work_dir / f"{BEST}.pth").unlink()
    work.record_match(BEST, "rival", BEST, "square8", 2)
    match = elo_db_sync.get_new_matches(work_dir / "work.db", 0)[-1]
    meta = json.loads(match["metadata"] or "{}")
    assert BEST not in (meta.get("content_sha256") or {})

    recv_before = _all_ratings_rows(recv_dir / "recv.db")
    assert elo_db_sync.merge_matches_into_db(recv_dir / "recv.db", [match]) == 1
    assert _all_ratings_rows(recv_dir / "recv.db") == recv_before
    merged_meta = json.loads(elo_db_sync.get_new_matches(recv_dir / "recv.db", 0)[-1]["metadata"])
    assert "elo_unrated" in merged_meta


def test_unreadable_changed_file_never_reuses_old_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If a changed file cannot be hashed, omit the name rather than saving the stale hash."""
    from app.training import elo_aliases

    recv_dir, work_dir = tmp_path / "recv", tmp_path / "work"
    recv_dir.mkdir()
    work_dir.mkdir()
    recv = _svc(recv_dir / "recv.db")
    work = _svc(work_dir / "work.db")

    _promote(recv, recv_dir, "v13")
    _promote(recv, recv_dir, "v14")
    _promote(work, work_dir, "v13")

    (work_dir / f"{BEST}.pth").write_bytes(b"v14" * 1000)
    monkeypatch.setattr(elo_aliases, "_hash_resolved_file", lambda _path: None, raising=False)
    work.record_match(BEST, "rival", BEST, "square8", 2)
    match = elo_db_sync.get_new_matches(work_dir / "work.db", 0)[-1]
    meta = json.loads(match["metadata"] or "{}")
    assert BEST not in (meta.get("content_sha256") or {})

    recv_before = _all_ratings_rows(recv_dir / "recv.db")
    assert elo_db_sync.merge_matches_into_db(recv_dir / "recv.db", [match]) == 1
    assert _all_ratings_rows(recv_dir / "recv.db") == recv_before
    merged_meta = json.loads(elo_db_sync.get_new_matches(recv_dir / "recv.db", 0)[-1]["metadata"])
    assert "elo_unrated" in merged_meta


def test_unchanged_file_is_not_read_again_and_equal_ctime_rehashes_outside_write_txn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unchanged files skip hashing (only stat/lstat); equal ctime rehashes outside any write transaction."""
    from app.training import elo_aliases

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    work = _svc(work_dir / "work.db")
    f = work_dir / "v13.pth"
    f.write_bytes(b"v13" * 1000)
    work.register_model("v13", "square8", 2, model_path=str(f))

    calls: list[bool] = []
    real_hash = getattr(elo_aliases, "_hash_resolved_file", None)
    assert real_hash is not None, "v10 _hash_resolved_file helper missing"

    def spy_hash(path: Path):
        calls.append(work._get_connection().in_transaction)
        return real_hash(path)

    monkeypatch.setattr(elo_aliases, "_hash_resolved_file", spy_hash)

    # Unchanged file: zero hash calls across repeated matches.
    work.record_match("v13", "rival", "v13", "square8", 2)
    work.record_match("v13", "rival", "v13", "square8", 2)
    assert calls == []

    # Force last_verified_at == file ctime (equal timestamp boundary): must rehash outside write txn!
    ctime = f.stat().st_ctime
    with work._transaction() as conn:
        conn.execute("UPDATE model_identities SET last_verified_at = ? WHERE model_path = ?", (ctime, str(f)))
    work.record_match("v13", "rival", "v13", "square8", 2)
    assert calls == [False]

    # Immediately afterward with no file change: last_verified_at > ctime -> zero new hash calls.
    work.record_match("v13", "rival", "v13", "square8", 2)
    assert calls == [False]


def test_relative_model_path_and_elo_database_share_refresh_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative model_path in models/ and EloDatabase.record_match_and_update both refresh on-disk files."""
    import shutil

    from app.tournament.unified_elo_db import EloDatabase

    monkeypatch.chdir(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    v13_file = models_dir / "v13.pth"
    v13_file.write_bytes(b"v13" * 1000)
    v14_file = models_dir / "v14.pth"
    v14_file.write_bytes(b"v14" * 1000)
    best_file = models_dir / f"{BEST}.pth"
    shutil.copy2(v13_file, best_file)

    recv = _svc(tmp_path / "recv.db")
    recv.register_model("v13", "square8", 2, model_path="v13.pth")
    recv.register_model("v14", "square8", 2, model_path="v14.pth")
    recv.handle_model_promotion(str(v14_file), str(best_file), "v14", BEST, "square8", 2)
    recv.register_model(BEST, "square8", 2, model_path=f"{BEST}.pth")

    work_db_path = tmp_path / "work.db"
    work_svc = _svc(work_db_path)
    work_svc.register_model("v13", "square8", 2, model_path="v13.pth")
    work_svc.register_model(BEST, "square8", 2, model_path=f"{BEST}.pth")

    # Replace models/<BEST>.pth with v14 via copy2 without registering, then record via EloDatabase.
    shutil.copy2(v14_file, best_file)
    udb = EloDatabase(work_db_path)
    udb.record_match_and_update([BEST, "rival"], [0, 1], "square8", 2, "t1")
    match = elo_db_sync.get_new_matches(work_db_path, 0)[-1]
    meta = json.loads(match["metadata"])
    assert meta["content_sha256"][BEST] == recv._compute_model_hash("v14.pth")


def test_failed_identity_write_does_not_lose_the_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A write that fails halfway is rolled back, and the match is saved without a hash."""
    from app.tournament.unified_elo_db import EloDatabase

    model = tmp_path / "model.pth"
    model.write_bytes(b"old")
    path = tmp_path / "elo.db"
    service = EloService(db_path=path, enforce_single_writer=False, use_raft=False)
    service.register_model("best", "square8", 2, model_path=str(model))
    model.write_bytes(b"new")

    def fail(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("app.training.elo_aliases.find_participant_by_hash", fail)
    service.record_match("best", "rival", "best", "square8", 2)
    EloDatabase(path).record_match_and_update(["best", "rival"], [0, 1], "square8", 2, "t")

    with sqlite3.connect(path) as conn:
        saved = [json.loads(row[0] or "{}") for row in conn.execute("SELECT metadata FROM match_history")]
    assert len(saved) == 2
    assert not any("content_sha256" in metadata for metadata in saved)


@pytest.mark.parametrize("known_at_receiver", [True, False])
def test_receivers_own_file_was_replaced_without_registration(tmp_path: Path, known_at_receiver: bool) -> None:
    """The receiver still lists BEST as v13, but its file is v14 now. A match by v13 is not BEST's."""
    recv_dir, work_dir = tmp_path / "recv", tmp_path / "work"
    recv_dir.mkdir()
    work_dir.mkdir()
    recv, work = _svc(recv_dir / "recv.db"), _svc(work_dir / "work.db")
    old, best = recv_dir / "v13.pth", recv_dir / f"{BEST}.pth"
    for path in (old, best, work_dir / "v13.pth"):
        path.write_bytes(b"v13" * 1000)
    if known_at_receiver:
        recv.register_model("v13", "square8", 2, model_path=str(old))
    recv.register_model(BEST, "square8", 2, model_path=str(best))
    work.register_model("v13", "square8", 2, model_path=str(work_dir / "v13.pth"))
    work.record_match("v13", "rival", "v13", "square8", 2)
    best.write_bytes(b"v14" * 1000)

    before = _rating_summary(recv_dir / "recv.db")
    match = elo_db_sync.get_new_matches(work_dir / "work.db", 0)[-1]
    assert elo_db_sync.merge_matches_into_db(recv_dir / "recv.db", [match]) == 1

    after = _rating_summary(recv_dir / "recv.db")
    assert {name for name in after if after[name] != before.get(name)} == {"v13", "rival"}


@pytest.mark.parametrize("player", ["v13", BEST])
def test_receivers_changed_file_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, player: str
) -> None:
    """Nobody knows what BEST holds now, so a match that depends on it is saved and not rated."""
    recv_dir, work_dir = tmp_path / "recv", tmp_path / "work"
    recv_dir.mkdir()
    work_dir.mkdir()
    recv, work = _svc(recv_dir / "recv.db"), _svc(work_dir / "work.db")
    best, played = recv_dir / f"{BEST}.pth", work_dir / f"{player}.pth"
    for path in (best, played):
        path.write_bytes(b"v13" * 1000)
    recv.register_model(BEST, "square8", 2, model_path=str(best))
    work.register_model(player, "square8", 2, model_path=str(played))
    work.record_match(player, "rival", player, "square8", 2)
    best.write_bytes(b"v14" * 1000)
    monkeypatch.setattr("app.training.elo_aliases._hash_resolved_file", lambda path: None)

    before = _all_ratings_rows(recv_dir / "recv.db")
    match = elo_db_sync.get_new_matches(work_dir / "work.db", 0)[-1]
    assert elo_db_sync.merge_matches_into_db(recv_dir / "recv.db", [match]) == 1

    assert _all_ratings_rows(recv_dir / "recv.db") == before
    saved = elo_db_sync.get_new_matches(recv_dir / "recv.db", 0)[-1]
    assert "could not check" in json.loads(saved["metadata"])["elo_unrated"]
