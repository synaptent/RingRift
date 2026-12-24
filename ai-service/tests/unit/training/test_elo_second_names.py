"""A model known under several names has one rating, and a match under any of them keeps its records."""

import sqlite3

import pytest

from app.training.elo_service import EloService


def _service(tmp_path):
    return EloService(db_path=tmp_path / "elo.db", enforce_single_writer=False, use_raft=False)


def _row(svc, name):
    row = svc._get_connection().execute(
        "SELECT rating, games_played FROM elo_ratings WHERE participant_id = ?", (name,)
    ).fetchone()
    return tuple(row) if row else None


def _promote_two_models(tmp_path, monkeypatch):
    """Promote v12, which loses, then v13, which wins, as scripts/auto_promote.py does."""
    monkeypatch.setattr(EloService, "_validate_model_player_count", lambda *a, **k: (True, 2))
    svc = _service(tmp_path)
    best = tmp_path / "canonical_square8_2p.pth"
    for name in ("v12", "v13"):
        path = tmp_path / f"{name}.pth"
        path.write_bytes(name.encode() * 1000)
        svc.register_model(name, "square8", 2, model_path=str(path))
        for _ in range(3):
            svc.record_match(name, "opp", name if name == "v13" else "opp", "square8", 2)
        svc.handle_model_promotion(str(path), str(best), name, "ringrift_best_square8_2p", "square8", 2)
        best.write_bytes(path.read_bytes())
        svc.register_model("ringrift_best_square8_2p", "square8", 2, model_path=str(best))
    return svc


def test_a_reused_model_name_does_not_rate_the_model_it_used_to_hold(tmp_path, monkeypatch):
    """Promotion copies each new model over ringrift_best_*, so the name changes model."""
    svc = _promote_two_models(tmp_path, monkeypatch)
    v12, v13 = _row(svc, "v12"), _row(svc, "v13")
    svc.record_match("ringrift_best_square8_2p", "opp", "ringrift_best_square8_2p", "square8", 2)
    assert _row(svc, "v12") == v12  # Its file is no longer behind the name
    assert _row(svc, "v13")[1] == v13[1] + 1


def test_registering_a_promoted_model_again_keeps_its_rating(tmp_path, monkeypatch):
    """The tournament daemon registers a model at every evaluation.

    ringrift_best_* is older than v13 and has held its file, so it is found as v13's primary
    while v13 is already its primary.
    """
    svc = _promote_two_models(tmp_path, monkeypatch)
    before = svc.get_rating("v13", "square8", 2)
    svc.register_model("v13", "square8", 2, model_path=str(tmp_path / "v13.pth"))
    after = svc.get_rating("v13", "square8", 2)
    assert (after.rating, after.games_played) == (before.rating, before.games_played)
    svc.record_match("v13", "opp", "v13", "square8", 2)
    assert _row(svc, "v13")[0] > before.rating
    assert _row(svc, "v13")[1] == before.games_played + 1


def test_a_failed_save_leaves_no_half_recorded_match(tmp_path, monkeypatch):
    """Both ratings and the match are saved together or not at all."""
    svc = _service(tmp_path)
    for name in ("one", "two"):
        svc.record_match(name, "opp", name, "square8", 2)
        svc._create_participant_alias(name, f"{name}-copy", "hash")
    svc.get_rating("one-copy", "square8", 2), svc.get_rating("two-copy", "square8", 2)
    before = {n: _row(svc, n) for n in ("one", "two", "one-copy", "two-copy")}

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("disk full")

    real = EloService._ensure_participant_exists
    calls = []

    def ensure(self, participant_id, *args, **kwargs):
        calls.append(participant_id)
        return real(self, participant_id, *args, **kwargs)

    monkeypatch.setattr(EloService, "_ensure_participant_exists", ensure)
    monkeypatch.setattr("app.training.elo_service.insert_match", fail)
    with pytest.raises(sqlite3.OperationalError):
        svc.record_match("one-copy", "two-copy", "one-copy", "square8", 2)
    assert {n: _row(svc, n) for n in before} == before, calls


def test_a_match_keeps_the_harness_details_on_the_second_name(tmp_path):
    """Ranking queries filter on harness_type, so a match must not clear it."""
    db_path = tmp_path / "elo.db"
    svc = EloService(db_path=db_path, enforce_single_writer=False, use_raft=False)
    svc.record_match("v13", "opp", "v13", "square8", 2)
    svc._create_participant_alias("v13", "best", "hash")
    svc.get_rating("best", "square8", 2)
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE elo_ratings SET harness_type = 'minimax', simulation_count = 800")
    svc.record_match("best", "opp", "best", "square8", 2)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT participant_id, harness_type, simulation_count FROM elo_ratings ORDER BY participant_id"
        ).fetchall()
    assert rows == [(name, "minimax", 800) for name in ("best", "opp", "v13")]


def test_registering_an_older_model_again_leaves_the_current_best_alone(tmp_path, monkeypatch):
    """ringrift_best_* once held v13's file. It holds v14's now, so v13 must not be linked to it."""
    svc = _promote_two_models(tmp_path, monkeypatch)
    best_name, best = "ringrift_best_square8_2p", tmp_path / "canonical_square8_2p.pth"
    path = tmp_path / "v14.pth"
    path.write_bytes(b"v14" * 1000)
    svc.register_model("v14", "square8", 2, model_path=str(path))
    for _ in range(5):
        svc.record_match("v14", "opp14", "v14", "square8", 2)
    svc.handle_model_promotion(str(path), str(best), "v14", best_name, "square8", 2)
    best.write_bytes(path.read_bytes())
    svc.register_model(best_name, "square8", 2, model_path=str(best))
    v13, v14 = _row(svc, "v13"), _row(svc, "v14")

    svc.register_model("v13", "square8", 2, model_path=str(tmp_path / "v13.pth"))
    assert svc.get_rating("v13", "square8", 2).rating == v13[0]
    svc.record_match("v13", "z", "z", "square8", 2)
    assert _row(svc, "v14") == v14
    assert _row(svc, "v13")[0] < v13[0]
    assert _row(svc, "v13")[1] == v13[1] + 1


def test_two_names_already_linked_to_each_other_share_one_rating(tmp_path):
    """Databases from before this change hold such pairs (canonical_* and ringrift_best_*)."""
    svc = _service(tmp_path)
    for _ in range(4):
        svc.record_match("a", "x", "a", "square8", 2)
        svc.record_match("b", "y", "y", "square8", 2)
    with svc._transaction() as conn:
        conn.executemany(
            "INSERT INTO participant_aliases (primary_participant_id, alias_participant_id, content_sha256)"
            " VALUES (?, ?, 'hash')",
            [("a", "b"), ("b", "a")],
        )
    assert svc._resolve_participant_alias("a") == svc._resolve_participant_alias("b")
    before = svc.get_rating("a", "square8", 2)
    svc.record_match("a", "z", "a", "square8", 2)
    svc.record_match("b", "z", "b", "square8", 2)
    after = [svc.get_rating(name, "square8", 2) for name in ("a", "b")]
    assert after[0].rating == after[1].rating > before.rating
    assert [r.games_played for r in after] == [before.games_played + 2] * 2
