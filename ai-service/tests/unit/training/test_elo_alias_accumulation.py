"""Regression tests for participant-alias Elo accumulation, promotion reuse, and atomicity (EXT24-RR-01)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.training.elo_service import EloService
from scripts import elo_db_sync


def _raw_ratings(db_path: Path) -> dict[str, tuple[float, int, int, int, int]]:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT participant_id, rating, games_played, wins, losses, draws "
            "FROM elo_ratings WHERE board_type = 'square8' AND num_players = 2"
        ).fetchall()
        return {r[0]: (round(r[1], 6), r[2], r[3], r[4], r[5]) for r in rows}
    finally:
        conn.close()


def test_alias_matches_accumulate_on_primary_and_across_chain(tmp_path: Path) -> None:
    """Repeated wins under an alias must advance the primary rating instead of resetting each match."""
    svc = EloService(db_path=tmp_path / "elo.db", enforce_single_writer=False, use_raft=False)
    svc.record_match("original", "opp", "original", "square8", 2)
    baseline = svc.get_rating("original", "square8", 2)

    svc._create_participant_alias("original", "copy", "sha256-same-model")
    svc._create_participant_alias("copy", "copy2", "sha256-same-model")

    # Match 1 under first alias
    m1 = svc.record_match("copy", "opp", "copy", "square8", 2)
    after_m1 = svc.get_rating("copy", "square8", 2)
    assert after_m1.games_played == 2
    assert after_m1.wins == 2
    assert after_m1.rating > baseline.rating
    assert after_m1.rating == pytest.approx(baseline.rating + m1.elo_changes["copy"])
    assert svc.get_rating("original", "square8", 2).rating == pytest.approx(after_m1.rating)

    # Match 2 under chained alias must build on Match 1 rather than resetting to pre-alias baseline
    m2 = svc.record_match("copy2", "opp", "copy2", "square8", 2)
    after_m2 = svc.get_rating("copy2", "square8", 2)
    assert after_m2.games_played == 3
    assert after_m2.wins == 3
    assert after_m2.rating > after_m1.rating
    assert after_m2.rating == pytest.approx(after_m1.rating + m2.elo_changes["copy2"])
    assert svc.get_rating("original", "square8", 2).rating == pytest.approx(after_m2.rating)
    assert svc.get_rating("copy", "square8", 2).rating == pytest.approx(after_m2.rating)


def test_elo_db_sync_matches_elo_service_for_accumulated_alias_chain(tmp_path: Path) -> None:
    """elo_db_sync.merge_matches_into_db must match EloService when aliases play multiple matches."""
    coord_path = tmp_path / "coord.db"
    ref_path = tmp_path / "ref.db"
    worker_path = tmp_path / "worker.db"

    coord = EloService(db_path=coord_path, enforce_single_writer=False, use_raft=False)
    ref = EloService(db_path=ref_path, enforce_single_writer=False, use_raft=False)
    worker = EloService(db_path=worker_path, enforce_single_writer=False, use_raft=False)

    for svc in (coord, ref):
        svc.record_match("original", "m2", "original", "square8", 2)
        svc._create_participant_alias("original", "copy", "hash")
        svc._create_participant_alias("copy", "copy-of-copy", "hash")

    baseline = coord.get_rating("original", "square8", 2).rating

    matches = [
        ("copy", "m2", "copy"),
        ("copy-of-copy", "m2", "copy-of-copy"),
        ("copy", "m2", "copy"),
    ]
    for svc in (worker, ref):
        for a, b, w in matches:
            svc.record_match(a, b, w, "square8", 2, tournament_id="t")

    merged = elo_db_sync.merge_matches_into_db(coord_path, elo_db_sync.get_new_matches(worker_path, 0))
    assert merged == 3
    assert _raw_ratings(coord_path) == _raw_ratings(ref_path)

    final_primary = coord.get_rating("original", "square8", 2)
    assert final_primary.games_played == 4
    assert final_primary.wins == 4
    assert final_primary.rating > baseline + 20.0


def test_alias_vs_primary_self_play_conserves_primary_rating(tmp_path: Path) -> None:
    """A match between an alias and its own primary must not subtract Elo from the primary."""
    svc = EloService(db_path=tmp_path / "self.db", enforce_single_writer=False, use_raft=False)
    svc.record_match("original", "opp", "original", "square8", 2)
    before = svc.get_rating("original", "square8", 2)

    svc._create_participant_alias("original", "copy", "hash")
    svc.record_match("copy", "original", "copy", "square8", 2)

    after_primary = svc.get_rating("original", "square8", 2)
    after_copy = svc.get_rating("copy", "square8", 2)
    assert after_primary.rating == pytest.approx(before.rating)
    assert after_copy.rating == pytest.approx(before.rating)
    assert after_primary.games_played == before.games_played + 2
    assert after_primary.wins == before.wins + 1
    assert after_primary.losses == before.losses + 1

    # Pinned baseline stays anchored even if an alias row is present
    svc.record_match("copy", "random", "copy", "square8", 2)
    assert svc.get_rating("random", "square8", 2).rating == pytest.approx(400.0)


def test_reused_promoted_model_name_drops_stale_alias_and_rates_new_primary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reusing ringrift_best_* across promotions must not write new matches into the old model's row."""
    monkeypatch.setattr(EloService, "_validate_model_player_count", lambda *a, **k: (True, 2))
    db_path = tmp_path / "promo.db"
    svc = EloService(db_path=db_path, enforce_single_writer=False, use_raft=False)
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

    before = _raw_ratings(db_path)
    svc.record_match("ringrift_best_square8_2p", "opp", "ringrift_best_square8_2p", "square8", 2)
    after = _raw_ratings(db_path)

    assert after["v12"] == before["v12"]
    assert after["v13"][1] == before["v13"][1] + 1
    assert after["v13"][0] > before["v13"][0]


def test_failed_match_insert_rolls_back_all_alias_and_primary_rating_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """record_match must not commit primary/alias rating updates if insert_match fails."""
    db_path = tmp_path / "atomic.db"
    svc = EloService(db_path=db_path, enforce_single_writer=False, use_raft=False)
    for name in ("one", "two"):
        svc.record_match(name, "opp", name, "square8", 2)
        svc._create_participant_alias(name, f"{name}-copy", "hash")
    svc.get_rating("one-copy", "square8", 2)
    svc.get_rating("two-copy", "square8", 2)
    before = _raw_ratings(db_path)

    monkeypatch.setattr(
        "app.training.elo_service.insert_match",
        lambda *_a, **_kw: (_ for _ in ()).throw(sqlite3.OperationalError("disk full")),
    )
    with pytest.raises(sqlite3.OperationalError):
        svc.record_match("one-copy", "two-copy", "one-copy", "square8", 2)
    assert _raw_ratings(db_path) == before


def test_re_registering_promoted_primary_does_not_create_alias_cycle(tmp_path, monkeypatch):
    """Re-registering a promoted model when older ringrift_best_* shares its hash must not cycle."""
    monkeypatch.setattr(EloService, "_validate_model_player_count", lambda *a, **k: (True, 2))
    svc = EloService(db_path=tmp_path / "elo.db", enforce_single_writer=False, use_raft=False)
    best = tmp_path / "canonical_square8_2p.pth"

    for name in ("v12", "v13"):
        path = tmp_path / f"{name}.pth"
        path.write_bytes(name.encode() * 1000)
        svc.register_model(name, "square8", 2, model_path=str(path))
        for _ in range(3):
            svc.record_match(name, "opp", name if name == "v13" else "opp", "square8", 2)
        svc.handle_model_promotion(
            str(path), str(best), name, "ringrift_best_square8_2p", "square8", 2
        )
        best.write_bytes(path.read_bytes())
        svc.register_model("ringrift_best_square8_2p", "square8", 2, model_path=str(best))

    before = svc.get_rating("v13", "square8", 2)
    # Re-registering v13 finds older ringrift_best_square8_2p by hash; must not add v13 -> ringrift_best
    svc.register_model("v13", "square8", 2, model_path=str(tmp_path / "v13.pth"))
    after = svc.get_rating("v13", "square8", 2)
    assert (after.rating, after.games_played) == (before.rating, before.games_played)
    assert svc._resolve_participant_alias("v13") == "v13"
    assert svc._resolve_participant_alias("ringrift_best_square8_2p") == "v13"

    svc.record_match("v13", "opp", "v13", "square8", 2)
    updated = svc.get_rating("v13", "square8", 2)
    assert updated.rating > before.rating
    assert updated.games_played == before.games_played + 1
