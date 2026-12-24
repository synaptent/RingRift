"""Promotions reuse a name for one model after another. A match must only ever rate the two models that played."""

import sqlite3
import time

import pytest

from app.training.elo_service import EloService
from scripts import elo_db_sync

BEST = "ringrift_best_square8_2p"


class League:
    """Model files, the names that hold them, and matches saved by the service or by the database merge."""

    def __init__(self, folder, saved_by):
        self.folder, self.saved_by, self.merges = folder, saved_by, 0
        self.db = folder / "elo.db"
        self.svc = EloService(db_path=self.db, enforce_single_writer=False, use_raft=False)

    def register(self, name):
        self.svc.register_model(name, "square8", 2, model_path=str(self.folder / f"{name}.pth"))

    def add(self, name, wins):
        (self.folder / f"{name}.pth").write_bytes(name.encode() * 1000)
        self.register(name)
        for _ in range(wins):
            self.play(name, f"opponent_of_{name}", name)

    def promote(self, name):
        """The same three steps as scripts/auto_promote.py."""
        source, best = self.folder / f"{name}.pth", self.folder / f"{BEST}.pth"
        self.svc.handle_model_promotion(str(source), str(best), name, BEST, "square8", 2)
        best.write_bytes(source.read_bytes())
        self.register(BEST)

    def play(self, a, b, winner):
        if self.saved_by == "service":
            self.svc.record_match(a, b, winner, "square8", 2)
            return
        self.merges += 1
        other = self.folder / f"other{self.merges}.db"
        other_svc = EloService(db_path=other, enforce_single_writer=False, use_raft=False)
        for name in (a, b):
            path = self.folder / f"{name}.pth"
            if path.exists():
                other_svc.register_model(name, "square8", 2, model_path=str(path))
        other_svc.record_match(a, b, winner, "square8", 2)
        elo_db_sync.merge_matches_into_db(self.db, elo_db_sync.get_new_matches(other, 0))

    def record(self, name):
        with sqlite3.connect(self.db) as conn:
            return conn.execute(
                "SELECT rating, games_played, wins, losses FROM elo_ratings WHERE participant_id = ?", (name,)
            ).fetchone()

    def shown(self, name):
        rating = self.svc.get_rating(name, "square8", 2)
        return rating.rating, rating.games_played


@pytest.fixture(params=["service", "merge"])
def league(request, tmp_path, monkeypatch):
    monkeypatch.setattr(EloService, "_validate_model_player_count", lambda *a, **k: (True, 2))
    league = League(tmp_path, request.param)
    for name, wins in (("v12", 3), ("v13", 5), ("v14", 8)):
        league.add(name, wins)
        league.promote(name)
    return league


@pytest.mark.parametrize("older", ["v12", "v13"])
def test_an_older_model_registered_again_keeps_its_own_rating(league, older):
    before = {name: league.record(name) for name in ("v12", "v13", "v14")}
    league.register(older)
    assert {name: league.shown(name) for name in before} == {name: row[:2] for name, row in before.items()}
    assert league.shown(BEST) == before["v14"][:2]

    league.play(older, "x", "x")
    after = {name: league.record(name) for name in before}
    rating, games, wins, losses = before[older]
    assert after[older][0] < rating
    assert after[older][1:] == (games + 1, wins, losses + 1)
    assert {n: r for n, r in after.items() if n != older} == {n: r for n, r in before.items() if n != older}

    league.play(BEST, "y", BEST)
    rating, games, wins, losses = before["v14"]
    assert league.record("v14")[0] > rating
    assert league.record("v14")[1:] == (games + 1, wins + 1, losses)
    assert league.shown(BEST) == league.record("v14")[:2]
    assert {n: league.record(n) for n in ("v12", "v13")} == {n: after[n] for n in ("v12", "v13")}


def _save_links(league, *links):
    """Save links as they were before names could lose them. `held` is the model whose contents made the link."""
    hashes = {name: league.svc._compute_model_hash(str(league.folder / f"{name}.pth")) for name in ("v12", "v13", "v14")}
    with sqlite3.connect(league.db) as conn:
        conn.execute("DELETE FROM participant_aliases")
        conn.executemany(
            "INSERT INTO participant_aliases (primary_participant_id, alias_participant_id, content_sha256, created_at)"
            " VALUES (?, ?, ?, ?)",
            [(primary, alias, hashes[held], time.time()) for alias, primary, held in links],
        )


def test_old_links_in_a_saved_database_do_not_rate_another_model(league):
    _save_links(league, (BEST, "v12", "v12"), (BEST, "v13", "v13"), (BEST, "v14", "v14"),
                ("v12", BEST, "v12"), ("v13", BEST, "v13"), ("v14", BEST, "v14"))
    before = {name: league.record(name) for name in ("v12", "v13", "v14")}
    for name in ("v12", "v13"):
        league.play(name, "x", "x")
        assert league.record(name)[1] == before[name][1] + 1
        assert league.record(name)[0] < before[name][0]
    assert league.record("v14") == before["v14"]


def test_an_old_link_is_not_followed_once_the_name_has_changed(league):
    """Only the link to v13 was saved, and the name has held v14 since."""
    _save_links(league, (BEST, "v13", "v13"))
    before = {name: league.record(name) for name in ("v12", "v13", "v14")}
    league.play(BEST, "x", "x")
    assert {name: league.record(name) for name in before} == before


def test_names_already_linked_to_each_other_share_one_rating(league):
    """Saved databases hold such pairs, for example canonical_* and ringrift_best_*."""
    _save_links(league, (BEST, "v14", "v14"), ("v14", BEST, "v14"))
    start = league.shown("v14")
    assert league.shown(BEST) == start
    league.play("v14", "x", "v14")
    league.play(BEST, "x", BEST)
    assert league.shown("v14") == league.shown(BEST)
    assert league.shown("v14")[0] > start[0]
    assert league.shown("v14")[1] == start[1] + 2
