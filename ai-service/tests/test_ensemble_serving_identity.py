"""The optional vote may not use stale, duplicated or unverified weights."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ai.serving_checkpoint import checkpoint_digest
from app.game_engine import GameEngine
from app.models import AIType, BoardType
from app.training.initial_state import create_initial_state


@pytest.fixture
def setup_vote(monkeypatch, tmp_path):
    primary = tmp_path / "primary.pth"
    extra = tmp_path / "other.pth"
    primary.write_bytes(b"test-only primary")
    extra.write_bytes(b"test-only other")
    # The vote splits a simulation budget, which only Gumbel tiers have. No
    # level 1-10 is Gumbel now, so make level 10 one here.
    ladder_tier = main.get_ladder_tier_config
    monkeypatch.setattr(
        main,
        "get_ladder_tier_config",
        lambda *key: replace(ladder_tier(*key), ai_type=AIType.GUMBEL_MCTS),
    )
    monkeypatch.setattr(main, "serving_path", lambda *args: primary)
    monkeypatch.setattr(main, "_should_cache_ai", lambda *args: True)
    monkeypatch.setattr(main, "ai_instances", {})
    monkeypatch.setenv("RINGRIFT_ENSEMBLE_ENABLED", "1")
    monkeypatch.setenv("RINGRIFT_ENSEMBLE_EXTRA_CHECKPOINTS", json.dumps({"hex8_2p": [str(extra)]}))
    activity = SimpleNamespace(fault=None, selected=[], constructed=[])

    class Player:
        def __init__(self, config):
            self.player_number, self.config = 1, config
            self.path = Path(config.nn_model_id)
            self.simulation_budget = config.gumbel_simulation_budget
            self.digest = checkpoint_digest(self.path)
            self.neural_net = SimpleNamespace(
                loaded_checkpoint_path=self.path, loaded_checkpoint_sha256=self.digest
            )
            activity.constructed.append((self.path, self.digest, self.simulation_budget))
            if self.path == extra and activity.fault == "wrong_module":
                self.neural_net.loaded_checkpoint_sha256 = checkpoint_digest(primary)

        def get_valid_moves(self, state):
            return GameEngine.get_valid_moves(state, 1)

        def select_move(self, state):
            activity.selected.append((self.path, self.digest, self.simulation_budget))
            if self.path == extra and activity.fault == "mid_search":
                extra.write_bytes(b"new test-only version")
            if self.path == primary and activity.fault == "primary_failed":
                raise RuntimeError("primary voter failed")
            return GameEngine.get_valid_moves(state, 1)[0]

        def get_search_stats(self):
            return {"total_simulations": self.simulation_budget}

        def evaluate_position(self, state):
            return 0.0

    monkeypatch.setattr(main, "_create_ai_instance", lambda kind, seat, config, **kw: Player(config))
    state = create_initial_state(BoardType.HEX8, 2)
    client = TestClient(main.app)

    def play():
        return client.post("/ai/move", json={
            "game_state": state.model_dump(mode="json", by_alias=True),
            "player_number": 1, "difficulty": 10, "seed": 1215,
        })

    return primary, extra, activity, play


def test_attributes_the_vote_to_the_actual_reduced_primary(setup_vote):
    primary, extra, activity, play = setup_vote
    response = play()
    assert response.status_code == 200
    data = response.json()
    assert data["ensemble_size"] == data["ensemble_agreement"] == 2
    assert len(activity.selected) == 2
    assert data["simulation_budget"] == activity.selected[0][2] == activity.selected[1][2]
    assert data["search_stats_summary"]["total_simulations"] == data["simulation_budget"]
    assert data["ensemble_model_sha256"] == [checkpoint_digest(primary), checkpoint_digest(extra)]


@pytest.mark.parametrize("fault", ["duplicate", "missing", "checksum", "quarantine", "wrong_module"])
def test_bad_extras_do_not_load_or_reduce_the_primary_budget(setup_vote, monkeypatch, fault):
    primary, extra, activity, play = setup_vote
    activity.fault = fault
    if fault == "duplicate":
        extra.write_bytes(primary.read_bytes())
    elif fault == "missing":
        extra.unlink()
    elif fault == "checksum":
        extra.with_suffix(".pth.sha256").write_text("a" * 64)
    elif fault == "quarantine":
        monkeypatch.setattr(main, "QUARANTINED", {checkpoint_digest(extra)})
    response = play()
    assert response.status_code == 200
    data = response.json()
    assert data["ensemble_size"] is None and not data.get("ensemble_model_sha256")
    assert activity.selected == [(primary, checkpoint_digest(primary), 400)]
    if fault != "wrong_module":
        assert all(path != extra for path, _, _ in activity.constructed)


def test_replaced_extra_does_not_reuse_cached_voter(setup_vote):
    _, extra, activity, play = setup_vote
    assert play().json()["ensemble_size"] == 2
    extra.write_bytes(b"second version of other")
    activity.selected.clear()
    assert play().json()["ensemble_size"] == 2
    assert [sha for path, sha, _ in activity.selected if path == extra] == [checkpoint_digest(extra)]


@pytest.mark.parametrize("fault", ["primary_failed", "mid_search"])
def test_abandoned_primary_or_mid_search_change_cannot_be_certified(setup_vote, fault):
    _, _, activity, play = setup_vote
    activity.fault = fault
    response = play()
    assert response.status_code == 503
    assert response.json()["detail"] == "unverified_ensemble"
    assert not main.ai_instances
