"""Model fixtures exercise review wiring without downloading or claiming trained weights."""

import hashlib
import logging
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.ai import neural_net, serving_checkpoint
from app.ai.inference_evidence import record_cnn_forward, record_fallback
from app.ai.neural_net import encode_move_for_board, get_policy_size_for_board
from app.models import BoardType, Move, MoveType, Position, Territory
from app.routes import game_review, include_all_routes
from app.training.initial_state import create_initial_state


def placement(x, player=1):
    return Move(id="fixture", player=player, type=MoveType.PLACE_RING,
                to=Position(x=x, y=1), placement_count=1)


def request():
    return game_review.ReviewRequest(
        board="square8", rules="classic-2p-no-swap", moves=[placement(1)]
    )


def test_positionless_pass_and_default_count_but_not_a_different_action():
    action = game_review._action
    passed = Move(id="pass", player=2, type=MoveType.NO_LINE_ACTION)
    assert action(passed) == action(passed.model_copy(update={"to": Position(x=0, y=0)}))
    assert action(passed) != action(passed.model_copy(update={"type": MoveType.SKIP_CAPTURE}))
    one = placement(1)
    assert action(one) == action(one.model_copy(update={"placement_count": None}))
    assert action(one) != action(one.model_copy(update={"placement_count": 0}))
    assert action(one) != action(placement(2))


def test_hex_territory_matches_the_region_not_flood_fill_order():
    a = Position(x=3, y=-4, z=1)
    b = Position(x=4, y=-4, z=0)
    other = Position(x=2, y=-4, z=2)

    def choice(rep, cells, player=2):
        region = Territory(spaces=cells, controlling_player=2, is_disconnected=True)
        return Move(id="region", type=MoveType.CHOOSE_TERRITORY_OPTION, player=player,
                    to=rep, disconnected_regions=(region,))

    action = game_review._action
    legal = action(choice(b, [b, a]))
    assert action(choice(a, [a, b])) == legal
    assert action(choice(a, [a, b], player=1)) != legal
    assert action(choice(a, [a, other])) != legal
    assert action(choice(a, [a, b, b])) != legal
    with pytest.raises(ValueError, match="representative"):
        action(choice(other, [a, b]))


def test_private_and_unfinished(monkeypatch):
    app = FastAPI()
    include_all_routes(app)
    body = request().model_dump(mode="json", by_alias=True)
    assert TestClient(app).post("/ai/review", json=body).status_code == 403
    monkeypatch.setattr(game_review, "_load", lambda board: pytest.fail("loaded for active game"))
    with pytest.raises(HTTPException) as error:
        game_review.review(request())
    assert error.value.status_code == 422


def test_complete_recording_is_required_before_inference(monkeypatch):
    import random

    from app.game_engine import GameEngine
    from app.models import GameStatus
    from app.rules.default_engine import DefaultRulesEngine

    rules = DefaultRulesEngine()
    state = create_initial_state().model_copy(update={"rules_options": {"swapRuleEnabled": False}})
    moves = []
    rng = random.Random(42)
    while state.game_status == GameStatus.ACTIVE and len(moves) < 512:
        move = rng.choice(rules.get_valid_moves(state, state.current_player))
        moves.append(move)
        state = GameEngine.apply_move(state, move, trace_mode=True)
    assert state.game_status == GameStatus.COMPLETED
    body = game_review.ReviewRequest(board="square8", rules="classic-2p-no-swap", moves=moves)
    decisions, winner = game_review._replay(body)
    assert len(decisions) == len(moves)
    assert winner == state.winner
    actions = [game_review._public_move(played) for _, _, played in decisions]
    assert all(not {"timestamp", "id", "thinkTime", "moveNumber"}.intersection(m) for m in actions)

    def missing(board):
        raise FileNotFoundError

    monkeypatch.setattr(game_review, "_load", missing)
    with pytest.raises(HTTPException) as error:
        game_review.review(body)
    assert error.value.status_code == 503


@pytest.mark.parametrize("case", ["quarantine", "alias", "target", "loaded", "replaced", "revoked", "ok"])
def test_review_checks_serving_policy_before_and_after_load(tmp_path, monkeypatch, case):
    target = tmp_path / "weights.pth"
    target.write_bytes(b"fixture")
    digest = hashlib.sha256(b"fixture").hexdigest()
    alias = tmp_path / "canonical_square8_2p.pth"
    alias.symlink_to(target)
    for name, path in [("alias", alias), ("target", target)]:
        path.with_suffix(".pth.sha256").write_text("0" * 64 if case == name else digest)
    if case == "quarantine":
        monkeypatch.setattr(serving_checkpoint, "QUARANTINED", {digest})

    def load(*args, **kwargs):
        if case in {"quarantine", "alias", "target"}:
            pytest.fail("disallowed weights reached the loader")
        if case == "replaced":
            target.write_bytes(b"changed")
        if case == "revoked":
            alias.with_suffix(".pth.sha256").write_text("invalid")
        return SimpleNamespace(
            loaded_checkpoint_path=str(target),
            loaded_checkpoint_sha256="0" * 64 if case == "loaded" else digest,
            per_player_value_heads_trained=False,
        )

    monkeypatch.setattr(game_review, "_MODELS", tmp_path)
    monkeypatch.setattr(neural_net, "NeuralNetAI", load)
    if case == "ok":
        assert game_review._load(BoardType.SQUARE8).loaded_checkpoint_sha256 == digest
        return
    monkeypatch.setattr(game_review, "_replay", lambda request: ([], 1))
    monkeypatch.setattr(game_review, "_trace", lambda *args: pytest.fail("unverified inference"))
    with pytest.raises(HTTPException) as error:
        game_review.review(request())
    assert error.value.status_code == 503
    assert error.value.detail == "Network review unavailable"


class Network:
    device = "cpu"
    history_length = 1

    def __init__(self, scores, fallback=False):
        self.scores = scores
        self.fallback = fallback
        self.batches = []

    def _extract_features(self, state):
        return np.full((1, 8, 8), state.current_player), np.zeros(20)

    def evaluate_batch(self, states, tensor_input, globals_input):
        count = len(states)
        self.batches.append(tensor_input)
        record_cnn_forward(count)
        if self.fallback:
            record_fallback()
        policy = np.zeros((count, get_policy_size_for_board(BoardType.SQUARE8)))
        policy[:, encode_move_for_board(placement(2), states[0].board)] = 1
        return [self.scores.pop(0) for _ in states], policy


def decision(player=1):
    state = create_initial_state().model_copy(update={"current_player": player})
    played = placement(1, player)
    return state, [played, placement(2, player)], played


def test_drop_uses_movers_seat_and_only_a_unique_alternative():
    net = Network([0.75, -0.25, 0.125])
    first, second, last = decision(), decision(2), decision(2)
    result = game_review._trace(net, [first, second, last], 1)
    assert result["values"] == [[0.75, -0.75], [0.25, -0.25], [-0.125, 0.125], [1, -1]]
    assert [(d["step"], d["player"], d["drop"]) for d in result["drops"]] == [
        (3, 2, 1.125), (1, 1, 0.5),
    ]
    assert result["drops"][0]["preferred"]["to"]["x"] == 2
    state, legal, played = first
    for choices in [[played], legal + [played]]:
        assert not game_review._trace(Network([0.5]), [(state, choices, played)], 2)["drops"]


def test_carries_frames_across_batches_and_returns_at_most_three_drops():
    net = Network([0.875 - i / 16 for i in range(17)])
    result = game_review._trace(net, [decision()] * 17, 2)
    assert len(result["drops"]) == 3
    assert len(net.batches) == 2
    assert net.batches[0][0, 1, 0, 0] == 0
    assert net.batches[1][0, 1, 0, 0] == 1


@pytest.mark.parametrize("score,fallback", [(float("nan"), False), (2, False), (0, True)])
def test_no_fallback_trace(monkeypatch, score, fallback):
    monkeypatch.setattr(game_review, "_replay", lambda request: ([decision()], 1))
    monkeypatch.setattr(game_review, "_load", lambda board: Network([score], fallback))
    with pytest.raises(HTTPException) as error:
        game_review.review(request())
    assert error.value.status_code == 503


def test_load_caches_verified_model_and_rechecks_policy(tmp_path, monkeypatch):
    target = tmp_path / "weights.pth"
    target.write_bytes(b"v1")
    digest_v1 = hashlib.sha256(b"v1").hexdigest()
    alias = tmp_path / "canonical_square8_2p.pth"
    alias.symlink_to(target)
    alias.with_suffix(".pth.sha256").write_text(digest_v1)
    target.with_suffix(".pth.sha256").write_text(digest_v1)

    calls = 0

    def fake_load(*args, **kwargs):
        nonlocal calls
        calls += 1
        current_digest = hashlib.sha256(target.read_bytes()).hexdigest()
        return SimpleNamespace(
            loaded_checkpoint_path=str(target),
            loaded_checkpoint_sha256=current_digest,
            per_player_value_heads_trained=False,
            load_index=calls,
        )

    monkeypatch.setattr(game_review, "_MODELS", tmp_path)
    monkeypatch.setattr(neural_net, "NeuralNetAI", fake_load)

    first = game_review._load(BoardType.SQUARE8)
    second = game_review._load(BoardType.SQUARE8)
    assert first is second
    assert calls == 1

    # Revoking the declaration must immediately block serving even when cached.
    alias.with_suffix(".pth.sha256").write_text("0" * 64)
    with pytest.raises(RuntimeError, match="unavailable review checkpoint"):
        game_review._load(BoardType.SQUARE8)

    # Updating weights and sidecars must reload once and cache the new network.
    target.write_bytes(b"v2")
    digest_v2 = hashlib.sha256(b"v2").hexdigest()
    alias.with_suffix(".pth.sha256").write_text(digest_v2)
    target.with_suffix(".pth.sha256").write_text(digest_v2)

    third = game_review._load(BoardType.SQUARE8)
    fourth = game_review._load(BoardType.SQUARE8)
    assert third is fourth
    assert third is not first
    assert third.loaded_checkpoint_sha256 == digest_v2
    assert calls == 2


def test_review_logs_warning_on_503(monkeypatch, caplog):
    monkeypatch.setattr(game_review, "_replay", lambda req: ([decision()], 1))

    def fail_load(board):
        raise RuntimeError("review weights unreadable")

    monkeypatch.setattr(game_review, "_load", fail_load)
    with caplog.at_level(logging.WARNING), pytest.raises(HTTPException) as error:
        game_review.review(request())
    assert error.value.status_code == 503
    assert any("review weights unreadable" in rec.message for rec in caplog.records)
