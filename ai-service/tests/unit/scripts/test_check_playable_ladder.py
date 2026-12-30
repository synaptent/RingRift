import json
import sys
from io import StringIO
from unittest.mock import Mock

import pytest

from app.game_engine import GameEngine
from app.models import AI_BOARDS, GameState
from app.training.initial_state import create_initial_state
from scripts import check_playable_ladder
from scripts.check_playable_ladder import check_selection, reply_matches


@pytest.mark.parametrize("args", [[], ["--all-selections", "--require-full"], ["--all-openings"], ["--rules", "classic"]])
def test_opening_requests_and_report_use_the_same_rules(monkeypatch, args):
    tiers = [
        {
            "board_type": board.value, "num_players": seats, "difficulty": level,
            "availability": "available", "ai_type": "random", "use_neural_net": False,
            "artifacts": {},
        }
        for board in AI_BOARDS for seats in (2, 3, 4) for level in range(1, 11)
    ]
    client = Mock()
    openings = {}

    def health(path, params=None):
        assert path == "/internal/ladder/health"
        selected = [row for row in tiers if not params or params.items() <= row.items()]
        return Mock(json=Mock(return_value={"tiers": selected}))

    def reply(path, json):
        assert path == "/ai/move"
        state = json["game_state"]
        board = state["boardType"]
        standard = "classic" not in args
        rules = state.get("rulesOptions") or {}
        assert (rules.get("scoring") == "multiplier") == standard
        if len(state["players"]) == 2:
            assert rules["swapRuleEnabled"] is False
        if standard and len(state["players"]) == 2 and board in {"square8", "hex8"}:
            assert [p["ringsInHand"] for p in state["players"]] == [24, 24]
            assert rules["pointsTarget"] == (48 if board == "square8" else 60)
        key = board, len(state["players"])
        if key not in openings:
            openings[key] = GameEngine.get_valid_moves(GameState.model_validate(state), 1)[0]
        payload = {
            "move": {
                **openings[key].model_dump(mode="json", by_alias=True),
                "phase": "ring_placement", "moveNumber": 1,
            },
            "difficulty": json["difficulty"], "ai_type": "random", "use_neural_net": False,
        }
        return Mock(json=Mock(return_value=payload), is_success=True, status_code=200)

    client.get.side_effect = health
    client.post.side_effect = reply
    output = StringIO()
    monkeypatch.setenv("RINGRIFT_TRAINING_ENABLE_SWAP_RULE", "1")
    monkeypatch.delenv("RINGRIFT_TRAINING_DISABLE_SWAP_RULE", raising=False)
    monkeypatch.setattr(check_playable_ladder, "TestClient", lambda app: client)
    monkeypatch.setattr(check_playable_ladder, "_move_capacity", Mock())
    monkeypatch.setattr(sys, "argv", ["check_playable_ladder", *args])
    monkeypatch.setattr(sys, "__stdout__", output)
    status = check_playable_ladder.main()
    report = json.loads(output.getvalue())
    assert status == 0, report["failures"][:1]
    assert report["rules"] == ("classic" if "classic" in args else "standard")
    assert len(report["probes"]) == client.post.call_count == (120 if "--all-openings" in args else 20)


def test_selection_proof_requires_the_right_board_and_an_actual_artifact():
    client = Mock()
    params = {"board_type": "hex8", "num_players": 2, "difficulty": 7}
    tier = {**params, "ai_type": "mcts", "use_neural_net": True, "artifacts": {}, "availability": "available"}
    client.get.return_value.json.return_value = {"tiers": [tier]}
    with pytest.raises(ValueError, match="unidentified"):
        check_selection(client, params)
    tier["artifacts"]["sha256"] = "c" * 64
    tier["board_type"] = "hexagonal"
    with pytest.raises(ValueError, match="wrong selection"):
        check_selection(client, params)
    tier["board_type"] = "hex8"
    tier["availability"] = "unverified"
    with pytest.raises(ValueError, match="unresolved"):
        check_selection(client, params)
    tier["availability"] = "available"
    assert check_selection(client, params)["sha256"] == "c" * 64


def test_move_alias_does_not_prove_model_bytes_or_intended_move():
    legal = GameEngine.get_valid_moves(create_initial_state(), 1)
    row = {"difficulty": 8, "engine": "mcts", "use_neural_net": True, "sha256": "c" * 64}
    payload = {
        "move": legal[0].model_dump(mode="json", by_alias=True),
        "ai_type": "mcts",
        "use_neural_net": True,
        "model_id": "alias",
        "difficulty": 8,
        "model_sha256": "other",
        "cnn_forward_passes": 1,
        "cnn_positions": 1,
    }
    assert not reply_matches(row, payload, legal)
    payload["model_sha256"] = "c" * 64
    assert reply_matches(row, payload, legal)
    payload["move"]["placementCount"] = 0
    assert not reply_matches(row, payload, legal)


def test_checksum_refusal_is_a_resolved_unavailable_selection():
    client = Mock()
    params = {"board_type": "hex8", "num_players": 2, "difficulty": 10}
    tier = {**params, "ai_type": "gumbel_mcts", "use_neural_net": True, "artifacts": {"sha256": "a" * 64},
            "availability": "checksum_mismatch"}
    client.get.return_value.json.return_value = {"tiers": [tier]}
    assert check_selection(client, params)["availability"] == "checksum_mismatch"


@pytest.mark.parametrize("invalid", ["bad", "f" * 63, "f" * 65, "z" * 64, 1])
def test_selection_requires_verified_digest_syntax(invalid):
    client = Mock()
    params = {"board_type": "square8", "num_players": 2, "difficulty": 5}
    tier = {
        **params, "ai_type": "minimax", "use_neural_net": True, "availability": "available",
        "artifacts": {"sha256": invalid},
    }
    client.get.return_value.json.return_value = {"tiers": [tier]}
    with pytest.raises(ValueError, match="unidentified"):
        check_selection(client, params)


@pytest.mark.parametrize("override", [
    {"use_neural_net": False}, {"use_neural_net": None}, {"model_id": " "},
    {"nnue_forward_passes": 0}, {"nnue_forward_passes": True}, {"nnue_forward_passes": None},
])
def test_opening_requires_effective_inference(override):
    legal = GameEngine.get_valid_moves(create_initial_state(), 1)
    row = {"difficulty": 4, "engine": "minimax", "use_neural_net": True, "sha256": "a" * 64}
    payload = {
        "move": legal[0].model_dump(mode="json", by_alias=True),
        "ai_type": "minimax", "use_neural_net": True, "model_id": "weights.pt",
        "difficulty": 4, "model_sha256": "a" * 64, "nnue_forward_passes": 2,
    }
    assert reply_matches(row, payload, legal)
    assert not reply_matches(row, {**payload, **override}, legal)


@pytest.mark.parametrize("bad", [
    {"cnn_forward_passes": 0}, {"cnn_forward_passes": True}, {"cnn_forward_passes": None},
    {"cnn_positions": 1}, {"cnn_positions": False}, {"fallback_reason": ""}, {"fallback_used": True},
])
def test_neural_opening_must_execute_the_requested_evaluator(bad):
    legal = GameEngine.get_valid_moves(create_initial_state(), 1)
    row = {"difficulty": 8, "engine": "mcts", "use_neural_net": True, "sha256": "c" * 64}
    payload = {
        "move": legal[0].model_dump(mode="json", by_alias=True),
        "ai_type": "mcts", "use_neural_net": True, "model_id": "alias", "difficulty": 8,
        "model_sha256": row["sha256"], "cnn_forward_passes": 2, "cnn_positions": 30,
    }
    assert reply_matches(row, payload, legal)
    assert not reply_matches(row, {**payload, **bad}, legal)
