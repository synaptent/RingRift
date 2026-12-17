from unittest.mock import Mock

import pytest

from app.game_engine import GameEngine
from app.training.initial_state import create_initial_state
from scripts.check_playable_ladder import check_selection, reply_matches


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
