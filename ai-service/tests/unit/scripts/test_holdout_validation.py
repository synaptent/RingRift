"""Exercise the holdout evaluators using only temporary synthetic games and weights."""

import json
from contextlib import closing

import numpy as np
import pytest
import torch

from app.ai.nnue import RingRiftNNUE, extract_features_from_gamestate, nnue_checkpoint_metadata
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import holdout_validation as holdout


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(holdout, "HOLDOUT_DB_PATH", tmp_path / "synthetic.db")
    path = tmp_path / "synthetic.pt"
    model = RingRiftNNUE(BoardType.SQUARE8)
    weights = model.state_dict()
    weights["output.weight"].zero_()
    weights["output.bias"].fill_(0.5493061443)  # tanh(bias) = 0.5
    torch.save({"model_state_dict": weights, **nnue_checkpoint_metadata(BoardType.SQUARE8, 2)}, path)
    return path


def _move(player=1, board=BoardType.SQUARE8):
    state = create_initial_state(board, 2).model_copy(update={"current_player": player})
    return {"player": player, "state_before": state.model_dump(mode="json", by_alias=True)}


def _save(**record):
    with closing(holdout.get_db_connection()) as db:
        db.execute(
            "INSERT INTO holdout_games (game_id, board_type, num_players, source_file, reserved_at, game_data) "
            "VALUES ('synthetic', 'square8', 2, 'fixture', '0', ?)",
            (json.dumps(record),),
        )
        db.commit()


def _counts():
    with closing(holdout.get_db_connection()) as db:
        return (
            db.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0],
            db.execute("SELECT COUNT(*) FROM stratified_evaluations").fetchone()[0],
        )


def test_overall_and_phase_scores_use_exact_checkpoint_and_original_move_indices(checkpoint):
    second = {"player": 2, "boardState": _move(2)["state_before"]}
    _save(winner=1, moveHistory=[_move(), *([{}] * 9), second])
    result = holdout.evaluate_model_on_holdout(str(checkpoint), "square8", 2, train_loss=0.25)
    assert result is not None
    assert result.num_samples == 2
    assert result.holdout_loss == pytest.approx(1.25)
    assert result.overfit_gap == pytest.approx(1.0)
    assert result.holdout_accuracy == 0.5
    phases = holdout.evaluate_model_stratified(checkpoint, "square8", 2)
    assert set(phases) == {"opening", "midgame"}
    assert phases["opening"].loss == pytest.approx(0.25)
    assert phases["midgame"].loss == pytest.approx(2.25)
    assert _counts() == (1, 2)


def test_optional_training_loss_and_raw_weights(checkpoint):
    raw = checkpoint.with_name("raw.pt")
    torch.save(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"], raw)
    _save(winner=None, gameStatus="completed", moveHistory=[_move()])
    result = holdout.evaluate_model_on_holdout(raw, "square8", 2, train_loss=None)
    assert result is not None
    assert result.holdout_loss == pytest.approx(0.25)
    assert result.train_loss == result.overfit_gap == 0.0


def test_no_persisted_scores_for_mismatched_or_missing_checkpoint(checkpoint):
    _save(winner=1, moveHistory=[_move()])
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    mismatch = checkpoint.with_name("mismatched.pt")
    torch.save({**artifact, "num_players": 3}, mismatch)
    for path in (mismatch, checkpoint.with_name("absent.pt")):
        assert holdout.evaluate_model_on_holdout(path, "square8", 2) is None
        assert holdout.evaluate_model_stratified(path, "square8", 2) == {}
    assert _counts() == (0, 0)


def test_only_score_valid_positions_with_the_matching_seat_and_geometry(checkpoint):
    moves = [
        None,
        {"player": 1, "state_before": {"board": {}}},
        {"player": 1, "boardState": {"rings": {"0,0": 1}}},
        _move(board=BoardType.HEX8),
        {**_move(), "player": 2},
        _move(),
        _move(2),
    ]
    _save(winner=1, moveHistory=moves)
    features, values = holdout.extract_positions_for_config("square8", 2, max_positions=1)
    assert values.tolist() == [1.0]
    np.testing.assert_array_equal(features[0], extract_features_from_gamestate(create_initial_state(), 1))
    phases = holdout.evaluate_model_stratified(checkpoint, "square8", 2, max_positions_per_phase=1)
    assert phases["opening"].num_samples == 1
    assert phases["opening"].loss == pytest.approx(0.25)


@pytest.mark.parametrize("outcome", [{}, {"winner": 3}, {"winner": True}, {"winner": None, "gameStatus": "active"}])
def test_unlabeled_games_do_not_become_draws(checkpoint, outcome):
    _save(moveHistory=[_move()], **outcome)
    assert holdout.extract_positions_for_config("square8", 2)[0].size == 0
    assert holdout.evaluate_model_on_holdout(checkpoint, "square8", 2) is None
    assert holdout.evaluate_model_stratified(checkpoint, "square8", 2) == {}
    assert _counts() == (0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sample", "baseline", "outcome"),
    [(False, None, "skipped"), (True, None, "skipped"), (True, 0.2, "passed"), (True, 0.05, "failed_overfit")],
)
async def test_only_report_a_comparison_when_both_losses_exist(
    checkpoint, sample, baseline, outcome, monkeypatch, capsys
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from scripts.unified_loop import promotion

    # Keep the evaluator real. Stub every external effect of its caller.
    if sample:
        _save(winner=1, moveHistory=[_move()])
    root = checkpoint.parent
    (root / "models").mkdir()
    (root / "models" / checkpoint.name).symlink_to(checkpoint)
    monkeypatch.setattr(promotion, "AI_SERVICE_ROOT", root)
    monkeypatch.setattr(promotion, "HAS_CLUSTER_MONITOR", False)
    monkeypatch.setattr(promotion, "HAS_PROMETHEUS", True)
    for name in ("HOLDOUT_LOSS", "HOLDOUT_OVERFIT_GAP", "HOLDOUT_EVALUATIONS", "PROMOTION_BLOCKED_OVERFIT"):
        monkeypatch.setattr(promotion, name, Mock())
    process = SimpleNamespace(returncode=1, communicate=AsyncMock(return_value=(b"", b"")))
    launch = AsyncMock(return_value=process)
    monkeypatch.setattr(promotion.asyncio, "create_subprocess_exec", launch)
    promoter = SimpleNamespace(
        event_bus=AsyncMock(), config=SimpleNamespace(elo_threshold=10, min_games=1), _emit_execution_metrics=Mock()
    )
    candidate = {"config": "square8_2p", "model_id": checkpoint.stem, "train_loss": baseline}
    await promotion.ModelPromoter.execute_promotion(promoter, candidate)
    promotion.HOLDOUT_EVALUATIONS.labels.assert_called_once_with(config="square8_2p", result=outcome)
    assert launch.await_count == int(outcome != "failed_overfit")
    message = capsys.readouterr().out
    assert ("Holdout validation PASSED" in message) == (outcome == "passed")
    assert "Holdout validation error" not in message
