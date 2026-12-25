"""Quality weighting must preserve the active-seat MSE on a uniform batch."""

import ast
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def loss_parts():
    # The quality calculation is inline. Execute its actual branch without
    # importing the training runtime or starting a model, loader or optimizer.
    app = Path(__file__).resolve().parents[3] / "app"
    source = app / "training/train.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    (branch,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "quality_trainer is not None"
    )
    quality = compile(ast.Module(body=[branch], type_ignores=[]), str(source), "exec")
    ordinary = run_path(str(app / "ai/neural_losses.py"))["multi_player_value_loss"]
    weighted = run_path(str(app / "training/game_split.py"))["weighted_value_loss"]
    rating = run_path(str(app / "training/quality_weighted_loss.py"))
    return ordinary, weighted, rating, quality


@pytest.mark.parametrize(
    ("players", "prediction", "target", "expected"),
    [
        pytest.param(2, [1, -1, 1, -1], [1, -1, 0, 0], 0, id="two-ignore-p3-p4"),
        pytest.param(3, [1, 0, -1, 0], [1, 0, -1, 0], 0, id="three-exact"),
        pytest.param(3, [1, 0, -1, 1], [1, 0, -1, 0], 0, id="three-ignore-p4"),
        pytest.param(3, [-1, 0, -1, 0], [1, 0, -1, 0], 4 / 3, id="three-count-p1"),
        pytest.param(3, [1, 0, -1], [1, 0, -1, 0], 0, id="three-short-head"),
        pytest.param(4, [1, 0, -1, 1], [1, 0, -1, 0], 1 / 4, id="four-count-p4"),
    ],
)
def test_quality_value_loss_uses_active_seats(loss_parts, players, prediction, target, expected):
    ordinary, weighted, rating, quality = loss_parts
    # Two identical rows keep the production weight standard deviation defined.
    pred = torch.tensor([prediction] * 2, dtype=torch.float32)
    truth = torch.tensor([target] * 2, dtype=torch.float32)
    seats = torch.full((2,), players)
    weights = torch.ones(2)
    assert ordinary(pred, truth, seats).item() == pytest.approx(expected)
    assert weighted(pred, truth, weights, multi_player=True, num_players=seats).item() == pytest.approx(expected)

    scope = {
        "torch": torch,
        "multi_player_value_loss": ordinary,
        "weighted_value_loss": weighted,
        "policy_target_quality": rating["policy_target_quality"],
        "quality_sample_weights": rating["quality_sample_weights"],
        "value_pred": pred,
        "value_targets": truth,
        "effective_num_players": seats,
        "use_multi_player_loss": True,
        "batch_value_weights": weights,
        "policy_targets": torch.ones(2, 1),
        "policy_log_probs": torch.zeros(2, 1),
        "quality_trainer": SimpleNamespace(
            ranking_weight=0, quality_weight=0.5, min_quality_weight=0.2, quality_stats={}
        ),
    }
    exec(quality, scope)
    assert scope["value_loss"].item() == pytest.approx(expected)


@pytest.mark.parametrize(
    ("values", "weights"),
    [
        ([1.0, -1.0], [1.5, 0.5]),
        ([[1.0], [-1.0]], [1.5, 0.5]),
        ([[1, -1, 0, 0], [0, 1, -1, 0]], [1.0, 1.0]),
        ([[1, 1 / 3, -1, -1 / 3], [-1, -1 / 3, 1, 1 / 3]], [1.0, 1.0]),
    ],
)
def test_outcome_weight_requires_an_actor_relative_value(values, weights):
    source = Path(__file__).resolve().parents[3] / "app/training/train.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    (branch,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "enable_outcome_weighted_policy and outcome_weight_scale > 0"
    )
    scope = {
        "torch": torch,
        "enable_outcome_weighted_policy": True,
        "outcome_weight_scale": 0.5,
        "value_targets": torch.tensor(values, dtype=torch.float32),
        "policy_targets": torch.ones(2, 1),
        "policy_log_probs": -torch.ones(2, 1),
    }
    exec(compile(ast.Module(body=[branch], type_ignores=[]), str(source), "exec"), scope)
    torch.testing.assert_close(scope["outcome_weights"], torch.tensor(weights))
