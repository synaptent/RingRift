"""Minimax's NNUE evaluator runs on CPU by default.

It evaluates one position at a time; on Apple MPS that was about 8x slower
than CPU (205 vs 1,654 evaluations/s) and level 4 ran ~3x over its budget.
"""

from app.ai.nnue import NNUEEvaluator, load_nnue_model
from app.models import BoardType


def test_evaluator_defaults_to_cpu(monkeypatch):
    monkeypatch.delenv("RINGRIFT_NNUE_EVAL_DEVICE", raising=False)
    ev = NNUEEvaluator(BoardType.SQUARE8, player_number=1, num_players=2, allow_fresh=True)
    assert ev.model is not None
    assert next(ev.model.parameters()).device.type == "cpu"


def test_cache_does_not_share_one_module_across_devices():
    a = load_nnue_model(BoardType.SQUARE8, 2, device="cpu", allow_fresh=True)
    b = load_nnue_model(BoardType.SQUARE8, 2, device="meta", allow_fresh=True)
    assert a is not b
    assert next(a.parameters()).device.type == "cpu"
