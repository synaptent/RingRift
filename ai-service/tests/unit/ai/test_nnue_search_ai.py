"""Tests for the NNUE search players (nnue_search_ai.py).

Mission 1221 brief 012. Each test pins one failure that made all four players
(NNUEGumbelAI, NNUEMCTSAI, NNUEBRSAI, NNUEMaxNAI) crash or play without NNUE:

* ``find_nnue_model`` imported ``find_canonical_model_path``, which never
  existed in ``app.models.discovery`` (ImportError on the first move).
* ``MaxNAI``/``BRSAI``/``MCTSAI`` were built with ``evaluator=``/``neural_net=``
  keywords their constructors do not have; ``GumbelMCTSAI`` with a signature
  that is not ``(player_number, config, board_type)``.
* The seat count was a constructor default (2/2/3/3) that was never corrected
  from the game; BRS/MaxN clamped it to >= 3, so 2p games got a 3p model.
* The adapter's policy rows were not probabilities, called a removed rules
  API and had no hex encoder.
* A missing model silently produced a heuristic player.

The tests that need real weights are skipped when ``models/nnue`` is absent.
"""

from __future__ import annotations

import numpy as np
import pytest

import app.ai.nnue_search_ai as nsa
from app.ai.nnue_search_ai import (
    NNUEBRSAI,
    NNUEMCTSAI,
    NNUEGumbelAI,
    NNUEMaxNAI,
    find_nnue_model,
    get_nnue_adapter,
)
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


def _state(board_type: BoardType, players: int):
    return create_initial_state(board_type=board_type, num_players=players)


def _cfg(difficulty: int = 3, think_time: int = 40) -> AIConfig:
    return AIConfig(difficulty=difficulty, think_time=think_time, rng_seed=5)


class _FakeScorer:
    """Stands in for a loaded checkpoint; records how it was asked."""

    instances: list[_FakeScorer] = []

    def __init__(self, model_path, board_type, num_players):
        self.board_type = board_type
        self.num_players = num_players
        self.rows = 0
        _FakeScorer.instances.append(self)

    def scores(self, state, players):
        self.rows += len(players)
        return {p: float(p) for p in players}


@pytest.fixture
def fake_scorer(monkeypatch, tmp_path):
    _FakeScorer.instances = []
    model = tmp_path / "nnue_fake.pt"
    model.write_bytes(b"x")
    monkeypatch.setattr(nsa, "NNUEScorer", _FakeScorer)
    monkeypatch.setattr(nsa, "_resolve_model_path", lambda bt, n, p: model)
    return _FakeScorer


# --- 1. the missing discovery helper ---------------------------------------


def test_find_nnue_model_uses_existing_api(monkeypatch, tmp_path):
    """Failed with ImportError: find_canonical_model_path before the fix."""
    (tmp_path / "nnue_hex8_2p.pt").write_bytes(b"x")
    (tmp_path / "nnue_hex8_3p.pt").write_bytes(b"x")

    def fake_path(board_type, num_players=2, *a, **k):
        return tmp_path / f"nnue_{board_type.value}_{num_players}p.pt"

    monkeypatch.setattr("app.ai.nnue.get_nnue_model_path", fake_path)
    assert find_nnue_model(BoardType.HEX8, 2) == tmp_path / "nnue_hex8_2p.pt"
    assert find_nnue_model("hex8", 3) == tmp_path / "nnue_hex8_3p.pt"
    assert find_nnue_model(BoardType.HEX8, 4) is None


def test_find_nnue_model_canonical_alias(monkeypatch, tmp_path):
    (tmp_path / "nnue_canonical_square8_2p.pt").write_bytes(b"x")
    monkeypatch.setattr(
        "app.ai.nnue.get_nnue_model_path",
        lambda bt, n=2, *a, **k: tmp_path / f"nnue_{bt.value}_{n}p.pt",
    )
    assert find_nnue_model(BoardType.SQUARE8, 2) == tmp_path / "nnue_canonical_square8_2p.pt"


# --- 2. missing weights are loud ---------------------------------------------


def test_get_adapter_without_model_raises(monkeypatch):
    monkeypatch.setattr(nsa, "find_nnue_model", lambda bt, n: None)
    with pytest.raises(FileNotFoundError):
        get_nnue_adapter(BoardType.SQUARE8, 2)


def test_missing_model_strict_raises_at_construction(monkeypatch):
    monkeypatch.setattr(nsa, "find_nnue_model", lambda bt, n: None)
    with pytest.raises(FileNotFoundError):
        NNUEMaxNAI(1, _cfg(), board_type=BoardType.HEX8, num_players=3, strict=True)


@pytest.mark.parametrize("cls", [NNUEGumbelAI, NNUEMCTSAI, NNUEBRSAI, NNUEMaxNAI])
def test_missing_model_falls_back_loudly(monkeypatch, caplog, cls):
    """Documented fallback: warning + heuristic search, visible on the player."""
    monkeypatch.setattr(nsa, "find_nnue_model", lambda bt, n: None)
    state = _state(BoardType.SQUARE8, 2)
    ai = cls(1, _cfg(difficulty=2, think_time=30))
    with caplog.at_level("WARNING"):
        move = ai.select_move(state)
    assert move is not None
    assert ai.using_heuristic_fallback is True
    assert any("falling back to heuristic" in r.getMessage() for r in caplog.records)


def test_corrupt_model_is_not_a_fallback(tmp_path):
    """An existing but unusable checkpoint raises; it must not become a heuristic player."""
    bad = tmp_path / "nnue_square8_2p.pt"
    bad.write_bytes(b"not a checkpoint")
    ai = NNUEMaxNAI(1, _cfg(), model_path=bad)
    with pytest.raises(Exception) as err:
        ai.select_move(_state(BoardType.SQUARE8, 2))
    assert not isinstance(err.value, FileNotFoundError)


# --- 3. board and seat count come from the game --------------------------------


@pytest.mark.parametrize(
    "cls,attr",
    [(NNUEMaxNAI, "_maxn_ai"), (NNUEBRSAI, "_brs_ai")],
)
@pytest.mark.parametrize("board_type,players", [
    (BoardType.SQUARE8, 2), (BoardType.HEX8, 4), (BoardType.SQUARE8, 3),
])
def test_multiplayer_search_uses_real_board_and_seats(fake_scorer, cls, attr, board_type, players):
    """Seats were a constructor default (and clamped to >= 3), the board square8."""
    state = _state(board_type, players)
    ai = cls(1, _cfg())  # factory-style construction: no board, no seat count
    move = ai.select_move(state)
    assert move is not None
    (scorer,) = fake_scorer.instances
    assert (scorer.board_type, scorer.num_players) == (board_type, players)
    assert scorer.rows > 0, "NNUE scorer was never used"
    assert getattr(ai, attr).use_neural_net is True


def test_state_overrides_constructor_defaults_and_rebuilds(fake_scorer):
    ai = NNUEMaxNAI(1, _cfg(), board_type=BoardType.SQUARE8, num_players=3)
    ai.select_move(_state(BoardType.HEX8, 4))
    ai.select_move(_state(BoardType.SQUARE8, 2))
    assert [(s.board_type, s.num_players) for s in fake_scorer.instances] == [
        (BoardType.HEX8, 4), (BoardType.SQUARE8, 2),
    ]


# --- 4. Gumbel / MCTS constructors ---------------------------------------------


class _FakeAdapter:
    board_type = BoardType.HEX8

    def __init__(self):
        self.calls = 0

    def evaluate_batch(self, states, value_head=None):
        self.calls += 1
        return [0.0] * len(states), np.zeros((len(states), 1), dtype=np.float32)


def test_gumbel_built_with_real_constructor_and_adapter(monkeypatch):
    """GumbelMCTSAI(neural_net=..., simulation_budget=...) raised TypeError."""
    import app.ai.gumbel_mcts_ai as gumbel_mod

    def fail_if_cnn_loaded(*args, **kwargs):
        raise AssertionError("NNUEGumbelAI should inject adapter without eager CNN load")

    monkeypatch.setattr(gumbel_mod, "NeuralNetAI", fail_if_cnn_loaded)
    adapter = _FakeAdapter()
    monkeypatch.setattr(nsa, "get_nnue_adapter", lambda board_type, num_players, model_path=None: adapter)
    state = _state(BoardType.HEX8, 2)
    ai = NNUEGumbelAI(1, _cfg(difficulty=5))
    ai._ensure_initialized(state)
    inner = ai._gumbel_ai
    assert inner.board_type == BoardType.HEX8
    assert inner.neural_net is adapter
    assert inner.simulation_budget == 64
    assert inner.num_sampled_actions == 6
    assert inner.player_number == 1


def test_mcts_built_with_real_constructor_and_adapter(monkeypatch):
    """MCTSAI(..., neural_net=...) raised TypeError."""
    adapter = _FakeAdapter()
    monkeypatch.setattr(nsa, "get_nnue_adapter", lambda board_type, num_players, model_path=None: adapter)
    ai = NNUEMCTSAI(2, _cfg())
    ai._ensure_initialized(_state(BoardType.SQUARE8, 3))
    assert ai._mcts_ai.neural_net is adapter
    assert ai._mcts_ai.player_number == 2


# --- 5. adapter output matches what search consumes ------------------------------


def test_adapter_policy_rows_are_probabilities_with_current_engine_api():
    """Rows were clipped logits (rejected by legal_priors) via a removed GameEngine API."""
    import torch

    from app.ai.canonical_move_encoding import get_encoder_for_board
    from app.ai.nnue import RingRiftNNUE

    torch.manual_seed(0)
    for board_type in (BoardType.SQUARE8, BoardType.HEX8):
        model = RingRiftNNUE(board_type=board_type).eval()
        adapter = nsa._NNUEValueAdapter(model, board_type, 2)
        state = _state(board_type, 2)
        values, policy = adapter.evaluate_batch([state])
        assert len(values) == 1 and policy.shape[0] == 1
        row = policy[0]
        assert row.min() >= 0.0 and 0.0 < row.max() <= 1.0
        assert abs(float(row.sum()) - 1.0) < 1e-4
        if board_type == BoardType.HEX8:
            assert row.shape[0] == get_encoder_for_board(board_type).policy_size
        from app.ai.legal_priors import project_policy

        moves = adapter._legal_moves(state)
        prior = project_policy(row, moves, state.board, adapter)
        assert prior.source == "network", prior.source


# --- 6. end to end with the shipped weights (skipped without them) ---------------


def _have(board_type: BoardType, players: int) -> bool:
    try:
        return find_nnue_model(board_type, players) is not None
    except (ImportError, OSError, ValueError):
        return False


@pytest.mark.skipif(not _have(BoardType.HEX8, 4), reason="no shipped NNUE weights")
@pytest.mark.parametrize("cls", [NNUEGumbelAI, NNUEMCTSAI, NNUEBRSAI, NNUEMaxNAI])
@pytest.mark.parametrize("board_type,players", [(BoardType.HEX8, 2), (BoardType.HEX8, 4)])
def test_every_player_plays_a_legal_move_with_nnue(cls, board_type, players):
    from app.ai.mcts_tree import _move_key
    from app.game_engine import GameEngine

    state = _state(board_type, players)
    ai = cls(1, _cfg(difficulty=3, think_time=40))
    move = ai.select_move(state)
    legal = {_move_key(m) for m in GameEngine.get_valid_moves(state, state.current_player)}
    assert _move_key(move) in legal
    assert ai.using_heuristic_fallback is False


def test_adapter_prior_scores_children_from_the_mover_seat(monkeypatch):
    """Children were scored for their own side to move (value_head=None), so on a
    turn-ending move the prior favoured the next player's best move."""
    import torch

    from app.ai.nnue import RingRiftNNUE
    from app.game_engine import GameEngine

    torch.manual_seed(0)
    model = RingRiftNNUE(board_type=BoardType.SQUARE8).eval()
    adapter = nsa._NNUEValueAdapter(model, BoardType.SQUARE8, 2)
    seen = []
    orig = adapter._evaluate_values

    def spy(states, value_head=None):
        seen.append((value_head, [s.current_player for s in states]))
        return orig(states, value_head)

    monkeypatch.setattr(adapter, "_evaluate_values", spy)
    import random

    from app.training.env import RingRiftEnv

    rng = random.Random(0)
    env = RingRiftEnv(BoardType.SQUARE8, num_players=2)
    state = env.reset(seed=0)
    for _ in range(120):  # walk to a position with a turn-ending move
        moves = adapter._legal_moves(state)
        if not moves:
            break
        kids = [GameEngine.apply_move(state, m) for m in moves]
        if len(moves) >= 2 and any(k.current_player != state.current_player for k in kids):
            break
        state, *_ = env.step(rng.choice(moves))
    else:
        pytest.fail("no turn-ending decision reached")
    assert any(k.current_player != state.current_player for k in kids)
    seen.clear()
    adapter.evaluate_batch([state])
    child_calls = seen[1:]
    assert child_calls and all(vh == state.current_player for vh, _ in child_calls)


# --- 6. a failed rebuild must not leave a half-built player (review 1220) ----------


def _inner_select_move_target(cls):
    from app.ai.gumbel_mcts_ai import GumbelMCTSAI
    from app.ai.maxn_ai import BRSAI, MaxNAI
    from app.ai.mcts_ai import MCTSAI

    return {
        NNUEGumbelAI: (GumbelMCTSAI, "_gumbel_ai"),
        NNUEMCTSAI: (MCTSAI, "_mcts_ai"),
        NNUEBRSAI: (BRSAI, "_brs_ai"),
        NNUEMaxNAI: (MaxNAI, "_maxn_ai"),
    }[cls]


@pytest.mark.parametrize("cls", [NNUEGumbelAI, NNUEMCTSAI, NNUEBRSAI, NNUEMaxNAI])
@pytest.mark.parametrize("failure", ["corrupt", "strict_missing"])
def test_failed_rebuild_keeps_or_restores_working_engine(monkeypatch, tmp_path, cls, failure):
    """A -> failing B (caught) -> A again.

    On 78dae9424 ``_build`` cleared the inner engine before failing while
    ``_init_key`` still named A, so A silently played heuristic (Gumbel) or
    called ``None.select_move`` (MCTS, BRS, MaxN).
    """
    model = tmp_path / "nnue_fake.pt"
    model.write_bytes(b"x")
    a_state = _state(BoardType.SQUARE8, 2)
    b_state = _state(BoardType.HEX8, 2)

    def boom(board_type):
        if failure == "corrupt":
            raise ValueError("corrupt NNUE checkpoint")
        raise FileNotFoundError("NNUE model not found")

    def resolve(bt, n, p):
        if bt == BoardType.HEX8 and failure == "strict_missing":
            boom(bt)
        return model

    def scorer(path, bt, n):
        if bt == BoardType.HEX8:
            boom(bt)
        return _FakeScorer(path, bt, n)

    def adapter(board_type, num_players, model_path=None):
        if board_type == BoardType.HEX8:
            boom(board_type)
        return _FakeAdapter()

    monkeypatch.setattr(nsa, "_resolve_model_path", resolve)
    monkeypatch.setattr(nsa, "NNUEScorer", scorer)
    monkeypatch.setattr(nsa, "get_nnue_adapter", adapter)

    base, attr = _inner_select_move_target(cls)
    sentinel = object()
    calls = []

    def fake_select_move(self, state):
        calls.append(state)
        return sentinel

    monkeypatch.setattr(base, "select_move", fake_select_move)

    ai = cls(1, _cfg(), strict=True)

    def no_heuristic():
        raise AssertionError("silently played heuristic in strict mode")

    monkeypatch.setattr(ai, "_heuristic", no_heuristic)

    assert ai.select_move(a_state) is sentinel
    assert getattr(ai, attr) is not None and not ai.using_heuristic_fallback

    expected = ValueError if failure == "corrupt" else FileNotFoundError
    with pytest.raises(expected):
        ai.select_move(b_state)

    # No half-built state: engine present, flag clean, key still A.
    assert getattr(ai, attr) is not None
    assert not ai.using_heuristic_fallback

    calls.clear()
    assert ai.select_move(a_state) is sentinel  # real engine, not None / heuristic
    assert calls == [a_state]
    assert not ai.using_heuristic_fallback


@pytest.mark.parametrize("cls", [NNUEGumbelAI, NNUEMCTSAI, NNUEBRSAI, NNUEMaxNAI])
def test_failed_first_build_is_retried_not_cached(monkeypatch, tmp_path, cls):
    """A failed first build leaves the player uninitialised, so the next call retries."""
    model = tmp_path / "nnue_fake.pt"
    model.write_bytes(b"x")
    fail = {"on": True}

    def scorer(path, bt, n):
        if fail["on"]:
            raise ValueError("corrupt NNUE checkpoint")
        return _FakeScorer(path, bt, n)

    def adapter(board_type, num_players, model_path=None):
        if fail["on"]:
            raise ValueError("corrupt NNUE checkpoint")
        return _FakeAdapter()

    monkeypatch.setattr(nsa, "_resolve_model_path", lambda bt, n, p: model)
    monkeypatch.setattr(nsa, "NNUEScorer", scorer)
    monkeypatch.setattr(nsa, "get_nnue_adapter", adapter)
    base, attr = _inner_select_move_target(cls)
    monkeypatch.setattr(base, "select_move", lambda self, state: "ok")
    ai = cls(1, _cfg(), strict=True)
    state = _state(BoardType.SQUARE8, 2)
    with pytest.raises(ValueError):
        ai.select_move(state)
    assert getattr(ai, attr) is None
    fail["on"] = False
    assert ai.select_move(state) == "ok"
    assert getattr(ai, attr) is not None
