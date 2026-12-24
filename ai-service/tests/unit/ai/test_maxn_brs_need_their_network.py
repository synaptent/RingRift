"""MaxN and BRS must have the network a script asks for, or stop.

With 3 or 4 players they used to build a network with random weights and play
with it under the name of the requested one. Only the live service keeps that
behaviour, until its owner decides otherwise; no script may reach it.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import pytest
import torch

from app.ai import nnue as nnue_mod
from app.ai.factory import AIFactory
from app.ai.harness.base_harness import HarnessType
from app.ai.harness.harness_registry import create_harness
from app.ai.maxn_ai import BRSAI, MaxNAI, NetworkRequiredError
from app.main import _create_ai_for_request, _create_ai_instance
from app.models import AIConfig, AIType, BoardType
from app.training.initial_state import create_initial_state

SQ8 = BoardType.SQUARE8
AI_SERVICE = Path(__file__).resolve().parents[3]
PLAYERS = [(MaxNAI, AIType.MAXN, HarnessType.MAXN), (BRSAI, AIType.BRS, HarnessType.BRS)]


def _save(path: Path, seats: int = 3, board: BoardType = SQ8, bias: float | None = None) -> Path:
    model = nnue_mod.MultiPlayerNNUE(num_players=seats, board_type=board, hidden_dim=64, num_hidden_layers=1)
    if bias is not None:
        with torch.no_grad():
            model.output.bias.fill_(bias)
    torch.save({"model_state_dict": model.state_dict(), "hidden_dim": 64, "num_hidden_layers": 1}, path)
    return path


def _config(**kwargs) -> AIConfig:
    return AIConfig(**{"difficulty": 5, "think_time": 50, "use_neural_net": True, **kwargs})


@pytest.fixture(autouse=True)
def default_file(monkeypatch, tmp_path):
    """The board's default network file; tests that need it write it."""
    monkeypatch.delenv("RINGRIFT_MAXN_LOAD_TRAINED_NNUE", raising=False)
    path = tmp_path / "models" / "nnue_square8_3p.pt"
    path.parent.mkdir()
    monkeypatch.setattr(
        nnue_mod, "get_nnue_model_path",
        lambda board, seats=2, model_id=None, **kw: path.parent / (model_id or f"nnue_{board.value}_{seats}p.pt"),
    )
    return path


@pytest.fixture
def built(monkeypatch):
    """Networks that were built and never given weights from a file."""
    from app.ai.nnue_policy import RingRiftNNUEWithPolicy

    untrained: list[object] = []
    for cls in (nnue_mod.MultiPlayerNNUE, RingRiftNNUEWithPolicy):
        def init(self, *args, _original=cls.__init__, **kwargs):
            _original(self, *args, **kwargs)
            untrained.append(self)

        def load(self, *args, _original=cls.load_state_dict, **kwargs):
            result = _original(self, *args, **kwargs)
            untrained[:] = [m for m in untrained if m is not self]
            return result

        monkeypatch.setattr(cls, "__init__", init)
        monkeypatch.setattr(cls, "load_state_dict", load)
    return untrained


def _from_class(cls, ai_type, harness, seats, name):
    return cls(1, _config(nn_model_id=name)).select_move


def _from_main(cls, ai_type, harness, seats, name):
    return _create_ai_instance(ai_type, 1, _config(nn_model_id=name), board_type=SQ8).select_move


def _from_factory(cls, ai_type, harness, seats, name):
    return AIFactory.create(ai_type, 1, _config(nn_model_id=name)).select_move


def _from_harness(cls, ai_type, harness, seats, name):
    player = create_harness(
        harness, model_path=name or "nnue_square8_3p.pt", board_type=SQ8, num_players=seats, think_time_ms=50
    )
    return lambda state: player.evaluate(state, 1)[0]


BUILDERS = [_from_class, _from_main, _from_factory, _from_harness]


@pytest.mark.parametrize("seats", [3, 4])
@pytest.mark.parametrize("player", PLAYERS, ids=["maxn", "brs"])
@pytest.mark.parametrize("build", BUILDERS)
class TestEveryScriptPath:
    def test_stops_without_a_file(self, build, player, seats, built):
        move = build(*player, seats, None)
        state = create_initial_state(SQ8, num_players=seats)
        for _ in range(2):  # a caller that tries again must not get a move either
            with pytest.raises(NetworkRequiredError, match="cannot play without it"):
                move(state)
        assert built == []

    def test_stops_when_the_named_file_is_missing(self, build, player, seats, built, default_file, tmp_path):
        """The board's default network must not stand in for the named one."""
        _save(default_file.with_name(f"nnue_square8_{seats}p.pt"), seats)
        built.clear()
        with pytest.raises(NetworkRequiredError, match="nnue_other"):
            build(*player, seats, str(tmp_path / "nnue_other.pt"))(create_initial_state(SQ8, num_players=seats))
        assert built == []

    def test_plays_with_the_named_file(self, build, player, seats, built, tmp_path):
        named = _save(tmp_path / "nnue_named.pt", seats)
        built.clear()
        assert build(*player, seats, str(named))(create_initial_state(SQ8, num_players=seats)) is not None
        assert built == []


@pytest.mark.parametrize("level", [6, 7, 8, 9, 10])
@pytest.mark.parametrize("seats", [3, 4])
def test_levels_of_the_factory_stop_without_a_file(level, seats, built):
    ai = AIFactory.create_from_difficulty(level, 1, num_players=seats)
    assert isinstance(ai, MaxNAI)
    with pytest.raises(NetworkRequiredError):
        ai.select_move(create_initial_state(SQ8, num_players=seats))
    assert built == []


@pytest.mark.parametrize("cls", [MaxNAI, BRSAI])
class TestTheFile:
    def _play(self, cls, seats=3, **config):
        ai = cls(1, _config(**config))
        ai.select_move(create_initial_state(SQ8, num_players=seats))
        return ai

    def test_named_file_beats_the_default(self, cls, default_file, tmp_path):
        _save(default_file, bias=0.0)
        named = _save(tmp_path / "nnue_named.pt", bias=2.0)
        assert self._play(cls, nn_model_id=str(named))._multi_player_nnue.output.bias.tolist() == [2.0] * 3

    def test_name_without_a_folder_is_looked_up(self, cls, default_file):
        _save(default_file.with_name("nnue_mine.pt"), bias=2.0)
        assert self._play(cls, nn_model_id="nnue_mine.pt")._multi_player_nnue.output.bias.tolist() == [2.0] * 3

    @pytest.mark.parametrize("fault", ["damaged", "empty", "seats", "board", "nan", "checksum"])
    def test_wrong_file_stops(self, cls, fault, default_file):
        _save(
            default_file,
            seats=4 if fault == "seats" else 3,
            board=BoardType.SQUARE19 if fault == "board" else SQ8,
            bias=float("nan") if fault == "nan" else None,
        )
        if fault in ("damaged", "empty"):
            default_file.write_bytes(b"" if fault == "empty" else b"not a network")
        if fault == "checksum":
            Path(f"{default_file}.sha256").write_text("0" * 64 + "\n")
        with pytest.raises(NetworkRequiredError):
            self._play(cls)

    def test_blocked_file_stops(self, cls, default_file, monkeypatch):
        from app.ai import serving_checkpoint

        digest = serving_checkpoint.checkpoint_digest(_save(default_file))
        monkeypatch.setattr(serving_checkpoint, "QUARANTINED", frozenset({digest}))
        with pytest.raises(NetworkRequiredError, match="blocked"):
            self._play(cls)

    def test_random_weights_setting_is_ignored(self, cls, built):
        with pytest.raises(NetworkRequiredError):
            self._play(cls, allow_fresh_weights=True)
        assert built == []

    @pytest.mark.parametrize("seats", [2, 3])
    def test_missing_full_network_stops(self, cls, seats, tmp_path, built):
        with pytest.raises(NetworkRequiredError):
            self._play(cls, seats, nn_model_id=str(tmp_path / "no_such_net.pth"), allow_fresh_weights=True)
        assert built == []

    @pytest.mark.parametrize("value", [float("nan"), None])
    def test_failing_evaluation_stops(self, cls, value, default_file, monkeypatch):
        """It used to go on with the hand-written evaluation."""
        _save(default_file)

        def broken(self, features):
            if value is None:
                raise RuntimeError("broken")
            return torch.full((features.shape[0], self.num_players), value)

        monkeypatch.setattr(nnue_mod.MultiPlayerNNUE, "forward", broken)
        with pytest.raises(NetworkRequiredError):
            self._play(cls)

    def test_without_a_network_nothing_is_needed(self, cls, built):
        ai = cls(1, _config(use_neural_net=False))
        assert ai.select_move(create_initial_state(SQ8, num_players=3)) is not None
        assert built == []


class _FullNetwork:
    """One value per seat: seat 1 0.1, seat 2 0.2, seat 3 0.3."""

    per_player_value_heads_trained = True

    def evaluate_batch(self, states, value_head=None):
        return [((value_head or 0) + 1) / 10] * len(states), None


def test_full_network_with_seat_values_is_read_per_seat():
    from app.rules.mutable_state import MutableGameState

    state = MutableGameState.from_immutable(create_initial_state(SQ8, num_players=3))
    maxn, brs = MaxNAI(2, _config()), BRSAI(2, _config())
    for ai in (maxn, brs):
        ai._neural_net, ai._nn_initialized, ai._num_players = _FullNetwork(), True, 3
    assert maxn._evaluate_all_players_nn(state) == pytest.approx({1: 10.0, 2: 20.0, 3: 30.0})
    assert brs._evaluate_for_me_nn(state) == pytest.approx(20.0)


def _position(seats: int):
    """Not the start: every seat has placed rings and it is seat 2's turn."""
    from app.game_engine import GameEngine
    from app.rules.mutable_state import MutableGameState

    state = create_initial_state(SQ8, num_players=seats)
    rng = random.Random(seats)
    while len(state.move_history) < 6 * seats or state.current_player != 2:
        moves = GameEngine.get_valid_moves(state, state.current_player)
        move = rng.choice(moves) if moves else GameEngine.synthesize_bookkeeping_move(
            GameEngine.get_phase_requirement(state, state.current_player), state
        )
        state = GameEngine.apply_move(state, move)
    return state, MutableGameState.from_immutable(state)


def _asked_from(model, state, seat: int):
    return model.forward_single(nnue_mod.extract_features_from_gamestate(state, seat)) * 100.0


def _pair(path: Path, seats: int, live: bool = False):
    """MaxN and BRS, both for seat 1, with this network."""
    model = nnue_mod.MultiPlayerNNUE.from_checkpoint(str(path), board_type=SQ8, num_players=seats)
    pair = MaxNAI(1, _config()), BRSAI(1, _config())
    for ai in pair:
        ai._multi_player_nnue, ai._nn_initialized, ai._num_players = model, True, seats
        ai.require_trained_network = not live
    return model, *pair


@pytest.mark.parametrize("seats", [3, 4])
class TestTheNNUEIsAskedFromEverySeat:
    """All outputs of one pass belong to the seat the position was encoded for."""

    def test_each_seat_gets_its_own_value(self, seats, tmp_path):
        model, maxn, brs = _pair(_save(tmp_path / "nnue.pt", seats), seats)
        state, mutable = _position(seats)
        own = {seat: float(_asked_from(model, state, seat).mean()) for seat in range(1, seats + 1)}
        assert len({round(v, 3) for v in own.values()}) == seats  # the seats do differ
        assert maxn._evaluate_all_players(mutable) == pytest.approx(own, abs=1e-3)
        assert brs._evaluate_for_me(mutable) == pytest.approx(own[1], abs=1e-3)  # seat 2 is to move

    @pytest.mark.parametrize("left", [False, True])
    def test_only_a_player_who_left_has_lost(self, seats, left, tmp_path):
        """A player without rings can still win, for example by territory."""
        from datetime import datetime

        from app.models import Move, MoveType
        from app.rules.mutable_state import MutableGameState
        from app.rules.recorded_departure import apply_recorded_departure

        model, maxn, brs = _pair(_save(tmp_path / "nnue.pt", seats), seats)
        state = create_initial_state(SQ8, num_players=seats)
        if left:
            state.rules_options = {"departureProtocol": "play-on-v1"}
            state = apply_recorded_departure(
                state, Move(id="r", type=MoveType.RESIGN, player=1, timestamp=datetime(2026, 12, 24), move_number=1)
            )
        else:
            state.players[0].rings_in_hand = 0
        assert state.game_status == "active" and state.players[0].rings_in_hand == 0
        expected = {seat: float(_asked_from(model, state, seat).mean()) for seat in range(1, seats + 1)}
        if left:
            expected[1] = -100000.0
        mutable = MutableGameState.from_immutable(state)
        assert maxn._evaluate_all_players(mutable) == pytest.approx(expected, abs=1e-3)
        assert brs._evaluate_for_me(mutable) == pytest.approx(expected[1], abs=1e-3)

    def test_live_service_still_asks_once(self, seats, tmp_path):
        """Changing this needs the owner's decision (23 December 2026)."""
        model, maxn, brs = _pair(_save(tmp_path / "nnue.pt", seats), seats, live=True)
        state, mutable = _position(seats)
        once = [float(v) for v in _asked_from(model, state, state.current_player)]
        assert maxn._evaluate_all_players(mutable) == pytest.approx(dict(enumerate(once, 1)), abs=1e-3)
        assert brs._evaluate_for_me(mutable) == pytest.approx(once[0], abs=1e-3)


class _ScalarNetwork:
    """A full network: one value, for the player to move."""

    def evaluate_batch(self, states, value_head=None):
        return [0.4] * len(states), None


@pytest.mark.parametrize("live", [False, True])
def test_two_players_are_read_as_before(live):
    _, mutable = _position(2)
    maxn, brs = MaxNAI(1, _config()), BRSAI(1, _config())
    for ai in (maxn, brs):
        ai._neural_net, ai._nn_initialized, ai._num_players = _ScalarNetwork(), True, 2
        ai.require_trained_network = not live
    assert maxn._evaluate_all_players(mutable) == pytest.approx({1: -40.0, 2: 40.0})
    assert brs._evaluate_for_me(mutable) == pytest.approx(-40.0)


@pytest.mark.parametrize("ai_type", [AIType.MAXN, AIType.BRS])
def test_live_service_is_unchanged(ai_type, built):
    """Changing this needs the owner's decision (23 December 2026)."""
    ai = _create_ai_for_request(ai_type, 1, _config(), SQ8)
    assert ai.select_move(create_initial_state(SQ8, num_players=3)) is not None
    assert built == [ai._multi_player_nnue]


def test_only_the_live_service_may_switch_the_rule_off():
    found = [
        str(path.relative_to(AI_SERVICE))
        for folder in ("app", "scripts")
        for path in (AI_SERVICE / folder).rglob("*.py")
        if re.search(r"require_trained_network\W+(=\s*)?(False|0)\b", path.read_text(encoding="utf-8", errors="ignore"))
    ]
    assert sorted(found) == ["app/ai/maxn_ai.py", "app/main.py"]  # the first only explains it
