"""The modes ``diverse`` and ``diverse-cpu``: who plays, repeatable draws, Descent's network.

No game is played here.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from app import main
from app.ai.neural_net import NeuralNetAI
from app.errors import NetworkRequiredError
from app.models import AIType, BoardType
from app.training import diverse_ai_config as mixes
from scripts import run_self_play_soak as soak

MODES = {"diverse": "GPU_OPTIMIZED_WEIGHTS", "diverse-cpu": "CPU_OPTIMIZED_WEIGHTS"}
SHARES = {
    "gumbel_mcts": 0.25, "descent": 0.15, "mcts": 0.12, "minimax": 0.12,
    "maxn": 0.11, "brs": 0.10, "heuristic": 0.10, "random": 0.05,
}


def _mix(mode):
    return {name: share for name, share in getattr(mixes, MODES[mode]).items() if share > 0}


@pytest.mark.parametrize("mode", MODES)
def test_every_player_in_the_mix_can_play(mode):
    refused = [name for name in _mix(mode) if AIType(name) not in main._PLAYABLE_AI_TYPES]
    assert not refused, f"{mode} names players that cannot play: {refused}"


@pytest.mark.parametrize("mode", MODES)
def test_both_modes_have_the_same_shares(mode):
    mix = _mix(mode)
    assert sum(mix.values()) == pytest.approx(1.0)
    if mode == "diverse":
        mix["minimax"] = mix.pop("gpu_minimax")
    assert mix == SHARES


@pytest.fixture
def built(monkeypatch):
    """Record what is asked for instead of building players."""
    calls = []

    def create(ai_type, player_number, config, board_type=None):
        calls.append((ai_type.value, player_number, config.rng_seed, config.num_players, board_type))
        return SimpleNamespace()

    monkeypatch.setattr(soak, "_create_ai_instance", create)
    monkeypatch.setattr(soak, "_require_descent_network", lambda *args: None)
    return calls


def _draw(built, seed, games=range(40), mode="diverse", seats=4):
    built.clear()
    for game in games:
        pool, info = soak._build_mixed_ai_pool(game, list(range(1, seats + 1)), mode, seed, BoardType.HEX8)
        assert list(pool) == list(range(1, seats + 1))
        assert [info[f"player_{s}_ai_type"] for s in pool] == [call[0] for call in built[-seats:]]
    return list(built)


@pytest.mark.parametrize("mode", MODES)
def test_the_seed_decides_the_draw(built, mode):
    first = _draw(built, 7, mode=mode)
    assert _draw(built, 7, mode=mode) == first
    assert _draw(built, 1007, mode=mode) != first
    # Game 5 is the same whether or not the games before it were drawn.
    assert _draw(built, 7, games=[5], mode=mode) == first[20:24]
    assert {call[0] for call in first} == set(_mix(mode))
    assert len({call[2] for call in first}) == len(first), "every seat has its own seed"


def test_seed_zero_counts_and_no_seed_gives_a_new_draw(built):
    assert _draw(built, 0) == _draw(built, 0)
    assert _draw(built, None) != _draw(built, None)


def test_the_draw_does_not_decide_the_random_opening(built):
    first_seats = _draw(built, 7, games=range(200), seats=2)[::2]
    # run_self_play_soak() picks the opening of game g with random.Random(seed + g).
    openings = [random.Random(7 + g).random() for g, call in enumerate(first_seats) if call[0] == "gumbel_mcts"]
    assert min(openings) < 0.25 and max(openings) > 0.75


@pytest.mark.parametrize("seats", [2, 3, 4])
def test_players_are_told_the_board_and_the_number_of_seats(built, seats):
    for _, _, _, num_players, board_type in _draw(built, 3, seats=seats):
        assert (num_players, board_type) == (seats, BoardType.HEX8)


@pytest.fixture
def only_descent(monkeypatch):
    for name in MODES.values():
        monkeypatch.setattr(mixes, name, {"descent": 1.0})
    monkeypatch.delenv("RINGRIFT_DISABLE_NEURAL_NET", raising=False)
    monkeypatch.delenv("RINGRIFT_REQUIRE_NEURAL_NET", raising=False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fault", [FileNotFoundError("no checkpoint"), RuntimeError("damaged file")])
def test_descent_stops_when_its_network_does_not_load(monkeypatch, only_descent, mode, fault):
    def load(self, board_type, num_players=None):
        raise fault

    monkeypatch.setattr(NeuralNetAI, "_ensure_model_initialized", load)
    with pytest.raises(NetworkRequiredError, match=f"descent.*{fault}"):
        soak._build_mixed_ai_pool(0, [1, 2], mode, 1, BoardType.SQUARE8)


def test_descent_stops_when_networks_are_switched_off(monkeypatch, only_descent):
    monkeypatch.setenv("RINGRIFT_DISABLE_NEURAL_NET", "1")
    with pytest.raises(NetworkRequiredError, match="descent has no network"):
        soak._build_mixed_ai_pool(0, [1, 2], "diverse", 1, BoardType.SQUARE8)


def test_descent_with_its_network_may_not_drop_it_later(monkeypatch, only_descent):
    loaded = []
    monkeypatch.setattr(
        NeuralNetAI,
        "_ensure_model_initialized",
        lambda self, board_type, num_players=None: loaded.append((board_type, num_players)),
    )
    pool, _ = soak._build_mixed_ai_pool(0, [1, 2, 3], "diverse", 1, BoardType.HEX8)
    assert loaded == [(BoardType.HEX8, 3)] * 3
    assert all(ai.require_neural_net for ai in pool.values())
