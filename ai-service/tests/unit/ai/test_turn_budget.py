"""Search clocks belong to one game, one seat and one whole turn."""

from types import SimpleNamespace

import pytest

from app.ai.turn_budget import TurnBudget, active_deadline
from app.models import GamePhase


def position(phase=GamePhase.RING_PLACEMENT, seat=1, game="fixture"):
    return SimpleNamespace(id=game, current_player=seat, current_phase=phase)


def test_same_deadline_across_placement_movement_and_reward():
    now = [1.0]
    clock = TurnBudget(position(), 10000, now=lambda: now[0])
    config = SimpleNamespace(think_time=16000)
    allowances = []
    for phase, duration in [
        (GamePhase.RING_PLACEMENT, 4.0),
        (GamePhase.MOVEMENT, 4.5),
        (GamePhase.LINE_PROCESSING, 1.0),
    ]:
        with clock.decision(position(phase), config):
            allowances.append(config.think_time)
            assert now[0] < active_deadline() <= 11.0
            now[0] += duration
        assert active_deadline() is None
        assert config.think_time == 16000
    assert 3000 <= allowances[0] <= 5000
    assert 3000 <= allowances[1] <= 6000
    assert 0 < allowances[2] <= 1500
    assert clock.remaining_ms() == 500


def test_timeout_before_and_during_decision_restores_cached_config():
    now = [1.0]
    clock = TurnBudget(position(), 1000, now=lambda: now[0])
    config = SimpleNamespace(think_time=9600)
    with pytest.raises(TimeoutError):
        with clock.decision(position(), config):
            now[0] = 2.1
    assert config.think_time == 9600
    assert active_deadline() is None
    with pytest.raises(TimeoutError):
        with clock.decision(position(GamePhase.MOVEMENT), config):
            pytest.fail("a new phase must not reset the clock")


def test_no_cross_game_or_cross_seat_reuse():
    clock = TurnBudget(position(), 1000)
    for bad in (position(seat=2), position(game="other")):
        with pytest.raises(ValueError):
            with clock.decision(bad, SimpleNamespace(think_time=500)):
                pytest.fail("wrong owner")
    with pytest.raises(ValueError):
        TurnBudget(position(), 0)


@pytest.mark.parametrize("choices", [
    [GamePhase.CAPTURE] + [GamePhase.CHAIN_CAPTURE] * 3,
    [GamePhase.LINE_PROCESSING] + [GamePhase.TERRITORY_PROCESSING] * 3,
])
def test_six_decision_turn_can_pay_for_actual_search_overhead(choices):
    # Square8 prefix 79, first pilot leg. Four follow-up choices after
    # placement and movement left only 19 ms for the last search. Reserve
    # room for 10 ms of non-search time per decision, including leaf work.
    now = [0.]
    budget = TurnBudget(position(), 9600, now=lambda: now[0])
    config = SimpleNamespace(think_time=9600)
    allowances = []
    for phase in [GamePhase.RING_PLACEMENT, GamePhase.MOVEMENT, *choices]:
        with budget.decision(position(phase), config):
            allowances.append(config.think_time)
            now[0] += (config.think_time + 10) / 1000.
        assert budget.deadline == 9.6
    assert min(allowances) >= 90
    assert 100 <= budget.remaining_ms() < 500
    assert config.think_time == 9600


@pytest.mark.parametrize("overhead", [
    (39, 14, 48, 12, 19, 10),  # square8 161199, level 7
    (76, 0, 44, 6, 25, 29),    # hex8 161299, neural tree, no credit for early movement
])
def test_versioned_clock_reserves_for_late_captures(overhead):
    now = [0.]
    start = position()
    start.rules_options = {"turnProtocol": "explicit-v2"}
    clock = TurnBudget(start, 2000, now=lambda: now[0])
    phases = [GamePhase.RING_PLACEMENT, GamePhase.MOVEMENT, GamePhase.CAPTURE] + [GamePhase.CHAIN_CAPTURE] * 3
    config = SimpleNamespace(think_time=2000)
    for phase, extra in zip(phases, overhead, strict=True):
        with clock.decision(position(phase), config):
            assert config.think_time >= 25
            now[0] += (config.think_time + extra) / 1000.
            assert active_deadline() <= clock.deadline
    assert clock.deadline == 2.0
    assert clock.remaining_ms() >= 60
