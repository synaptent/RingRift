"""One time limit for all steps of a computer turn (app/ai/turn_clock.py)."""

import random
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ai import turn_clock, turn_guard
from app.ai.turn_clock import TurnClock, turn_start
from app.ai.turn_tactics import _moves_for
from app.config import ladder_config
from app.config.ladder_config import get_effective_ladder_config, get_ladder_tier_config, list_ladder_tiers
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GamePhase, GameStatus, MoveType
from app.training.initial_state import create_initial_state

BOARDS = (BoardType.SQUARE8, BoardType.HEX8)


class Now:
    def __init__(self, monkeypatch):
        self.seconds = 100.0
        monkeypatch.setattr(turn_clock.time, "monotonic", lambda: self.seconds)


def games(board, players, seed, plies=250):
    """Every position of random games, with the ply at which its turn began."""
    rng = random.Random(seed)
    state = create_initial_state(board, players).model_copy(update={"id": f"g{seed}"})
    began = 0
    for _ in range(plies):
        yield state, began
        before = state.current_player
        state = GameEngine.apply_move(state, rng.choice(_moves_for(state)))
        if state.game_status != GameStatus.ACTIVE:
            return
        # The same player's next turn follows directly when nobody else can act.
        if state.current_player != before or state.current_phase == GamePhase.RING_PLACEMENT:
            began = len(state.move_history)


def two_steps(board=BoardType.SQUARE8):
    """A placement and the movement that follows it."""
    state = create_initial_state(board, 2).model_copy(update={"id": "game"})
    place = next(m for m in _moves_for(state) if m.type == MoveType.PLACE_RING)
    return state, GameEngine.apply_move(state, place)


@pytest.mark.parametrize("players", (2, 3))
@pytest.mark.parametrize("board", BOARDS)
def test_finds_where_a_turn_began(board, players):
    seen = 0
    for seed in range(4):
        for state, began in games(board, players, seed):
            assert turn_start(state, state.current_player) == began
            seen += len(state.move_history) > began
    assert seen > 50


def test_steps_share_the_limit(monkeypatch):
    now, clock = Now(monkeypatch), TurnClock()
    place, move = two_steps()
    first = clock.allowance(place, 1, 8000, 1.5)
    assert first == 5400  # 0.45 of 12 s
    with clock.step(place, 1):
        now.seconds += 5.4
    assert clock.allowance(move, 1, 8000, 1.5) == pytest.approx(4950, abs=2)  # 0.75 of the other 6.6 s


def test_unused_time_carries_over_up_to_a_full_step(monkeypatch):
    now, clock = Now(monkeypatch), TurnClock()
    place, move = two_steps()
    with clock.step(place, 1):
        now.seconds += 0.1
    assert clock.allowance(move, 1, 8000, 1.5) == 8000


def test_a_step_always_gets_a_little(monkeypatch):
    now, clock = Now(monkeypatch), TurnClock()
    place, move = two_steps()
    with clock.step(place, 1):
        now.seconds += 60
    assert clock.allowance(move, 1, 8000, 1.5) == 400


def test_a_step_asked_again_is_not_charged_for_the_first_answer(monkeypatch):
    """The site asks once more after an incomplete search, and undo comes back to an earlier step."""
    now, clock = Now(monkeypatch), TurnClock()
    place, move = two_steps()
    for state in (place, move):
        with clock.step(state, 1):
            now.seconds += 5
    assert clock.allowance(place, 1, 8000, 1.5) == 5400
    assert clock.allowance(move, 1, 8000, 1.5) == pytest.approx(5250, abs=2)


def test_other_seats_and_games_have_their_own_time(monkeypatch):
    now, clock = Now(monkeypatch), TurnClock()
    place, move = two_steps()
    with clock.step(place, 1):
        now.seconds += 9
    other = move.model_copy(update={"id": "another game"})
    assert clock.allowance(other, 1, 8000, 1.5) == 8000
    assert clock.allowance(move, 2, 8000, 1.5) == 8000


def test_another_process_counts_the_steps_it_is_sent(monkeypatch):
    now, first, second = Now(monkeypatch), TurnClock(), TurnClock()
    place, move = two_steps()
    with first.step(place, 1):
        now.seconds += 5.4
    sent = first.used(place, 1)
    assert sent == {0: 5400}
    assert second.allowance(move, 1, 8000, 1.5) == 8000  # it knows nothing by itself
    assert second.allowance(move, 1, 8000, 1.5, sent) == first.allowance(move, 1, 8000, 1.5) < 5000
    with second.step(move, 1, sent):
        now.seconds += 2
    assert second.used(move, 1) == {0: 5400, 1: 2000}


@pytest.mark.parametrize("think_ms", (5500, 9600))  # square8 levels 5 and 7
def test_a_turn_has_the_same_time_when_every_step_reaches_another_process(monkeypatch, think_ms):
    now, turns = Now(monkeypatch), {}
    for seed in range(4):
        for state, began in games(BoardType.SQUARE8, 2, seed):
            turns.setdefault((seed, began), []).append(state)
    turn = max(turns.values(), key=len)
    assert len(turn) >= 5

    def play(processes):
        given, sent = [], None
        for i, state in enumerate(turn):
            clock, player = processes[i % len(processes)], state.current_player
            given.append(clock.allowance(state, player, think_ms, 1.5, sent))
            with clock.step(state, player, sent):
                now.seconds += given[-1] / 1000
            sent = clock.used(state, player)
        assert list(sent.values()) == given
        return given

    one = play([TurnClock()])
    assert play([TurnClock() for _ in turn]) == play([TurnClock() for _ in range(3)]) == one
    assert sum(one) < 1.5 * think_ms + len(turn) * turn_clock.LEAST * think_ms


def test_a_step_repeated_by_another_process_is_not_charged_for_the_first_answer(monkeypatch):
    now, first, second = Now(monkeypatch), TurnClock(), TurnClock()
    place, move = two_steps()
    for state, sent in ((place, None), (move, {0: 5000})):
        with first.step(state, 1, sent):
            now.seconds += 5
    # The first answer to the move arrived (undo comes back to it later), or it was lost.
    for sent in (first.used(move, 1), {0: 5000}):
        assert second.allowance(move, 1, 8000, 1.5, sent) == pytest.approx(5250, abs=2)
        with second.step(move, 1, sent):
            now.seconds += 3
        assert second.used(move, 1) == {0: 5000, 1: 3000}


def test_steps_of_an_earlier_turn_do_not_count(monkeypatch):
    """The caller lost this turn's record in a restart, or never got one."""
    now, clock = Now(monkeypatch), TurnClock()
    states = [s for s, began in games(BoardType.SQUARE8, 2, 1) if len(s.move_history) == began + 1 and began > 10]
    state = states[0]
    player, began = state.current_player, len(state.move_history) - 1
    old = {began - 3: 9000, began - 1: 9000}
    assert clock.allowance(state, player, 8000, 1.5, old) == 8000
    first_step = state.model_copy(update={"move_history": state.move_history[:-1]})
    monkeypatch.setattr(turn_clock, "turn_start", lambda *_: began)
    with clock.step(first_step, player):
        now.seconds += 9
    assert clock.allowance(state, player, 8000, 1.5, old) == clock.allowance(state, player, 8000, 1.5) < 3000


def test_without_a_history_nothing_changes():
    _, move = two_steps()
    assert TurnClock().allowance(move.model_copy(update={"move_history": []}), 1, 8000, 1.5) == 8000


def test_remembers_a_limited_number_of_seats(monkeypatch):
    monkeypatch.setattr(turn_clock, "SEATS", 3)
    clock = TurnClock()
    place, _ = two_steps()
    for i in range(10):
        with clock.step(place.model_copy(update={"id": str(i)}), 1):
            pass
    assert [game for game, _ in clock._turns] == ["7", "8", "9"]


class Method:
    """Records the time it is given."""

    player_number = 1
    root_choice = None

    def __init__(self, guard, think=8000):
        self.config, self.given = AIConfig(difficulty=5, think_time=think, turn_guard=guard), []

    def get_valid_moves(self, state):
        return _moves_for(state)

    def select_move(self, state):
        self.given.append(self.config.think_time)
        return _moves_for(state)[0]


@pytest.mark.parametrize("guard", (None, "win", "full"))
def test_the_method_gets_the_step_and_the_guard_its_usual_time(monkeypatch, guard):
    ends = []

    def search(state, me, end, *_):
        ends.append(end - turn_guard.time.time())
        return False, []

    monkeypatch.setattr(turn_guard.fast_turn_search, "search", search)
    monkeypatch.setattr(turn_guard.fast_turn_search, "judge_first_steps", lambda s, me, left: ends.append(left))
    state, _ = two_steps()
    method = Method(guard)
    turn_guard.select_move(method, state, step_ms=1000)
    assert 900 <= method.given[0] <= 1000
    assert method.config.think_time == 8000
    # As without a limit: 1 s for the win search, 2 s for the safety check.
    assert ends == pytest.approx([1.0, 2.0][: {None: 0, "win": 1, "full": 2}[guard]], abs=0.05)


def test_the_method_keeps_the_least_time_after_a_long_check(monkeypatch):
    monkeypatch.setattr(turn_guard.fast_turn_search, "search", lambda *_: (False, []))
    monkeypatch.setattr(turn_guard.fast_turn_search, "judge_first_steps", lambda *_: turn_guard.time.sleep(0.3))
    state, _ = two_steps()
    method = Method("full")
    turn_guard.select_move(method, state, step_ms=200)
    assert method.given == [200]
    method.given.clear()
    turn_guard.select_move(method, state, step_ms=600)
    assert method.given == [400]


CREATE = main._create_ai_for_request


def one_second_level(monkeypatch, limit, level=5):
    tier = replace(get_ladder_tier_config(level, BoardType.SQUARE8, 2), use_neural_net=False, randomness=0.0,
                   think_time_ms=1000, turn_guard=None, turn_limit=limit)
    monkeypatch.setattr(main, "get_ladder_tier_config", lambda *_: tier)
    monkeypatch.setattr(main, "ai_instances", {})
    monkeypatch.setattr(main, "_turn_clock", TurnClock())


def play(monkeypatch, limit, level=5):
    """The time the service gives the two steps of the first turn."""
    given, build = [], CREATE
    one_second_level(monkeypatch, limit, level)

    def watched(*args, **kwargs):
        ai = build(*args, **kwargs)
        choose = ai.select_move

        def select(state):
            given.append(ai.config.think_time)
            return choose(state)

        ai.select_move = select
        return ai

    monkeypatch.setattr(main, "_create_ai_for_request", watched)
    client = TestClient(main.app)
    for state in two_steps():
        reply = client.post("/ai/move", json={
            "game_state": state.model_dump(mode="json", by_alias=True), "player_number": 1, "difficulty": level, "seed": 5,
        })
        assert reply.status_code == 200, reply.text
        assert reply.json()["fallback_reason"] is None
    return given, len(main.ai_instances)


def test_the_service_shares_a_turn_only_where_a_level_says_so(monkeypatch):
    (first, second), players = play(monkeypatch, 1.5)
    assert 670 <= first <= 675  # 0.45 of 1.5 s
    assert 100 <= second < 1000
    assert players == 1  # both steps are the same player's, whatever their time
    assert play(monkeypatch, None) == ([1000, 1000], 1)


def test_the_service_takes_and_returns_what_the_turn_has_used(monkeypatch):
    one_second_level(monkeypatch, 1.5)
    given = []
    monkeypatch.setattr(main.turn_guard, "select_move",
                        lambda ai, state, step_ms=None: given.append(step_ms) or _moves_for(state)[0])
    place, move = two_steps()

    def ask(state, **more):
        monkeypatch.setattr(main, "_turn_clock", TurnClock())  # another process
        body = {"game_state": state.model_dump(mode="json", by_alias=True), "player_number": 1, "difficulty": 5, "seed": 5}
        reply = TestClient(main.app).post("/ai/move", json=body | more)
        assert reply.status_code == 200, reply.text
        return reply.json()["turn_steps_ms"]

    first = ask(place)
    assert list(first) == ["0"]
    second = ask(move, turn_steps_ms={"0": 1100})
    assert (second["0"], list(second)) == (1100, ["0", "1"])
    ask(move)
    assert given == [675, 300, 1000]  # 0.45 of 1.5 s, 0.75 of the other 0.4 s, and a process that was told nothing


@pytest.mark.parametrize("sent", (
    None, [], "x", 7, True, {}, {"0": -1}, {"0": 10**9}, {"0": 10**30}, {"0": 1.5}, {"0": "1100"}, {"0": True},
    {"0": None}, {"0": {}}, {"x": 1100}, {"": 1100}, {"9" * 5000: 1100}, {"0": 1100, "1": -1},
))
def test_an_unreadable_record_counts_as_none(monkeypatch, sent):
    one_second_level(monkeypatch, 1.5)
    given = []
    monkeypatch.setattr(main.turn_guard, "select_move",
                        lambda ai, state, step_ms=None: given.append(step_ms) or _moves_for(state)[0])
    _, move = two_steps()
    reply = TestClient(main.app).post("/ai/move", json={
        "game_state": move.model_dump(mode="json", by_alias=True), "player_number": 1, "difficulty": 5, "turn_steps_ms": sent,
    })
    assert reply.status_code == 200, reply.text
    assert given == [1000]
    assert list(reply.json()["turn_steps_ms"]) == ["1"]


def test_a_level_without_a_limit_returns_no_times(monkeypatch):
    replies, post = [], TestClient.post
    monkeypatch.setattr(TestClient, "post", lambda *a, **k: replies.append(post(*a, **k)) or replies[-1])
    play(monkeypatch, None)
    assert [r.json()["turn_steps_ms"] for r in replies] == [None, None]


def test_exactly_the_approved_levels_have_a_turn_limit():
    limits = {(c.difficulty, c.board_type, c.num_players): c.turn_limit for c in list_ladder_tiers()}
    assert {key: limit for key, limit in limits.items() if limit is not None} == {
        (5, BoardType.SQUARE8, 2): 1.5,
        (7, BoardType.SQUARE8, 2): 1.5,
    }
    # Copies of level 7, which were not tested with a limit.
    assert all(limits[level, BoardType.SQUARE8, 2] is None for level in (8, 9, 10))


def test_a_promoted_model_keeps_the_limit(monkeypatch):
    monkeypatch.setattr(ladder_config, "_RUNTIME_OVERRIDES", {(7, BoardType.SQUARE8, 2): {"model_id": "other"}})
    config = get_effective_ladder_config(7, BoardType.SQUARE8, 2)
    assert (config.model_id, config.turn_limit) == ("other", 1.5)
