"""A level that the whole-turn player plays (LadderTierConfig.whole_turn_ms). No level does now."""

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ai import fast_turn_search as fts
from app.ai.native import build
from app.ai.turn_clock import TurnClock
from app.ai.turn_race import TurnRaceAI
from app.config.ladder_config import get_ladder_tier_config, list_ladder_tiers
from app.game_engine import GameEngine
from app.models import AIType, BoardType, GamePhase, GameStatus, Move
from app.training.initial_state import create_initial_state

BOARDS = (BoardType.SQUARE8, BoardType.HEX8)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fts.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


@pytest.fixture
def core(built, monkeypatch):
    monkeypatch.delenv("RINGRIFT_FAST_TURN_SEARCH", raising=False)
    monkeypatch.setattr(fts, "_core", built)
    monkeypatch.setattr(fts, "_tried", True)
    return built


@pytest.fixture
def service(monkeypatch):
    """Level 10 played by the whole-turn player; its own method is the heuristic, which needs no network."""
    changes = {"whole_turn_ms": 150, "ai_type": AIType.HEURISTIC, "use_neural_net": False, "model_id": None,
               "randomness": 0.0, "think_time_ms": 200, "turn_guard": None}
    tier = main.get_ladder_tier_config
    monkeypatch.setattr(main, "get_ladder_tier_config", lambda *key: replace(tier(*key), **changes))
    monkeypatch.setattr(main, "ai_instances", {})
    client = TestClient(main.app)

    def ask(state, **extra):
        reply = client.post("/ai/move", json={
            "game_state": state.model_dump(mode="json", by_alias=True),
            "player_number": state.current_player, "difficulty": 10, "seed": 5, **extra,
        })
        assert reply.status_code == 200, reply.text
        assert reply.json()["fallback_reason"] is None
        return reply.json()

    ask.changes = changes
    return ask


@pytest.fixture
def searches(core, monkeypatch):
    """The positions the core was asked to think about."""
    asked, think = [], fts.Core.think

    def watched(self, state, *args, **kwargs):
        asked.append(state)
        return think(self, state, *args, **kwargs)

    monkeypatch.setattr(fts.Core, "think", watched)
    return asked


def start(board, players=2, name="game"):
    state = create_initial_state(board, players)
    state.id = name
    return state


def after(state, reply):
    return GameEngine.apply_move(state, Move.model_validate(reply["move"]))


def test_no_level_uses_it():
    assert {c.whole_turn_ms for c in list_ladder_tiers()} == {None}


def test_a_level_without_it_never_builds_the_player(core, service, monkeypatch):
    service.changes["whole_turn_ms"] = None
    monkeypatch.setattr(TurnRaceAI, "__init__", lambda *_, **__: pytest.fail("built"))
    assert service(start(BoardType.SQUARE8))["ai_type"] == "heuristic"


@pytest.mark.parametrize("board", BOARDS)
def test_it_searches_once_a_turn(service, searches, board):
    state, turns, steps, last = start(board), 0, 0, None
    while state.game_status == GameStatus.ACTIVE and turns < 14:
        if state.current_player != last:
            turns, last = turns + 1, state.current_player
        before = len(searches)
        reply = service(state)
        assert reply["ai_type"] == "whole_turn" and reply["use_neural_net"] is False and reply["model_id"] is None
        assert isinstance(reply["evaluation"], float)
        state, steps = after(state, reply), steps + 1
        assert len(searches) - before <= 1
    assert len(searches) <= turns < steps
    assert len(main.ai_instances) == 2  # one player a seat


def test_another_step_than_the_planned_one_makes_it_think_again(service, searches):
    state = start(BoardType.SQUARE8)
    planned = after(state, service(state))
    other = next(s for m in GameEngine.get_valid_moves(state, 1)
                 if (s := GameEngine.apply_move(state, m)).current_player == 1 and s.board.stacks != planned.board.stacks)
    assert len(searches) == 1
    assert service(other)["ai_type"] == "whole_turn"
    assert len(searches) == 2


def test_games_at_the_same_position_keep_their_own_plans(service, searches):
    one, two = start(BoardType.SQUARE8, name="one"), start(BoardType.SQUARE8, name="two")
    one, two = after(one, service(one)), after(two, service(two))
    assert len(searches) == 2
    after(two, service(two))
    after(one, service(one))
    assert len(searches) == 2


def own_move(service, state):
    """The level's own answer, as if the whole-turn player did not exist."""
    was, service.changes["whole_turn_ms"] = service.changes["whole_turn_ms"], None
    main.ai_instances.clear()
    reply = service(state)
    service.changes["whole_turn_ms"] = was
    main.ai_instances.clear()
    return reply


def same(a, b):
    keys = ("ai_type", "use_neural_net", "model_id", "heuristic_profile_id", "evaluation")
    move = ("type", "player", "from", "to", "placementCount")
    return [a[k] for k in keys] == [b[k] for k in keys] and [a["move"].get(k) for k in move] == [b["move"].get(k) for k in move]


def test_without_the_compiled_search_the_level_plays_as_before(core, service, monkeypatch):
    state = start(BoardType.SQUARE8)
    own = own_move(service, state)
    monkeypatch.setenv("RINGRIFT_FAST_TURN_SEARCH", "0")
    assert same(service(state), own)
    monkeypatch.delenv("RINGRIFT_FAST_TURN_SEARCH")
    monkeypatch.setattr(fts, "_core", None)  # as after a difference from GameEngine
    assert same(service(state), own)


@pytest.mark.parametrize("board, players", [(BoardType.SQUARE8, 3), (BoardType.SQUARE19, 2)])
def test_games_it_does_not_cover_are_played_as_before(core, service, board, players):
    state = start(board, players)
    assert same(service(state), own_move(service, state))


@pytest.mark.parametrize("fault", ["raises", "no move", "illegal move"])
def test_a_fault_leaves_the_move_to_the_level(core, service, monkeypatch, fault):
    state = start(BoardType.SQUARE8)
    own, legal = own_move(service, state), GameEngine.get_valid_moves(state, 1)[0]

    def faulty(self, _):
        if fault == "raises":
            raise RuntimeError("test")
        return None if fault == "no move" else legal.model_copy(update={"player": 2})

    monkeypatch.setattr(TurnRaceAI, "covered_move", faulty)
    assert same(service(state), own)


def test_a_difference_from_the_rules_engine_stops_its_use(core, service, monkeypatch):
    state, think = start(BoardType.SQUARE8), fts.Core.think
    own = own_move(service, state)

    def wrong(self, *args, **kwargs):
        line, found, end = think(self, *args, **kwargs)
        end.hand[0] += 1
        return line, found, end

    monkeypatch.setattr(fts.Core, "think", wrong)
    assert same(service(state), own)
    assert fts.get_core() is None
    monkeypatch.setattr(fts.Core, "think", lambda *_, **__: pytest.fail("used again"))
    assert same(service(state), own)


def test_a_request_that_names_a_method_gets_it(core, service):
    assert service(start(BoardType.SQUARE8), ai_type="random")["ai_type"] == "random"


def test_a_finished_game_has_no_turn_to_limit():
    state = start(BoardType.SQUARE8)
    state.current_phase = GamePhase.GAME_OVER
    assert TurnClock().allowance(state, 1, 8000, 1.5) == 8000
    assert get_ladder_tier_config(5, BoardType.SQUARE8, 2).turn_limit == 1.5
