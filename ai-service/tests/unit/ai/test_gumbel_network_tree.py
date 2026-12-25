"""AIConfig.gumbel_network_tree: the search of hex8 2-player levels 9-10.

The matches behind those levels set the search with RINGRIFT_GUMBEL_*
variables. The service must reach the same search without any of them.
"""

import time
from itertools import count
from types import SimpleNamespace

import pytest

from app import main
from app.ai import tensor_gumbel_tree, turn_budget
from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.models import AIConfig, AIType, BoardType
from app.training.initial_state import create_initial_state

SEARCH_VARS = (
    "RINGRIFT_GUMBEL_TREE_SEARCH",
    "RINGRIFT_GUMBEL_TREE_PRIOR",
    "RINGRIFT_GUMBEL_ROOT_WIDTH",
    "RINGRIFT_GUMBEL_SIGMA",
    "RINGRIFT_GUMBEL_RANK_NOISE",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (*SEARCH_VARS, "RINGRIFT_GUMBEL_TREE_EVAL_MODE",
                 "RINGRIFT_GUMBEL_FILL_TIME", "RINGRIFT_GUMBEL_MAX_SIMS"):
        monkeypatch.delenv(name, raising=False)


def _ai(*, network_tree, network=True, self_play=False, think_ms=20000):
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.config = AIConfig(
        difficulty=9, think_time=think_ms, use_gpu_tree=True,
        gpu_tree_eval_mode="nn", gumbel_network_tree=network_tree,
    )
    ai._use_gpu_tree = True
    ai.neural_net = object() if network else None
    ai.self_play = self_play
    ai._gpu_gumbel_mcts = None
    ai._gpu_available = False
    ai._ensure_gpu_available = lambda: False
    ai._gpu_tree_shadow_rate = 0.0
    ai.simulation_budget = 200
    ai.num_sampled_actions = 16
    ai._heuristic_root_value = lambda *_: 0.0
    return ai


def _search_config(ai, monkeypatch):
    built = []

    class Searcher:
        def __init__(self, config):
            self.config = config
            built.append(config)

        def search_with_stats(self, state, network, moves):
            return moves[0], {}, None

        def _move_to_key(self, move):
            return move

    monkeypatch.setattr(tensor_gumbel_tree, "GPUGumbelMCTS", Searcher)
    ai._gumbel_mcts_search_gpu_tree(None, ["left", "right"])
    cfg = built[0]
    return cfg.search_mode, cfg.prior_mode, cfg.root_width, cfg.sigma_mode, cfg.rank_noise


def test_switch_sets_the_match_search_without_environment(monkeypatch):
    assert _search_config(_ai(network_tree=True), monkeypatch) == (
        "tree", "heuristic", "budget", "minmax", False,
    )


def test_switch_ignores_the_search_environment(monkeypatch):
    for name, value in zip(SEARCH_VARS, ("reply", "policy", "fixed", "absolute", "1"), strict=True):
        monkeypatch.setenv(name, value)
    assert _search_config(_ai(network_tree=True), monkeypatch) == (
        "tree", "heuristic", "budget", "minmax", False,
    )


@pytest.mark.parametrize("kwargs", [
    {"network_tree": False}, {"network_tree": True, "network": False},
])
def test_other_gumbel_players_keep_the_defaults(monkeypatch, kwargs):
    assert _search_config(_ai(**kwargs), monkeypatch) == (
        "reply", "policy", "fixed", "absolute", True,
    )


def test_self_play_keeps_its_ranking_noise(monkeypatch):
    assert _search_config(_ai(network_tree=True, self_play=True), monkeypatch)[-1] is True


def test_plan_covers_twice_the_think_time_and_has_its_own_rate(monkeypatch):
    state = SimpleNamespace(board_type=BoardType.HEX8, players=[1, 2])
    on, off = _ai(network_tree=True), _ai(network_tree=False)
    assert on._time_fill_key(state) != off._time_fill_key(state)
    monkeypatch.setattr(GumbelMCTSAI, "_SECONDS_PER_SIM", {("k",): 0.01})
    # 0.8 * 20 s / 10 ms = 1600 simulations, doubled with the switch.
    assert off._time_filled_budget(("k",), 200) == 1600
    assert on._time_filled_budget(("k",), 200) == 3200


@pytest.mark.parametrize(("board", "level", "expected"), [
    (BoardType.HEX8, 8, (AIType.MCTS, False, 15000)),
    (BoardType.HEX8, 9, (AIType.GUMBEL_MCTS, True, 20000)),
    (BoardType.HEX8, 10, (AIType.GUMBEL_MCTS, True, 30000)),
    (BoardType.SQUARE8, 9, (AIType.DESCENT, False, 19200)),
])
def test_service_builds_the_level_with_the_switch(monkeypatch, tmp_path, board, level, expected):
    """/ai/move passes the switch, network leaf values and unchanged time."""
    from fastapi.testclient import TestClient

    weights = tmp_path / "net.pth"
    weights.write_bytes(b"test-only weights")
    seen = []

    async def capture(request, slot, ai_type, config, digest):
        seen.append((ai_type, config))
        raise main.HTTPException(status_code=418, detail="captured")

    monkeypatch.setattr(main, "serving_path", lambda *args: weights)
    monkeypatch.setattr(main, "checksum_matches", lambda *args: True)
    monkeypatch.setattr(main, "_move_ai", capture)
    state = create_initial_state(board, 2)
    TestClient(main.app).post("/ai/move", json={
        "game_state": state.model_dump(mode="json", by_alias=True),
        "player_number": 1, "difficulty": level,
    })
    (ai_type, config), = seen
    assert (ai_type, config.gumbel_network_tree, config.think_time) == expected
    if ai_type == AIType.GUMBEL_MCTS:
        assert config.use_gpu_tree is True
        assert config.gpu_tree_eval_mode == "nn"


def _deadline_during_search(ai, monkeypatch):
    seen = []

    def search(state, moves):
        seen.append(turn_budget.active_deadline())
        return moves[0]

    monkeypatch.setattr(ai, "_gumbel_mcts_search", search)
    ai.select_move(create_initial_state(BoardType.HEX8, 2))
    deadline, = seen
    return deadline


def _player(**kwargs):
    config = {"difficulty": 9, "think_time": 5000, "use_gpu_tree": True, "use_neural_net": False, **kwargs}
    ai = GumbelMCTSAI(1, AIConfig(**config), BoardType.HEX8, neural_net=object())
    ai.neural_net = None
    return ai


def test_a_direct_tree_search_stops_at_its_think_time(monkeypatch):
    before = time.monotonic()
    deadline = _deadline_during_search(_player(), monkeypatch)
    assert before + 5 <= deadline <= time.monotonic() + 5
    assert turn_budget.active_deadline() is None


@pytest.mark.parametrize("allowed_ms", [2000, 20000])
def test_the_services_own_deadline_is_left_alone(monkeypatch, allowed_ms):
    """Shorter or longer than think_time: the live levels search as before."""
    ai = _player()
    with turn_budget.selection_deadline(allowed_ms):
        assert _deadline_during_search(ai, monkeypatch) == turn_budget.active_deadline()


@pytest.mark.parametrize("change", ["no think time", "self-play", "no tree"])
def test_searches_that_count_simulations_get_no_deadline(monkeypatch, change):
    ai = _player(
        think_time=None if change == "no think time" else 5000, use_gpu_tree=change != "no tree",
    )
    ai.self_play = change == "self-play"
    assert _deadline_during_search(ai, monkeypatch) is None


def test_an_oversized_plan_is_cut_when_time_runs_out(monkeypatch):
    """A counted clock: each look costs 50 ms, so 5 s allow about 100 looks."""
    clock = count(step=0.05)
    monkeypatch.setattr(turn_budget, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    ai = _player(gpu_tree_eval_mode="heuristic")
    ai._gpu_tree_search_mode = "tree"
    monkeypatch.setattr(ai, "_heuristic_root_value", lambda *_: 0.0)
    monkeypatch.setattr(ai, "_time_filled_budget", lambda *_: 3000)
    move = ai.select_move(create_initial_state(BoardType.HEX8, 2))
    assert move is not None
    assert 0 < ai._last_search_stats["total_simulations"] < 2000
