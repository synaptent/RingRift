"""AIConfig.gumbel_network_tree: the search of hex8 2-player levels 9-10.

The matches behind those levels set the search with RINGRIFT_GUMBEL_*
variables. The service must reach the same search without any of them.
"""

from types import SimpleNamespace

import pytest

from app import main
from app.ai import tensor_gumbel_tree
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
