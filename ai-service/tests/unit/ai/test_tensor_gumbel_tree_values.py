"""Root-perspective values in the tensor-tree Gumbel search.

The search used to read every value from the side to move with no sign flip,
so a move that ended the turn was scored with the opponent's value.
"""
from types import SimpleNamespace

from app.ai.tensor_gumbel_tree import GPUGumbelMCTS, GPUGumbelMCTSConfig
from app.models import GameStatus


def _state(current_player, status=GameStatus.ACTIVE, winner=None, n=2):
    return SimpleNamespace(
        current_player=current_player,
        game_status=status,
        winner=winner,
        players=[object()] * n,
    )


class _Net:
    """Returns a fixed value for the side to move (column 0)."""

    def __init__(self, value, per_seat=False):
        self.value = value
        self.per_player_value_heads_trained = per_seat
        self.heads = []

    def evaluate_batch(self, states, value_head=None):
        self.heads.append(value_head)
        return [self.value] * len(states), [None] * len(states)


def _search(mode="nn"):
    return GPUGumbelMCTS(GPUGumbelMCTSConfig(eval_mode=mode, device="cpu"))


def test_opponent_to_move_values_are_flipped():
    s = _search()
    vals, _ = s._values_root_view([_state(1), _state(2)], _Net(0.6), root_player=1)
    assert vals == [0.6, -0.6]


def test_finished_games_score_exactly():
    s = _search()
    states = [
        _state(2, GameStatus.COMPLETED, winner=1),
        _state(1, GameStatus.COMPLETED, winner=2),
        _state(1, GameStatus.COMPLETED, winner=None),
    ]
    vals, _ = s._values_root_view(states, _Net(0.9), root_player=1)
    assert vals == [1.0, -1.0, 0.0]


def test_trained_seat_heads_are_read_for_the_root_without_flip():
    s = _search()
    net = _Net(0.3, per_seat=True)
    vals, _ = s._values_root_view([_state(3, n=4)], net, root_player=2)
    assert vals == [0.3]
    assert net.heads == [1]


def test_heuristic_mode_uses_the_root_seat_heuristic():
    s = _search(mode="hybrid")
    s.heuristic_fn = lambda st: 0.25 if st.current_player == 1 else -0.5
    vals, _ = s._values_root_view([_state(1), _state(2)], _Net(0.9), root_player=1)
    assert vals == [0.25, -0.5]


# --- search_mode "tree": real-rules PUCT tree under the root moves ---------

import random as _random

from app.ai.tensor_gumbel_tree import _RRNode


def _toy(name, player, h, moves=(), winner=None):
    status = GameStatus.COMPLETED if winner is not None else GameStatus.ACTIVE
    return SimpleNamespace(
        name=name, current_player=player, game_status=status, winner=winner,
        players=[object(), object()], h=h, moves=list(moves),
    )


class _ToyRules:
    def __init__(self, states):
        self.states = states

    def get_valid_moves(self, state, player):
        return list(state.moves)

    def apply_move(self, state, move):
        return self.states[move]


def _trap_game():
    # Root player 1 has already chosen; the roots are A and B (player 2 to move).
    # A looks bad (-0.5) but every line ends in a player-1 win three steps on.
    # B looks good, and its best-looking reply set hides a loss one step deeper
    # than the "reply" search sees.
    S = {}
    S["A1x"] = _toy("A1x", 2, 0.0, winner=1)
    S["A1"] = _toy("A1", 1, -0.6, ["A1x", "A1y"])
    S["A1y"] = _toy("A1y", 2, -0.7, ["A1x"])
    S["A2"] = _toy("A2", 1, -0.55, ["A1x", "A1y"])
    S["A"] = _toy("A", 2, -0.5, ["A1", "A2"])
    S["B1"] = _toy("B1", 1, 0.4, ["B1x", "B1y"])
    S["B1x"] = _toy("B1x", 2, 0.4, ["B1z", "B1w"])
    S["B1y"] = _toy("B1y", 2, 0.35, ["B1z", "B1w"])
    S["B1z"] = _toy("B1z", 1, 0.0, winner=2)
    S["B1w"] = _toy("B1w", 1, 0.3, ["B1x", "B1y"])
    S["B2"] = _toy("B2", 1, 0.2, ["B2x", "B2y"])
    S["B2x"] = _toy("B2x", 2, 0.2, ["B1z", "B1w"])
    S["B2y"] = _toy("B2y", 2, 0.25, ["B1z", "B1w"])
    S["B"] = _toy("B", 2, 0.3, ["B1", "B2"])
    return S


def _tree_search(states):
    s = GPUGumbelMCTS(GPUGumbelMCTSConfig(eval_mode="heuristic", device="cpu", search_mode="tree"))
    s._rules_engine = _ToyRules(states)
    s.heuristic_fn = lambda st: st.h
    s._tree_rng = _random.Random(0)
    s._tree_max_depth = 0
    return s


def test_tree_search_sees_past_the_reply_horizon():
    S = _trap_game()
    s = _tree_search(S)
    roots = [_RRNode(S["A"], S["A"].h), _RRNode(S["B"], S["B"].h)]
    s._tree_phase(roots, [0, 1], 96, None, root_player=1)
    qa, qb = roots[0].w / roots[0].n, roots[1].w / roots[1].n
    assert qa > 0.5, qa  # the forced win under A is found
    assert qb < 0.0, qb  # the loss hidden under B is found
    assert s._tree_max_depth >= 3


def test_tree_search_virtual_loss_is_removed():
    S = _trap_game()
    s = _tree_search(S)
    s.config.tree_wave = 7  # waves that split unevenly across the roots
    roots = [_RRNode(S["A"], S["A"].h), _RRNode(S["B"], S["B"].h)]
    s._tree_phase(roots, [0, 1], 20, None, root_player=1)
    for r in roots:
        assert r.n == 21  # the root move's own value + 20 simulations
        # Every backed-up value is in [-1, 1], so the mean must be too.
        assert -1.0 <= r.w / r.n <= 1.0
        kids = sum(ch.n for ch in r.children.values())
        assert kids == 20


def test_search_mode_defaults_to_reply(monkeypatch):
    monkeypatch.delenv("RINGRIFT_GUMBEL_TREE_SEARCH", raising=False)
    assert GPUGumbelMCTSConfig().search_mode == "reply"
    monkeypatch.setenv("RINGRIFT_GUMBEL_TREE_SEARCH", "tree")
    assert GPUGumbelMCTSConfig().search_mode == "tree"


def test_uniform_prior_ignores_the_policy(monkeypatch):
    import torch

    class _PolicyNet:
        def evaluate_batch(self, states, value_head=None):
            p = torch.full((10,), 0.01)
            p[3] = 0.91  # the "skip" slot hogs the mass
            return [0.2], [p]

        def encode_move(self, move, board):
            return move

    st = SimpleNamespace(board=None)
    s = GPUGumbelMCTS(GPUGumbelMCTSConfig(eval_mode="nn", device="cpu", prior_mode="policy"))
    logits, _ = s._evaluate_position(st, _PolicyNet(), [3, 5, 7])
    assert float(logits[0]) > float(logits[1]) + 4
    s = GPUGumbelMCTS(GPUGumbelMCTSConfig(eval_mode="nn", device="cpu", prior_mode="uniform"))
    logits, value = s._evaluate_position(st, _PolicyNet(), [3, 5, 7])
    assert [float(x) for x in logits] == [0.0, 0.0, 0.0]
    assert value == 0.2
    monkeypatch.setenv("RINGRIFT_GUMBEL_TREE_PRIOR", "uniform")
    assert GPUGumbelMCTSConfig().prior_mode == "uniform"


def test_tree_search_stops_growing_at_the_node_cap():
    S = _trap_game()
    s = _tree_search(S)
    s.config.tree_max_nodes = 5
    roots = [_RRNode(S["A"], S["A"].h), _RRNode(S["B"], S["B"].h)]
    s._tree_nodes = len(roots)
    s._tree_phase(roots, [0, 1], 40, None, root_player=1)

    def count(n):
        return 1 + sum(count(c) for c in n.children.values())

    assert sum(count(r) for r in roots) == 5
    for r in roots:
        assert r.n == 41  # every simulation still counted and backed up
        assert -1.0 <= r.w / r.n <= 1.0
