"""Gumbel search audit (15 Dec): budget accounting, move reuse, root width,
halving ranks, and the CPU fallback's value frame.

Toy games stand in for the rules engine: a state is a SimpleNamespace with a
side to move, a status, a heuristic value ``h`` (root player's view) and the
names of the states its moves lead to.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import torch

from app.ai.tensor_gumbel_tree import (
    GPUGumbelMCTS,
    GPUGumbelMCTSConfig,
    TensorGumbelTree,
    _halving_phases,
    _RRNode,
)
from app.models import GameStatus


def _toy(name, player, h, moves=(), winner=None):
    status = GameStatus.COMPLETED if winner is not None else GameStatus.ACTIVE
    return SimpleNamespace(
        name=name, current_player=player, game_status=status, winner=winner,
        players=[object(), object()], h=h, moves=list(moves),
    )


class _ToyRules:
    def __init__(self, states):
        self.states = states
        self.generated = 0

    def get_valid_moves(self, state, player):
        self.generated += 1
        return list(state.moves)

    def apply_move(self, state, move):
        return self.states[move]


def _wide_game(n_root=15, width=3, depth=4, seed=0):
    """Root player 1 chooses among n_root moves; below them a uniform tree
    of ``width`` moves per node, players alternating, ending in decided games."""
    rng = random.Random(seed)
    S = {}

    def build(name, player, d):
        if d == depth:
            S[name] = _toy(name, player, 0.0, winner=rng.choice([1, 2]))
            return
        kids = [f"{name}.{k}" for k in range(width)]
        S[name] = _toy(name, player, rng.uniform(-0.3, 0.3), kids)
        for k in kids:
            build(k, 3 - player, d + 1)

    roots = [f"r{i}" for i in range(n_root)]
    for r in roots:
        build(r, 2, 1)
    S["root"] = _toy("root", 1, 0.0, roots)
    return S


def _searcher(states, **kw):
    cfg = {"eval_mode": "heuristic", "device": "cpu", "search_mode": "tree", "use_root_noise": False}
    cfg.update(kw)
    s = GPUGumbelMCTS(GPUGumbelMCTSConfig(**cfg))
    s._rules_engine = _ToyRules(states)
    s.heuristic_fn = lambda st: st.h
    return s


def _run_halving(s, S, root="root"):
    """Sequential halving over every root move with a uniform prior."""
    moves = list(S[root].moves)
    n = len(moves)
    s.tree = TensorGumbelTree.create(batch_size=1, max_nodes=8, num_actions=max(n, 4), device="cpu")
    s.tree.reset()
    idx = s.tree.initialize_root(
        torch.zeros(1, n), num_sampled_actions=s._root_width(n), use_root_noise=False
    )
    cands = [moves[i] for i in idx[0].tolist()]
    best = s._sequential_halving_gpu(S[root], cands, idx[0], None)
    return cands, best


# --- budget accounting -------------------------------------------------------


def test_halving_phases_follow_the_kept_counts_and_fit_the_budget():
    phases = _halving_phases(2000, 15)
    assert [k for k, _ in phases] == [15, 8, 4, 2]
    assert sum(k * s for k, s in phases) <= 2000


def test_tree_search_spends_its_budget_not_more():
    # Old code: phases sized for 15, 7, 3, 1 actions while 15, 8, 4, 2 were
    # kept, so a budget of 2000 ran 2727 simulations.
    S = _wide_game(n_root=15)
    s = _searcher(S, simulation_budget=2000)
    torch.manual_seed(0)
    _run_halving(s, S)
    spent = int(s.tree.action_visits[0].sum().item()) - 15  # minus each root's own value
    assert 1800 <= spent <= 2000, spent


# --- move generation ----------------------------------------------------------


def test_tree_generates_each_nodes_moves_once():
    # Old code generated a node's moves when building it (to follow forced
    # steps) and again when first selecting from it.
    S = _wide_game(n_root=2, width=3, depth=5)
    s = _searcher(S)
    rules = s._rules_engine
    s._tree_rng = random.Random(0)
    s._tree_max_depth = 0
    s._tree_nodes = 0
    built = [s._advance_forced_moves(S[r]) for r in ("r0", "r1")]
    roots = [_RRNode(st, st.h, mv) for st, mv in built]
    before = rules.generated
    s._tree_phase(roots, [0, 1], 60, None, root_player=1)

    def count(node):
        return 1 + sum(count(c) for c in node.children.values())

    created = sum(count(r) for r in roots) - 2
    assert rules.generated - before <= created, (rules.generated - before, created)


# --- root width ---------------------------------------------------------------


def test_root_width_default_is_the_configured_sample(monkeypatch):
    monkeypatch.delenv("RINGRIFT_GUMBEL_ROOT_WIDTH", raising=False)
    s = GPUGumbelMCTS(GPUGumbelMCTSConfig(device="cpu", simulation_budget=100000))
    assert s._root_width(174) == 16


def test_root_width_budget_widens_as_far_as_the_budget_allows(monkeypatch):
    monkeypatch.setenv("RINGRIFT_GUMBEL_ROOT_WIDTH", "budget")
    s = GPUGumbelMCTS(GPUGumbelMCTSConfig(device="cpu", simulation_budget=1200, root_min_sims=4))
    w = s._root_width(174)
    # 1200 simulations over ceil(log2 w) phases leave >= 4 per move in phase 1
    assert w == 50
    s.config.simulation_budget = 100000
    assert s._root_width(174) == 174
    s.config.simulation_budget = 10
    assert s._root_width(174) == 16  # never below the configured sample


def _win_among_many(n=40):
    S = {}
    roots = []
    for i in range(n):
        name = f"m{i}"
        roots.append(name)
        if i == n - 1:
            S[name] = _toy(name, 2, 0.0, winner=1)  # the only immediate win
        else:
            S[name] = _toy(name, 2, 0.05, [f"{name}x"])
            S[f"{name}x"] = _toy(f"{name}x", 1, 0.05, [name])
    S["root"] = _toy("root", 1, 0.0, roots)
    return S


def test_budget_width_finds_a_win_outside_the_fixed_sample():
    S = _win_among_many(40)
    played = []
    for seed in range(6):
        torch.manual_seed(seed)
        s = _searcher(S, simulation_budget=4000, root_width="budget", search_mode="reply")
        cands, best = _run_halving(s, S)
        assert len(cands) == 40
        played.append(cands[best])
    assert played == ["m39"] * 6
    # The fixed sample (16 of 40, uniform prior) misses it in some of these.
    missed = 0
    for seed in range(6):
        torch.manual_seed(seed)
        s = _searcher(S, simulation_budget=4000, root_width="fixed", search_mode="reply")
        cands, best = _run_halving(s, S)
        missed += "m39" not in cands
    assert missed > 0


# --- halving ranks ------------------------------------------------------------


def _close_values(n=8, step=0.01):
    """Root moves whose values differ by ``step``: m{n-1} is the best."""
    S = {}
    roots = []
    for i in range(n):
        name = f"m{i}"
        roots.append(name)
        S[name] = _toy(name, 2, step * i, [f"{name}x"])
        S[f"{name}x"] = _toy(f"{name}x", 1, step * i, [name])
    S["root"] = _toy("root", 1, 0.0, roots)
    return S


def test_minmax_sigma_without_rank_noise_plays_the_best_value():
    S = _close_values()
    for seed in range(10):
        torch.manual_seed(seed)
        s = _searcher(S, simulation_budget=64, sigma_mode="minmax", rank_noise=False)
        cands, best = _run_halving(s, S)
        assert cands[best] == "m7"


def test_default_ranks_let_gumbel_noise_override_small_value_gaps():
    # Documents the old behaviour kept as the default: a 0.01 value gap is
    # worth ~0.3 logits against Gumbel noise with a spread of ~4.
    S = _close_values()
    picks = set()
    for seed in range(10):
        torch.manual_seed(seed)
        s = _searcher(S, simulation_budget=64, sigma_mode="absolute", rank_noise=True)
        cands, best = _run_halving(s, S)
        picks.add(cands[best])
    assert picks != {"m7"}


def test_rank_switch_env_defaults(monkeypatch):
    for k in ("RINGRIFT_GUMBEL_SIGMA", "RINGRIFT_GUMBEL_RANK_NOISE", "RINGRIFT_GUMBEL_ROOT_WIDTH"):
        monkeypatch.delenv(k, raising=False)
    c = GPUGumbelMCTSConfig()
    assert (c.sigma_mode, c.rank_noise, c.root_width) == ("absolute", True, "fixed")
    monkeypatch.setenv("RINGRIFT_GUMBEL_SIGMA", "minmax")
    monkeypatch.setenv("RINGRIFT_GUMBEL_RANK_NOISE", "0")
    c = GPUGumbelMCTSConfig()
    assert (c.sigma_mode, c.rank_noise) == ("minmax", False)


# --- CPU fallback: value frame in the tree simulations ----------------------


class _ToyMutable:
    def __init__(self, states, name):
        self.S = states
        self.stack = [name]

    @property
    def _s(self):
        return self.S[self.stack[-1]]

    @property
    def current_player(self):
        return self._s.current_player

    @property
    def winner(self):
        return self._s.winner

    def is_game_over(self):
        return self._s.game_status != GameStatus.ACTIVE

    def to_immutable(self):
        return self._s

    def make_move(self, move):
        self.stack.append(move)
        return move

    def unmake_move(self, undo):
        assert self.stack[-1] == undo
        self.stack.pop()


def _refutation_game():
    # Player 1 has moved; player 2 picks a reply. "good" (for player 2) is
    # -0.8 for player 1 and every line below it stays there; "bad" is +0.5.
    S = {}
    for tag, h in (("good", -0.8), ("bad", 0.5)):
        S[tag] = _toy(tag, 1, h, [f"{tag}.a", f"{tag}.b"])
        for k in ("a", "b"):
            S[f"{tag}.{k}"] = _toy(f"{tag}.{k}", 2, h, [f"{tag}.{k}.y"])
            S[f"{tag}.{k}.y"] = _toy(f"{tag}.{k}.y", 1, h, [f"{tag}.{k}"])
    S["top"] = _toy("top", 2, 0.0, ["good", "bad"])
    return S


def test_cpu_tree_simulation_lets_the_opponent_choose_its_best_reply():
    from app.ai.gumbel_common import GumbelNode
    from app.ai.gumbel_mcts_ai import GumbelMCTSAI

    S = _refutation_game()
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.player_number = 1
    ai.rng = random.Random(0)
    ai.move_count = 0
    ai.c_puct_early, ai.c_puct_mid, ai.c_puct_late = 2.0, 1.5, 0.8
    ai.c_puct_early_threshold, ai.c_puct_late_threshold = 15, 40
    ai.rules_engine = SimpleNamespace(get_valid_moves=lambda st, p: list(st.moves))

    def leaf(mstate, is_opp):
        return mstate.to_immutable().h  # already the root player's value

    ai._evaluate_leaf_hybrid = leaf
    root = GumbelNode(move="top", parent=None, prior=1.0, to_move_is_root=False)
    total = 0.0
    for _ in range(80):
        total += ai._run_tree_simulation(_ToyMutable(S, "top"), root, max_depth=10)
    good, bad = root.children["good"], root.children["bad"]
    # Old code: the opponent maximised player 1's value and chose "bad".
    assert good.visit_count > 3 * bad.visit_count, (good.visit_count, bad.visit_count)
    assert total / 80 < -0.4
    assert root.visit_count == 80


# --- heuristic root prior and tree constant ---------------------------------


def test_heuristic_prior_ranks_root_moves_by_their_one_ply_value():
    S = {
        "a": _toy("a", 2, 0.10),
        "b": _toy("b", 2, 0.30),
        "c": _toy("c", 2, -0.20),
        "w": _toy("w", 2, 0.0, winner=1),
        "root": _toy("root", 1, 0.0, ["a", "b", "c", "w"]),
    }
    s = _searcher(S, prior_mode="heuristic")
    logits, _ = s._evaluate_position(S["root"], None, ["a", "b", "c", "w"])
    order = sorted(range(4), key=lambda i: -float(logits[i]))
    assert [["a", "b", "c", "w"][i] for i in order] == ["w", "b", "a", "c"]
    assert float(logits[3]) == 0.0  # the best move has logit 0
    assert abs(float(logits[1]) - (0.30 - 1.0) / 0.02) < 1e-4


def test_tree_cpuct_env(monkeypatch):
    monkeypatch.delenv("RINGRIFT_GUMBEL_TREE_CPUCT", raising=False)
    assert GPUGumbelMCTSConfig().tree_c_puct == 1.5
    monkeypatch.setenv("RINGRIFT_GUMBEL_TREE_CPUCT", "0.5")
    assert GPUGumbelMCTSConfig().tree_c_puct == 0.5


def _concentration(monkeypatch, wave):
    # Player 1 (root) moves again at "top": k0 is worth +0.5, the other nine
    # 0.0. Returns k0's share of 40 simulations.
    monkeypatch.setenv("RINGRIFT_GUMBEL_TREE_WAVE", wave)
    S = {"top": _toy("top", 1, 0.0, [f"k{i}" for i in range(10)])}
    for i in range(10):
        h = 0.5 if i == 0 else 0.0
        S[f"k{i}"] = _toy(f"k{i}", 2, h, [f"k{i}y"])
        S[f"k{i}y"] = _toy(f"k{i}y", 1, h, [f"k{i}"])
    s = _searcher(S)
    s._tree_rng = random.Random(0)
    s._tree_max_depth = 0
    s._tree_nodes = 0
    top = _RRNode(S["top"], 0.0)
    s._tree_phase([top], [0], 40, None, root_player=1)
    k0 = next(c for j, c in top.children.items() if top.moves[j] == "k0")
    return k0.n


def test_heuristic_tree_wave_switch(monkeypatch):
    # Default waves of 32 under virtual loss spread the first 32 simulations
    # over all ten moves whatever their values; waves of 1 (or automatic,
    # 0, for heuristic leaves) follow the values.
    assert _concentration(monkeypatch, "32") < 20
    assert _concentration(monkeypatch, "1") >= 25
    assert _concentration(monkeypatch, "0") >= 25
    monkeypatch.delenv("RINGRIFT_GUMBEL_TREE_WAVE")
    assert GPUGumbelMCTSConfig().tree_wave == 32


def test_tree_reports_real_depth_and_simulations_separately_from_initial_values():
    S = _wide_game(n_root=2, width=2, depth=5)
    s = _searcher(S, simulation_budget=128)
    candidates, _ = _run_halving(s, S)
    stats = s._extract_search_stats(S["root"].moves, 0.0, {})
    assert stats.search_depth == s._last_tree_depth == 5
    assert stats.nodes_explored == s._tree_nodes + 1
    assert stats.total_simulations == 128
    assert sum(stats.visit_counts.values()) == 128 + len(candidates)
    assert sum(stats.depth_counts.values()) == 128
    assert max(stats.depth_counts) == 5
    assert sum(stats.opponent_turn_counts.values()) == 128
    assert stats.opponent_turn_counts[2] > 0
    assert stats.search_mode == "tree"
    assert stats.inference_calls == 0


def test_reply_depth_and_work_are_bounded_by_the_replies_examined():
    S = _wide_game(n_root=16, width=2, depth=4)
    s = _searcher(S, search_mode="reply", simulation_budget=1024)
    candidates, _ = _run_halving(s, S)
    stats = s._extract_search_stats(S["root"].moves, 0.0, {})
    assert stats.search_depth == 2
    assert stats.total_simulations == 32
    assert stats.nodes_explored == 1 + len(candidates) + 32
    assert stats.depth_counts == {2: 32}
    assert stats.opponent_turn_counts == {1: 32}
    assert stats.search_mode == "reply"


def test_forced_move_does_not_inherit_previous_search_evidence():
    from app.ai.gumbel_mcts_ai import GumbelMCTSAI

    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.move_count = 1
    ai._last_search_stats = {"total_simulations": 999}
    ai._last_search_actions = [object()]
    ai.get_valid_moves = lambda state: ["only"]
    assert ai.select_move(None) == "only"
    assert ai.get_search_stats() is None
    assert not ai._last_search_actions


def test_service_coverage_excludes_unvisited_legal_actions():
    from app.main import _summarize_search_stats

    summary = _summarize_search_stats({"visit_counts": {"a": 5, "b": 0, "c": 2}})
    assert summary["visit_count_total"] == 7
    assert summary["visited_actions"] == 2
    assert summary["legal_actions"] == 3


def test_deadline_during_reply_construction_does_not_back_up_a_partial_round(monkeypatch):
    from app.ai import tensor_gumbel_tree as search

    states = _wide_game(n_root=8, width=4, depth=3)
    tree = _searcher(states, search_mode="reply", simulation_budget=128)
    original = tree._advance_forced
    calls = []

    def advance(state):
        calls.append(state)
        return original(state)

    monkeypatch.setattr(tree, "_advance_forced", advance)
    monkeypatch.setattr(search, "decision_expired", lambda: len(calls) >= 2)
    candidates, best = _run_halving(tree, states)
    stats = tree._extract_search_stats(states["root"].moves, 0.0, {})
    assert len(calls) == 2
    assert 0 <= best < len(candidates)
    assert stats.total_simulations == 0
    assert stats.search_depth == 1
    assert sum(stats.visit_counts.values()) == len(candidates)


def test_timed_reply_stops_between_small_balanced_waves(monkeypatch):
    from app.ai import tensor_gumbel_tree as search
    from app.ai.turn_budget import selection_deadline

    states = _wide_game(n_root=8, width=10, depth=3)
    tree = _searcher(states, search_mode="reply", simulation_budget=512)
    original = tree._values_root_view
    batches = []

    def record(nodes, *args, **kwargs):
        batches.append([n.name.split(".")[0] for n in nodes])
        return original(nodes, *args, **kwargs)

    monkeypatch.setattr(tree, "_values_root_view", record)
    monkeypatch.setattr(search, "decision_expired", lambda: len(batches) >= 2)
    with selection_deadline(1000):
        candidates, _ = _run_halving(tree, states)
    assert list(map(len, batches)) == [8, 16]
    assert all(batches[1].count(m) == 2 for m in candidates)
    stats = tree._extract_search_stats(states["root"].moves, 0.0, {})
    assert stats.total_simulations == 16
    assert set(stats.visit_counts.values()) == {3}


def test_timed_tree_spreads_visits_before_first_cutoff(monkeypatch):
    from app.ai import tensor_gumbel_tree as search
    from app.ai.turn_budget import selection_deadline

    states = _wide_game(n_root=8, width=4, depth=3)
    tree = _searcher(states, search_mode="tree", simulation_budget=512, tree_wave=1)
    monkeypatch.setattr(search, "decision_expired", lambda: sum(tree._depth_counts.values()) >= 2)
    with selection_deadline(1000):
        candidates, _ = _run_halving(tree, states)
    stats = tree._extract_search_stats(states["root"].moves, 0.0, {})
    assert stats.total_simulations == len(candidates)
    assert set(stats.visit_counts.values()) == {2}


def test_timing_waves_keep_same_values_and_visits_when_clock_has_room():
    from app.ai.turn_budget import selection_deadline

    states = _wide_game(n_root=8, width=10, depth=3)

    def run():
        tree = _searcher(states, search_mode="reply", simulation_budget=512, rank_noise=False)
        candidates, best = _run_halving(tree, states)
        stats = tree._extract_search_stats(states["root"].moves, 0.0, {})
        return candidates[best], stats.visit_counts, stats.q_values

    expected = run()
    with selection_deadline(5000):
        assert run() == expected


def test_forced_finish_beats_a_high_prior_speculative_root():
    for mode in ("reply", "tree"):
        game = {
            "root": _toy("root", 1, 0., ["slow", "pay"]),
            "slow": _toy("slow", 2, -0.99, ["a", "b"]),
            "pay": _toy("pay", 1, 0., ["won"]),
            "won": _toy("won", 1, 0., winner=1),
            "a": _toy("a", 1, 0., winner=1),
            "b": _toy("b", 1, 0., winner=1),
        }
        tree = _searcher(game, search_mode=mode, simulation_budget=32)
        tree.tree = TensorGumbelTree.create(batch_size=1, max_nodes=8, num_actions=4, device="cpu")
        tree.tree.reset()
        ids = tree.tree.initialize_root(torch.tensor([[0., -14.]]), num_sampled_actions=2, use_root_noise=False)[0]
        moves = [game["root"].moves[i] for i in ids.tolist()]
        idx = tree._sequential_halving_gpu(game["root"], moves, ids, None)
        assert moves[idx] == "pay"
