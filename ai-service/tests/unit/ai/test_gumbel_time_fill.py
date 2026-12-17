"""Gumbel sizes its simulation budget to the configured think time.

Fixed budgets (64/128/200/400) used only 5-10% of each level's stated
time, and made adjacent levels identical.
"""

from types import SimpleNamespace

from app.ai.gumbel_mcts_ai import GumbelMCTSAI


def _bare(think_ms):
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.config = SimpleNamespace(think_time=think_ms, gpu_tree_eval_mode=None)
    return ai


def test_no_estimate_keeps_configured_budget(monkeypatch):
    monkeypatch.setattr(GumbelMCTSAI, "_SECONDS_PER_SIM", {})
    assert _bare(12600)._time_filled_budget(("k",), 200) == 200


def test_fills_about_eighty_percent_of_think_time(monkeypatch):
    monkeypatch.setattr(GumbelMCTSAI, "_SECONDS_PER_SIM", {("k",): 0.004})
    monkeypatch.delenv("RINGRIFT_GUMBEL_FILL_TIME", raising=False)
    monkeypatch.delenv("RINGRIFT_GUMBEL_MAX_SIMS", raising=False)
    # 0.8 * 1.6 s / 4 ms = 320 simulations
    assert _bare(1600)._time_filled_budget(("k",), 64) == 320
    # never below the configured budget, capped at 16384 by default
    assert _bare(100)._time_filled_budget(("k",), 64) == 64
    assert _bare(600000)._time_filled_budget(("k",), 200) == 16384


def test_levels_with_more_time_get_more_simulations(monkeypatch):
    monkeypatch.setattr(GumbelMCTSAI, "_SECONDS_PER_SIM", {("k",): 0.02})
    assert _bare(16000)._time_filled_budget(("k",), 200) > _bare(12600)._time_filled_budget(("k",), 200)


def test_switch_off(monkeypatch):
    monkeypatch.setattr(GumbelMCTSAI, "_SECONDS_PER_SIM", {("k",): 0.004})
    monkeypatch.setenv("RINGRIFT_GUMBEL_FILL_TIME", "0")
    assert _bare(16000)._time_filled_budget(("k",), 200) == 200


def test_rate_estimate_leans_to_the_slower_sample(monkeypatch):
    monkeypatch.setattr(GumbelMCTSAI, "_SECONDS_PER_SIM", {})
    ai = _bare(1000)
    ai._record_time_per_sim(("k",), 1.0, 100)   # 10 ms/sim
    ai._record_time_per_sim(("k",), 0.1, 100)   # 1 ms/sim (a quick move)
    assert abs(GumbelMCTSAI._SECONDS_PER_SIM[("k",)] - 0.0082) < 1e-9


def test_gpu_tree_searcher_takes_each_moves_budget():
    import inspect

    src = inspect.getsource(GumbelMCTSAI._gumbel_mcts_search_gpu_tree)
    # The searcher is built once; its budget must be refreshed per move.
    assert "self._gpu_gumbel_mcts.config.simulation_budget = max(self.simulation_budget, 64)" in src


def test_rate_uses_completed_replies_and_reports_adaptive_limit(monkeypatch):
    ai = _bare(1000)
    ai._use_gpu_tree = True
    ai.simulation_budget = 200
    ai.move_count = 0
    ai.get_valid_moves = lambda _: ["left", "right"]
    ai.maybe_select_swap_move = lambda *_: None
    ai._time_fill_key = lambda _: ("test",)
    ai._time_filled_budget = lambda *_: 800
    measured = []
    ai._record_time_per_sim = lambda key, seconds, count: measured.append(count)

    def run(state, moves):
        ai._last_search_stats = {"total_simulations": 37}
        return moves[0]

    ai._gumbel_mcts_search = run
    assert ai.select_move(None) == "left"
    assert ai.simulation_budget == 200
    assert measured == [37]
    assert ai.get_search_stats()["effective_budget"] == 800
