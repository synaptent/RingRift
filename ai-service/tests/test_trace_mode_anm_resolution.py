from app.game_engine import GameEngine
from app.training.generate_data import create_initial_state


def test_trace_mode_skips_anm_resolution(monkeypatch):
    calls = {"count": 0}

    def _spy(_state):
        calls["count"] += 1

    monkeypatch.setattr(GameEngine, "_resolve_anm_for_current_player", _spy)

    state = create_initial_state()
    move = GameEngine.get_valid_moves(state, state.current_player)[0]
    GameEngine.apply_move(state, move, trace_mode=True)

    assert calls["count"] == 0


def test_non_trace_mode_runs_anm_resolution(monkeypatch):
    calls = {"count": 0}

    def _spy(_state):
        calls["count"] += 1

    monkeypatch.setattr(GameEngine, "_resolve_anm_for_current_player", _spy)

    state = create_initial_state()
    move = GameEngine.get_valid_moves(state, state.current_player)[0]
    GameEngine.apply_move(state, move, trace_mode=False)

    assert calls["count"] == 1
