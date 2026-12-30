from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.models import BoardType
from app.training import game_gauntlet


def test_evaluation_progress_payload_includes_config_key_and_board_type(monkeypatch):
    emitted_payloads = []
    import app.training.elo_recording as elo_recording

    monkeypatch.setattr(elo_recording, "record_gauntlet_match", lambda **kwargs: None)
    monkeypatch.setattr(
        game_gauntlet,
        "_publish_evaluation_progress",
        lambda **kwargs: emitted_payloads.append(kwargs),
    )

    monkeypatch.setattr(game_gauntlet, "create_neural_ai", lambda *args, **kwargs: object())
    monkeypatch.setattr(game_gauntlet, "create_baseline_ai", lambda *args, **kwargs: object())

    def fake_play_single_game(**kwargs):
        return SimpleNamespace(
            candidate_won=True,
            winner=1,
            victory_reason="test",
            move_count=1,
        )

    monkeypatch.setattr(game_gauntlet, "play_single_game", fake_play_single_game)

    game_gauntlet._evaluate_single_opponent(
        baseline=game_gauntlet.BaselineOpponent.RANDOM,
        model_path="dummy",
        board_type=BoardType.SQUARE19,
        games_per_opponent=1,
        num_players=2,
        verbose=False,
        model_getter=None,
        model_type="cnn",
        early_stopping=False,
        early_stopping_confidence=0.95,
        early_stopping_min_games=1,
        parallel_games=1,
    )

    assert emitted_payloads, "Expected evaluation progress events to be published"
    payload = emitted_payloads[-1]
    assert payload["board_type"] == BoardType.SQUARE19
    assert payload["baseline_name"] == "random"
    assert payload["games_per_opponent"] == 1
    assert payload["num_players"] == 2
    assert payload["result"]["wins"] == 1
    assert payload["result"]["games"] == 1


@pytest.mark.parametrize(("parallel_opponents", "parallel_games"), [(False, 1), (False, 2), (True, 1)])
@pytest.mark.parametrize("report_only", [True, False])
def test_diagnostic_does_not_rate_record_or_publish(monkeypatch, parallel_opponents, parallel_games, report_only):
    monkeypatch.setattr(game_gauntlet, "verify_model_architecture", lambda *a: (True, ""))
    monkeypatch.setattr(game_gauntlet, "_allow_parallel_opponents", lambda: True)
    monkeypatch.setattr(game_gauntlet, "create_neural_ai", lambda *a, **k: object())
    monkeypatch.setattr(game_gauntlet, "create_baseline_ai", lambda *a, **k: object())
    play = Mock(return_value=SimpleNamespace(candidate_won=True, winner=1, move_count=1, victory_reason="test"))
    monkeypatch.setattr(game_gauntlet, "play_single_game", play)
    rating, progress, completed, recording, db = (Mock() for _ in range(5))
    recording.return_value = None
    monkeypatch.setattr("app.training.elo_recording.record_gauntlet_match", rating)
    monkeypatch.setattr(game_gauntlet, "_publish_evaluation_progress", progress)
    monkeypatch.setattr(game_gauntlet, "_emit_gauntlet_result_event", completed)
    monkeypatch.setattr(game_gauntlet, "_create_gauntlet_recording_config", recording)
    monkeypatch.setattr("app.training.gauntlet_results_db.get_gauntlet_db", db)
    extra = {"report_only": True} if report_only else {}
    result = game_gauntlet.run_baseline_gauntlet(
        model_path="fake.pth", board_type=BoardType.SQUARE8, games_per_opponent=2,
        opponents=[game_gauntlet.BaselineOpponent.RANDOM, game_gauntlet.BaselineOpponent.HEURISTIC],
        parallel_opponents=parallel_opponents, parallel_games=parallel_games, **extra,
    )
    assert result.total_wins == result.total_games == 4
    assert rating.call_count == (0 if report_only else 4)
    assert progress.call_count == (0 if report_only or parallel_games > 1 else 4)
    assert completed.call_count == recording.call_count == db.call_count == (0 if report_only else 1)
    if report_only:
        assert all(call.kwargs["recording_config"] is None for call in play.call_args_list)
