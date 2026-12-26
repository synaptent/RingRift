"""A model's rating comes from its own network, and only from games that were finished.

No game is played here: the executor is replaced.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.errors import NetworkRequiredError
from app.execution.game_executor import GameExecutor
from app.tournament.distributed_gauntlet import DistributedNNGauntlet, GameTask
from scripts.p2p.handlers.gauntlet import GauntletHandlersMixin


@pytest.fixture
def models(tmp_path: Path) -> Path:
    path = tmp_path / "ai-service" / "models"
    path.mkdir(parents=True)
    (path / "known.pth").touch()
    return path


class Worker(GauntletHandlersMixin):
    def __init__(self, path: Path) -> None:
        self.node_id = "worker"
        self.ringrift_path = str(path)


def executor_with(winner: int | None, outcome: str, seen: list) -> type:
    class Executor:
        def __init__(self, **kwargs) -> None:
            pass

        def run_game(self, player_configs, max_moves):
            seen.append(player_configs)
            return SimpleNamespace(
                winner=winner, outcome=SimpleNamespace(value=outcome), move_count=30, error_message="made-up fault"
            )

    return Executor


def test_a_network_plays_from_the_file_that_was_found(models):
    from app.tournament.distributed_gauntlet import build_player_config

    config = build_player_config("known", models, seed=7)
    assert config["nn_model_id"] == str((models / "known.pth").resolve())
    assert config["require_network"] is True
    with pytest.raises(FileNotFoundError, match="unknown"):
        build_player_config("unknown", models)


@pytest.mark.parametrize("name", ["gmo", "gmo_square8_2p"])
def test_a_name_that_starts_with_gmo_is_a_network_like_any_other(models, name):
    from app.tournament.distributed_gauntlet import build_player_config

    with pytest.raises(FileNotFoundError, match=name):
        build_player_config(name, models)
    (models / f"{name}.pth").touch()
    config = build_player_config(name, models)
    assert config["nn_model_id"] == str((models / f"{name}.pth").resolve())
    assert config["require_network"] is True


@pytest.mark.parametrize("form", ["../outside", "{outside}", "sub/../../outside", "known\n", ""])
def test_only_files_in_the_models_folder_can_play(models, form):
    from app.tournament.distributed_gauntlet import build_player_config

    outside = models.parent / "outside"
    outside.with_suffix(".pth").touch()
    (models / "sub").mkdir()
    (models / ".pth").touch()
    model = form.format(outside=outside)

    with pytest.raises(ValueError, match="is no model ID"):
        build_player_config(model, models)
    seen: list = []
    with patch("app.execution.game_executor.GameExecutor", executor_with(1, "win", seen)):
        result = Worker(models)._run_gauntlet_game_sync("t", model, "heuristic", "square8", 2, models)
    assert seen == []
    assert "is no model ID" in result["error"]


@pytest.mark.parametrize(("model", "baseline"), [("unknown", "heuristic"), ("known", "unknown")])
def test_nobody_plays_for_a_missing_network(tmp_path, models, model, baseline):
    seen: list = []
    with patch("app.execution.game_executor.GameExecutor", executor_with(1, "win", seen)):
        gauntlet = DistributedNNGauntlet(tmp_path / "elo.db", models)
        local = gauntlet._run_game_sync(GameTask("t", model, baseline, "square8_2p", 0), "square8", 2, 500)
        remote = Worker(tmp_path)._run_gauntlet_game_sync("t", model, baseline, "square8", 2, models)

    assert seen == []
    assert local is None
    assert (remote["model_won"], remote["baseline_won"], remote["draw"]) == (False, False, False)
    assert "unknown" in remote["error"]
    assert gauntlet._parse_batch_response({"results": [remote]}) == []


def test_a_worker_lets_the_heuristic_player_play(tmp_path, models):
    seen: list = []
    with patch("app.execution.game_executor.GameExecutor", executor_with(2, "win", seen)):
        result = Worker(tmp_path)._run_gauntlet_game_sync("t", "known", "heuristic", "square8", 2, models)
    assert [player["ai_type"] for player in seen[0]] == ["mcts_25", "heuristic"]
    assert (result["model_won"], result["baseline_won"], result["draw"]) == (False, True, False)


@pytest.mark.parametrize(("winner", "outcome", "expected"), [
    (1, "win", (True, False, False)),
    (2, "win", (False, True, False)),
    (3, "win", (False, False, False)),  # The extra random player won
    (None, "draw", (False, False, True)),
    (None, "timeout", (False, False, True)),
    (None, "error", (False, False, False)),
])
def test_a_worker_reports_who_won(tmp_path, models, winner, outcome, expected):
    with patch("app.execution.game_executor.GameExecutor", executor_with(winner, outcome, [])):
        result = Worker(tmp_path)._run_gauntlet_game_sync("t", "known", "heuristic", "square8", 3, models)
    assert (result["model_won"], result["baseline_won"], result["draw"]) == expected
    assert result.get("error") == ("made-up fault" if outcome == "error" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "status"), [("known", 200), ("unknown", 500)])
async def test_a_quick_check_without_all_games_announces_nothing(tmp_path, models, model, status):
    request = SimpleNamespace(json=AsyncMock(return_value={
        "config_key": "square8_2p", "model_id": model, "baseline_id": "heuristic", "games_per_side": 1,
    }))
    with (
        patch("app.execution.game_executor.GameExecutor", executor_with(1, "win", [])),
        patch("scripts.p2p.handlers.gauntlet.emit_p2p_gauntlet_completed", new_callable=AsyncMock) as announce,
    ):
        response = await Worker(tmp_path).handle_gauntlet_quick_eval(request)

    assert response.status == status
    assert announce.await_count == (1 if status == 200 else 0)
    if status == 200:  # Seat 1 always wins here, so the model wins one of two games
        assert json.loads(response.text)["win_rate"] == 0.5


@pytest.mark.parametrize("network", [None, object()])
@pytest.mark.parametrize("required", [False, True])
def test_the_executor_stops_without_a_required_network(network, required):
    ai = SimpleNamespace(neural_net=network, require_neural_net=False)
    executor = GameExecutor(board_type="square8", num_players=2)
    player = {"ai_type": "mcts_25", "nn_model_id": "known"}
    if required:
        player["require_network"] = True
    with (
        patch("app.ai.factory.AIFactory.create_for_tournament", return_value=ai),
        patch.object(executor, "run_game_with_ais", return_value="played"),
    ):
        if required and network is None:
            with pytest.raises(NetworkRequiredError, match="known"):
                executor.run_game([player, player])
        else:
            assert executor.run_game([player, player]) == "played"
            assert ai.require_neural_net is required
