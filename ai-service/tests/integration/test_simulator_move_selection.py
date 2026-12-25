"""Every simulator game stores how its moves were really chosen, not only what was asked for."""

from __future__ import annotations

import itertools
import json
import sys
from types import SimpleNamespace

import pytest
import torch

import scripts.import_gpu_selfplay_to_db as importer
from app.ai.gpu_parallel_games import ParallelGameRunner
from app.coordination import event_router, selfplay_orchestrator
from app.coordination.stage_events import StageCompletionResult
from app.db.game_replay import GameReplayDB
from app.utils import resource_guard
from scripts import run_gpu_selfplay as script

ANNOUNCE = script._emit_gpu_selfplay_complete  # The fixture below replaces it


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    """Leave out the message that tells other programs about finished games."""
    monkeypatch.setattr(script, "_emit_gpu_selfplay_complete", lambda **_: None)


class FlatPolicy(torch.nn.Module):
    """A network that likes every move equally, or fails when told to."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.fails = False

    def forward(self, features, return_policy=True):
        if self.fails:
            raise RuntimeError("no memory")
        logits = torch.zeros((features.shape[0], 64))
        return torch.zeros((features.shape[0], 1)), logits, logits


@pytest.fixture
def policy(monkeypatch):
    network = FlatPolicy()

    def load(runner, model_path=None):
        runner.policy_model = network
        runner.use_policy_selection = True
        return True

    monkeypatch.setattr(ParallelGameRunner, "load_policy_model", load)
    return network


def _generator(**settings):
    return script.GPUSelfPlayGenerator(
        board_size=8, board_type="square8", num_players=2, batch_size=1, max_moves=400,
        device=torch.device("cpu"), canonical_export=True, seed=1, **settings,
    )


def _names(records):
    return [record["metadata"]["move_selection"] for record in records]


@pytest.mark.parametrize(("settings", "expected"), [
    ({"engine_mode": "random-only"}, "center-random"),
    # It says so in the log, but recording the policy doesn't switch the weights on.
    ({"engine_mode": "random-only", "record_policy": True}, "center-random"),
    ({"use_heuristic_selection": True}, "heuristic-weights"),
    ({"use_heuristic_selection": True, "engine_mode": "random-only"}, "heuristic-weights"),
])
def test_the_name_says_what_ran_whatever_was_asked_for(settings, expected):
    assert _names(_generator(**settings).generate_games(1)) == [expected]


@pytest.fixture
def fail_in_batch(policy, monkeypatch):
    """Let the network fail in one batch, counted from 1, of all that follow."""
    def start(number):
        play, batches = script.GPUSelfPlayGenerator.generate_batch, itertools.count(1)

        def generate(self, **kwargs):
            policy.fails = next(batches) == number
            return play(self, **kwargs)

        monkeypatch.setattr(script.GPUSelfPlayGenerator, "generate_batch", generate)
    return start


def test_a_network_that_failed_is_named_for_that_batch_only(fail_in_batch):
    generator = _generator(use_policy=True)
    fail_in_batch(1)
    with pytest.raises(script.MissingPlayerError, match="after batch 1 of 1.*no memory"):
        generator.generate_games(1)
    assert _names(generator.generate_games(1)) == ["policy-network"]
    assert generator.get_statistics()["games_by_move_selection"] == {
        "policy-network+center-random": 1, "policy-network": 1,
    }


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Start the script as from the command line. Returns its games and its statistics."""
    def start(*options):
        monkeypatch.setattr(script, "HAS_COORDINATION", False)
        monkeypatch.setattr(resource_guard, "get_degradation_level", lambda: 0)  # A busy computer changes the count
        monkeypatch.setattr(sys, "argv", [
            "simulator", "--board", "square8", "--num-players", "2", "--num-games", "1", "--batch-size", "1",
            "--output-dir", str(tmp_path), "--seed", "1", "--skip-resource-check", *options,
        ])
        script.main()
        (file,) = tmp_path.glob("*.jsonl")
        return (
            [json.loads(line) for line in file.read_text().splitlines()],
            json.loads((tmp_path / "stats.json").read_text()),
        )
    return start


@pytest.mark.parametrize(("options", "expected"), [
    (["--engine-mode", "random"], "center-random"),
    (["--engine-mode", "policy-only", "--use-policy"], "policy-network"),
    (["--engine-mode", "gumbel-mcts"], "policy-network"),  # It doesn't search
    (["--persona", "aggressive"], "heuristic-weights"),
])
def test_the_command_line_gives_true_names_too(run, policy, options, expected):
    games, stats = run(*options)
    assert _names(games) == [expected]
    assert stats["games_by_move_selection"] == {expected: 1}


def test_only_random_games_are_called_random(run):
    games, _ = run("--engine-mode", "random")
    assert [game["engine_mode"] for game in games] == ["random-only"]


@pytest.mark.parametrize(("options", "missing"), [
    ([], "--use-heuristic"),
    (["--engine-mode", "heuristic-only"], "--use-heuristic"),
    (["--engine-mode", "maxn"], "--use-heuristic"),  # The simulator has no such player
    (["--engine-mode", "nnue-guided"], "--use-heuristic"),  # It never asks its network
    (["--engine-mode", "nnue-guided", "--use-heuristic"], "nnue_square8_2p.pt"),
    (["--engine-mode", "policy-only"], "--use-policy"),
    (["--engine-mode", "policy-only", "--use-heuristic"], "--use-policy"),
    (["--engine-mode", "policy-only", "--use-policy"], "nnue_policy_square8_2p.pt"),
    (["--engine-mode", "gumbel-mcts", "--policy-model", "other.pt"], "other.pt"),
])
def test_a_mode_without_its_player_plays_nothing(run, tmp_path, monkeypatch, options, missing):
    monkeypatch.setattr(script, "BatchNNUEEvaluator", lambda **_: SimpleNamespace(available=False))
    monkeypatch.setattr(ParallelGameRunner, "load_policy_model", lambda runner, model_path=None: False)
    with pytest.raises(SystemExit) as stopped:
        run(*options)
    assert missing in stopped.value.code
    assert "\n" not in stopped.value.code
    assert not list(tmp_path.iterdir())


def test_a_run_ends_after_the_batch_in_which_its_network_failed(run, fail_in_batch, tmp_path):
    fail_in_batch(2)
    with pytest.raises(SystemExit) as stopped:
        run("--engine-mode", "policy-only", "--use-policy", "--num-games", "3")
    assert "after batch 2 of 3" in stopped.value.code
    assert "no memory" in stopped.value.code
    (file,) = tmp_path.iterdir()  # No stats.json, which stands for a finished run
    games = [json.loads(line) for line in file.read_text().splitlines()]
    assert _names(games) == ["policy-network", "policy-network+center-random"]


@pytest.fixture
def announced(monkeypatch):
    """What other programs hear of a run: the stage events, and the results for the curriculum."""
    events, results = [], []

    async def from_core(**event):
        events.append(event)

    monkeypatch.setattr(script, "_emit_gpu_selfplay_complete", ANNOUNCE)
    monkeypatch.setattr(event_router, "publish_sync", lambda **event: events.append(event))
    monkeypatch.setattr(selfplay_orchestrator, "emit_selfplay_completion", from_core)
    monkeypatch.setattr(script, "HAS_CURRICULUM_FEEDBACK", True)
    monkeypatch.setattr(script, "record_selfplay_game", lambda config, outcome: results.append((config, outcome)))
    return events, results


def test_a_finished_run_is_announced_once_with_its_stored_games(run, announced):
    games, stats = run("--engine-mode", "random", "--num-games", "3", "--batch-size", "2")
    assert (len(games), stats["total_games"]) == (3, 4)  # The last batch played one too many

    ((event,), results) = announced
    payload = event["payload"]
    assert event["event_type"] == event_router.StageEvent.GPU_SELFPLAY_COMPLETE
    assert payload["success"] is True
    assert payload["games_generated"] == payload["games_count"] == payload["games_completed"] == 3
    assert payload["total_samples"] == sum(game["move_count"] for game in games)
    assert results == [("square8_2p", {0: 0, 1: 1}.get(game["winner"], -1)) for game in games]
    # The router makes the pipeline's result of these fields, and leaves out those that it doesn't know
    assert {"games_generated", "board_type", "num_players"} <= set(StageCompletionResult.__dataclass_fields__)


def test_a_run_that_stops_half_way_is_not_announced(run, fail_in_batch, announced):
    fail_in_batch(2)
    with pytest.raises(SystemExit):
        run("--engine-mode", "policy-only", "--use-policy", "--num-games", "3")
    assert announced == ([], [])


def test_the_nnue_mode_says_that_the_weights_chose_its_moves(monkeypatch):
    monkeypatch.setattr(script, "BatchNNUEEvaluator", lambda **_: SimpleNamespace(available=True))
    generator = _generator(engine_mode="nnue-guided", use_heuristic_selection=True)
    assert _names(generator.generate_games(1)) == ["heuristic-weights"]


@pytest.mark.parametrize(("name", "stored"), [
    ("linear", {
        "name": "LinearDecaySchedule",
        "initial_temp": 1.0, "final_temp": 0.3, "decay_start": 15, "decay_end": 60,
    }),
    ("cosine", {
        "name": "CosineAnnealingSchedule",
        "initial_temp": 1.2, "final_temp": 0.1, "period_moves": 60, "num_cycles": 1,
    }),
])
def test_a_schedule_sets_the_temperature_of_every_step(run, monkeypatch, name, stored):
    used = []  # Moves recorded so far, and the temperature of the next step
    step = ParallelGameRunner._step_games

    def watch(runner, weights_list=None):
        used.append((int(runner.state.move_count[0]), runner.temperature))
        return step(runner, weights_list)

    monkeypatch.setattr(ParallelGameRunner, "_step_games", watch)
    games, stats = run("--use-heuristic", "--temperature", "3", "--temperature-schedule", name, "--num-games", "2")

    schedule = script.TEMPERATURE_SCHEDULES[name]
    assert used == [(moves, schedule.get_temperature(moves)) for moves, _ in used]
    assert [temperature for moves, temperature in used if moves == 0].count(stored["initial_temp"]) >= 2
    assert min(temperature for _, temperature in used) < 0.5
    assert len(games) == 2
    for settings in [stats["selection_settings"], *(game["metadata"]["selection_settings"] for game in games)]:
        assert settings["temperature_schedule"] == stored
        assert settings["temperature"] == stored["initial_temp"]


@pytest.mark.parametrize("options", [
    ["adaptive"], ["elo_adaptive"], ["curriculum"],
    ["linear", "--temperature-mix", "uniform"],
    ["linear", "--quality-tier", "hybrid"],
    ["linear", "--quality-tier", "maxn"],
])
def test_a_schedule_that_would_not_work_is_refused(run, tmp_path, options):
    with pytest.raises(SystemExit) as stopped:
        run("--temperature-schedule", *options)
    assert stopped.value.code == 2
    assert not list(tmp_path.iterdir())


def test_name_and_settings_reach_the_database(tmp_path):
    generator = _generator(use_heuristic_selection=True, temperature=0.7, random_opening_moves=4)
    settings = {
        "temperature": 0.7, "temperature_mix": None, "temperature_schedule": None,
        "weight_noise": 0.0, "random_opening_moves": 4,
    }
    (game,) = generator.generate_games(1)
    assert game["metadata"]["selection_settings"] == settings
    assert generator.get_statistics()["selection_settings"] == settings

    older = {**game, "game_id": "older"}
    del older["metadata"]
    database = GameReplayDB(str(tmp_path / "games.db"))
    for record, name, stored_settings in (
        (game, "heuristic-weights", settings), (older, "unknown", None),
    ):
        assert importer.import_game(database, record, "file")
        row = database.get_game_metadata(f"gpu_square8_{record['game_id']}")
        stored = json.loads(row["metadata_json"])
        assert stored["move_selection"] == name
        assert stored["selection_settings"] == stored_settings


@pytest.mark.parametrize(("settings", "used"), [
    ({"use_heuristic_selection": True, "engine_mode": "random-only"}, 0.3),
    ({"use_heuristic_selection": True}, 0.0),  # The script passes its own weights, without noise
    ({"engine_mode": "random-only"}, 0.0),  # No weights are used
])
def test_noise_that_was_not_used_is_not_stored(settings, used, monkeypatch):
    calls = []
    add_noise = ParallelGameRunner._apply_weight_noise
    monkeypatch.setattr(
        ParallelGameRunner, "_apply_weight_noise",
        lambda self, weights: calls.append(1) or add_noise(self, weights),
    )
    (game,) = _generator(weight_noise=0.3, noise_scale=0.2, **settings).generate_games(1)
    stored = game["metadata"]["selection_settings"]
    assert stored["weight_noise"] == used
    assert "noise_scale" not in stored
    if used:
        assert calls


def test_a_game_stores_the_temperature_of_its_own_batch():
    generator = _generator(temperature_mix="uniform", engine_mode="random-only")
    records = generator.generate_games(3)
    temperatures = [record["metadata"]["selection_settings"]["temperature"] for record in records]
    assert temperatures == generator.mix_temperatures[:3]
