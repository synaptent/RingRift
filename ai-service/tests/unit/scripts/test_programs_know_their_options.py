"""Programs that start other programs use options that those really have. Nothing is started here."""

from __future__ import annotations

import argparse
import importlib
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.training.background_selfplay import BackgroundSelfplayManager
from app.training.train_validation import fresh_data_command
from scripts import (
    parallel_training_orchestrator,
    run_bulk_canonical_generation,
    run_multiconfig_nnue_training,
    run_tournament,
)

AI_SERVICE = Path(__file__).resolve().parents[3]


class Understood(BaseException):
    """Ends the started program as soon as it has read its options."""


def _stop_after_reading(monkeypatch):
    read = argparse.ArgumentParser.parse_args

    def parse_args(self, args=None, namespace=None):
        raise Understood(read(self, args, namespace))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_args)


def _understood(monkeypatch, command: list[str]):
    """The options of ``command`` (from the program's name on) as the program itself reads them."""
    program, *options = command
    program = program.removesuffix(".py").split("scripts/")[-1]
    module = importlib.import_module(program if program.startswith("app.") else f"scripts.{program}")
    monkeypatch.setattr(sys, "argv", [program, *options])
    with monkeypatch.context() as inner:
        _stop_after_reading(inner)
        with pytest.raises(Understood) as stopped:
            module.main()
    return stopped.value.args[0]


def _tournament(monkeypatch, *options: str):
    args = run_tournament.create_parser().parse_args(options)
    with monkeypatch.context() as inner:
        inner.setattr(sys, "argv", [])
        _stop_after_reading(inner)
        with pytest.raises(Understood) as stopped:
            run_tournament.MODE_HANDLERS[args.mode](args, None)
    return stopped.value.args[0]


def test_the_network_tournament_plays_its_games(monkeypatch):
    got = _tournament(monkeypatch, "models", "--board", "hex8", "--players", "3", "--games", "7")
    assert (got.board, got.players, got.games, got.run, got.no_baselines) == ("hex8", 3, 7, True, True)
    assert not _tournament(monkeypatch, "models", "--include-baselines", "--continuous").no_baselines


def test_the_ladder_tournament_gets_every_level(monkeypatch):
    got = _tournament(
        monkeypatch, "--seed", "5", "distributed", "--board", "hexagonal", "--players", "3",
        "--tiers", "D2-D4", "--workers", "6", "--games", "9",
    )
    assert (got.board, got.num_players, got.tiers) == ("hex", 3, "D2,D3,D4")
    assert (got.workers, got.games_per_matchup, got.seed) == (6, 9, 5)


def test_the_ssh_tournament_reads_the_hosts_file(monkeypatch):
    got = _tournament(monkeypatch, "--output-dir", "out", "ssh", "--hosts", "hosts.yaml", "--tiers", "D1-D3")
    assert (got.config, got.hosts, got.tiers, got.output_dir) == ("hosts.yaml", None, "D1-D3", "out")


@pytest.mark.parametrize(
    ("specs", "expected"),
    [(["D4"], ("D4", None, None)), (["mcts", "D2"], (None, "mcts", "D2")), (["descent"], (None, "descent", None))],
)
def test_the_pool_tournament_knows_its_players(monkeypatch, specs, expected):
    got = _tournament(monkeypatch, "eval", "--pool", "square8_3p_baseline", "--games", "3", "--ai-specs", *specs)
    assert (got.tier, got.engine, got.opponent) == expected
    assert (got.pool, got.num_games) == ("square8_3p_baseline", 3)


def test_the_pool_tournament_refuses_a_third_player():
    args = run_tournament.create_parser().parse_args(["eval", "--pool", "x", "--ai-specs", "D1", "D2", "D3"])
    assert run_tournament.run_eval_tournament(args, None) == 2


def _commands(monkeypatch) -> list[list[str]]:
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    return commands


def test_bulk_generation(monkeypatch, tmp_path):
    commands = _commands(monkeypatch)
    run_bulk_canonical_generation.run_selfplay_for_config("hex8", 3, 12, tmp_path / "games.db")
    got = _understood(monkeypatch, commands[0][1:])
    assert (got.num_players, got.num_games, got.db) == (3, 12, str(tmp_path / "games.db"))
    with pytest.raises(SystemExit):  # Games that nobody checked are not canonical
        run_bulk_canonical_generation.parse_args(["--skip-parity"])


def test_forced_training_of_small_networks(monkeypatch, tmp_path):
    commands = _commands(monkeypatch)
    status = SimpleNamespace(board="square8", num_players=2, needs_training=True)
    run_multiconfig_nnue_training.run_multiconfig_training([status], ["a.db", "b.db"], str(tmp_path), epochs=4)
    got = _understood(monkeypatch, commands[0][1:])
    assert (got.db, got.num_players, got.epochs) == (["a.db", "b.db"], 2, 4)


def test_training_on_other_computers(monkeypatch):
    sent = []
    monkeypatch.setattr(
        parallel_training_orchestrator, "run_ssh_command", lambda _ssh, command, **_kw: (sent.append(command), (True, ""))[1]
    )
    job = parallel_training_orchestrator.TrainingJob.from_config("hex8_3p")
    job.node = parallel_training_orchestrator.NodeStatus("n", "ssh n", 96, "/x")
    assert parallel_training_orchestrator.start_training_job(job, epochs=3)
    command = shlex.split(re.search(r"-m (app\.training\.train .*?) >", sent[0])[1])
    got = _understood(monkeypatch, command)
    assert (got.board_type, got.num_players, got.epochs, got.data_path) == ("hex8", 3, 3, None)


def test_games_in_the_background(monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda command, **_kw: started.append(command) or SimpleNamespace(pid=1))
    config = {"board": "hex8", "players": 3, "games_per_iter": 5, "selfplay_engine_mode": "mixed"}
    task = BackgroundSelfplayManager(tmp_path).start_background_selfplay(config, iteration=1)
    got = _understood(monkeypatch, started[0][1:])
    assert (got.board_type, got.num_players, got.num_games, got.engine_mode) == ("hex8", 3, 5, "mixed")
    assert got.record_db == str(task.staging_db_path)


def test_the_advice_for_stale_data(monkeypatch):
    got = _understood(monkeypatch, shlex.split(fresh_data_command("hex8", 3))[1:])
    assert (got.board_type, got.num_players, got.include_remote) == ("hex8", 3, True)


@pytest.mark.parametrize(
    ("script", "program"),
    [
        ("auto_train_v3_pipeline.sh", "run_nn_training_baseline"),
        ("auto_train_v3_pipeline.sh", "run_model_elo_tournament"),
        ("validate_new_models.sh", "evaluate_ai_models"),
        ("cluster_vast_setup.sh", "generate_gumbel_selfplay"),
    ],
)
def test_shell_scripts(monkeypatch, script, program):
    text = (AI_SERVICE / "scripts" / script).read_text().replace("\\\n", " ")
    line = re.search(rf"scripts/{program}\.py[^\n|>]*", text)[0].removesuffix(" 2")
    values = {"BOARD_TYPE": "hexagonal", "board_type": "hexagonal"}
    line = re.sub(r"\$\{?(\w+)[^\s\"}]*\}?", lambda name: values.get(name[1], "2"), line)
    _understood(monkeypatch, shlex.split(line))
