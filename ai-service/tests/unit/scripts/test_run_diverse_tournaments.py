"""The tournament starter asks for the games it promises. No game is played here."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.models import BoardType
from scripts import (
    run_distributed_selfplay as program,
    run_diverse_tournaments as starter,
    run_tournament,
)


def _understood(command: list[str]):
    """The options as the started program understands them."""
    with patch.object(sys, "argv", command):
        return program.parse_args()


def _config(**changes) -> starter.TournamentConfig:
    return starter.TournamentConfig(
        **{"board_type": "hex8", "num_players": 3, "num_games": 7, "output_path": "/x/games.jsonl", **changes}
    )


@pytest.mark.parametrize("rules", ["classic", "standard", "sudden-death"])
def test_a_local_round_mixes_the_players_and_has_the_rules_asked_for(rules):
    """It asked with --engine-mode, which the program accepts and ignores, so nothing was mixed."""
    done = SimpleNamespace(returncode=0, stdout="Games completed: 7\nSamples generated: 9\n", stderr="")
    with patch.object(starter.subprocess, "run", return_value=done) as run:
        result = starter.run_tournament_local(_config(seed=5, rules=rules))
    asked = _understood(run.call_args.args[0][1:])
    assert (asked.distributed_engine_mode, asked.rules, asked.seed) == ("diverse", rules, 5)
    assert (asked.board, asked.num_players, asked.num_games) == ("hex8", 3, 7)
    assert asked.output == "file:///x/games.jsonl"
    assert (result.success, result.games_completed, result.samples_generated) == (True, 7, 9)


def test_a_remote_round_asks_for_the_same(tmp_path):
    """The home folder was in single quotes, so the shell didn't fill it in."""
    asked = []

    async def start(*command, **_):
        asked.append(command[-1])

        async def communicate():
            return b"Games completed: 7\n", None

        return SimpleNamespace(returncode=0, communicate=communicate)

    host = starter.ClusterHost(name="h", ssh_host="h.test", ringrift_path="~/ai-service")
    with patch.object(starter.asyncio, "create_subprocess_exec", start):
        result = asyncio.run(starter.run_tournament_remote(host, _config(rules="standard")))
    assert result.success
    assert "--distributed-engine-mode diverse --rules standard" in asked[0]
    assert asked[0].endswith('--output "file://$HOME/ai-service/data/tournaments/games.jsonl"')


def test_every_round_has_its_own_files_and_games(tmp_path):
    rounds = []

    def play(configs):
        rounds.append(configs)
        if len(rounds) == 2:
            raise KeyboardInterrupt
        return [starter.TournamentResult(configs[0], "local", True, 7, 9, 1.0)]

    command = ["x", "--board-types", "hex8", "--player-counts", "2", "--seed", "5", "--interval-hours", "0", "--output-dir"]
    names = iter(["first", "second"])
    with (
        patch.object(sys, "argv", [*command, str(tmp_path)]),
        patch.object(starter, "run_tournament_round_local", play),
        patch.object(starter, "get_output_path", lambda *_: next(names)),
        pytest.raises(KeyboardInterrupt),
    ):
        starter.main()
    assert [configs[0].output_path for configs in rounds] == ["first", "second"]
    assert [configs[0].seed for configs in rounds] == [5, 5 + starter.SEEDS_PER_ROUND]


@pytest.mark.parametrize("success, code", [(True, 0), (False, 1)])
def test_a_failed_round_does_not_report_success(success, code, tmp_path):
    def play(configs):
        return [starter.TournamentResult(configs[0], "local", success, 0, 0, 1.0)]

    command = ["x", "--board-types", "hex8", "--player-counts", "2", "--rules", "standard", "--output-dir"]
    with (
        patch.object(sys, "argv", [*command, str(tmp_path)]),
        patch.object(starter, "run_tournament_round_local", play),
    ):
        assert starter.main() == code
    saved = json.loads((tmp_path / "round_1_results.json").read_text())
    assert saved[0]["config"]["rules"] == "standard"
    assert "_standard_" in Path(saved[0]["config"]["output_path"]).name


def test_smaller_computers_can_be_let_in(tmp_path):
    hosts = tmp_path / "hosts.yaml"
    hosts.write_text("hosts:\n  small: {ssh_host: a.test, memory_gb: 32}\n  large: {ssh_host: b.test, memory_gb: 96}\n")
    assert [host.name for host in starter.load_cluster_hosts(hosts)] == ["large"]
    assert [host.name for host in starter.load_cluster_hosts(hosts, min_memory_gb=16)] == ["small", "large"]


@pytest.mark.parametrize("orchestrator", ["local", "distributed"])
def test_the_common_tournament_program_can_start_it(orchestrator, tmp_path):
    """It always failed: it used three options that the starter doesn't have."""
    command = f"x diverse --orchestrator {orchestrator} --games 4 --rules standard --continuous --interval 1800"
    args = run_tournament.create_parser().parse_args(command.split()[1:])
    seen = []

    async def main_async(options):
        seen.append(options)
        return 0

    with patch.object(sys, "argv", ["x"]), patch.object(starter, "main_async", main_async):
        assert run_tournament.run_diverse_tournament(args, None) == 0
    assert (seen[0].games_per_config, seen[0].rules, seen[0].interval_hours) == (4, "standard", 0.5)
    assert seen[0].distributed is (orchestrator == "distributed")


def test_only_networks_made_for_the_game_are_offered(tmp_path):
    for name in ("canonical_hex8_2p", "canonical_hex8_3p", "sq8_2p_old", "nameless", "hex8_2p_mps"):
        (tmp_path / f"{name}.pth").touch()
    pool = program.scan_model_pool(BoardType.HEX8, 2, str(tmp_path), include_baselines=False)
    assert [entry.model_id for entry in pool] == ["canonical_hex8_2p"]


def test_a_player_without_a_network_is_told_so():
    pool = [program.ModelPoolEntry("mcts_heuristic", "", ["mcts"]), program.ModelPoolEntry("net", "/x/net.pth", ["descent"])]
    made = []
    with patch.object(program, "_create_ai_instance", lambda kind, player, config: made.append((kind.value, config))):
        for game in range(40):
            program.build_ai_pool(game, [1, 2], "diverse", 1, BoardType.HEX8, "full", pool)
    configs = dict(made)
    assert configs["mcts"].nn_model_id is None and configs["mcts"].use_neural_net is False
    assert configs["descent"].nn_model_id == "net" and configs["descent"].use_neural_net is None
