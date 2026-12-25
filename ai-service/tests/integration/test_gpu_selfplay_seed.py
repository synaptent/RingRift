"""The seed given to the GPU simulator decides its games, and the seed used is stored.

These games are played on the CPU, where the same seed must repeat them exactly.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from app.utils import resource_guard
from scripts import run_gpu_selfplay as script

AI_SERVICE = Path(__file__).resolve().parents[2]

SETTINGS = {
    "plain": {"engine_mode": "random-only"},
    "weights": {"use_heuristic_selection": True},
    # The simulator draws noisy weights itself only when the script gives it none.
    "weights and noise": {"use_heuristic_selection": True, "weight_noise": 0.3, "engine_mode": "random-only"},
    "mixed temperatures": {"temperature_mix": "random", "engine_mode": "random-only"},
}


def _moves(records: list[dict]) -> list[str]:
    return [json.dumps(record["moves"], sort_keys=True) for record in records]


def _play(seed: int | None, games: int = 4, **settings) -> list[dict]:
    """Play square8 games in batches of two."""
    random.seed()  # What the process did before must not matter
    torch.seed()
    return script.GPUSelfPlayGenerator(
        board_size=8, board_type="square8", num_players=2, batch_size=2, max_moves=400,
        device=torch.device("cpu"), canonical_export=True, seed=seed, **settings,
    ).generate_games(games)


@pytest.mark.parametrize("settings", SETTINGS.values(), ids=SETTINGS.keys())
def test_the_seed_decides_the_games(settings):
    first = _play(7, **settings)
    assert _moves(_play(7, **settings)) == _moves(first)
    # Neither another seed nor another batch repeats a game.
    assert len({*_moves(first), *_moves(_play(8, **settings))}) == 8


def test_every_game_stores_the_seeds_it_was_played_with():
    records = _play(0, engine_mode="random-only")
    assert {record["seed"] for record in records} == {0}
    assert [record["batch_seed"] for record in records] == [
        script.derive_seed(0, batch) for batch in (0, 0, 1, 1)
    ]


def test_a_second_call_goes_on_with_new_games():
    generator = script.GPUSelfPlayGenerator(
        board_size=8, board_type="square8", num_players=2, batch_size=2, max_moves=400,
        device=torch.device("cpu"), canonical_export=True, seed=3, engine_mode="random-only",
    )
    assert len({*_moves(generator.generate_games(2)), *_moves(generator.generate_games(2))}) == 4


@pytest.fixture
def quiet(monkeypatch):
    """Leave out the message that tells other programs about finished games."""
    monkeypatch.setattr(script, "_emit_gpu_selfplay_complete", lambda **_: None)


def _run(folder: Path, seed: int | None) -> tuple[int, list[dict]]:
    """Return the seed in stats.json and the games of one whole run."""
    script.run_gpu_selfplay(
        "square8", 2, 2, str(folder), batch_size=2, max_moves=400, seed=seed, canonical_export=True,
        engine_mode="random-only",
    )
    (games,) = folder.glob("*.jsonl")
    records = [json.loads(line) for line in games.read_text().splitlines()]
    stored = json.loads((folder / "stats.json").read_text())["seed"]
    assert [record["seed"] for record in records] == [stored, stored]
    return stored, records


def test_a_run_without_a_seed_gets_a_fresh_one_that_repeats_it(tmp_path, quiet):
    seed, records = _run(tmp_path / "first", None)
    other_seed, other_records = _run(tmp_path / "other", None)
    assert seed != other_seed
    assert not {*_moves(records)} & {*_moves(other_records)}

    again, repeated = _run(tmp_path / "again", seed)
    assert again == seed
    assert _moves(repeated) == _moves(records)


def test_another_process_repeats_the_games(tmp_path):
    code = (
        "import sys; from scripts.run_gpu_selfplay import run_gpu_selfplay; "
        "run_gpu_selfplay('square8', 2, 2, sys.argv[1], batch_size=2, max_moves=400, seed=5, "
        "use_heuristic_selection=True, canonical_export=True)"
    )
    games = []
    for hash_seed in ("1", "2"):
        folder = tmp_path / hash_seed
        subprocess.run(
            [sys.executable, "-c", code, str(folder)],
            cwd=AI_SERVICE, check=True, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": ".", "PYTHONHASHSEED": hash_seed, "RINGRIFT_FORCE_CPU": "1"},
        )
        (file,) = folder.glob("*.jsonl")
        games.append(_moves([json.loads(line) for line in file.read_text().splitlines()]))
    assert games[0] == games[1]


def test_the_quality_tier_stores_its_seed(tmp_path, quiet):
    for seed in (0, None):
        stats = script.run_quality_tier_selfplay("square8", 2, 0, str(tmp_path), "maxn", seed=seed)
        assert json.loads((tmp_path / "stats.json").read_text())["seed"] == stats["seed"]
        assert stats["seed"] == 0 if seed == 0 else stats["seed"] is not None


@pytest.fixture
def seeds_from_command(monkeypatch, tmp_path):
    """Return the seeds (or another setting) that a command line passes on, without playing games."""
    for check in ("check_disk_space", "check_memory", "check_gpu_memory"):
        monkeypatch.setattr(resource_guard, check, lambda *_, **__: True)
    monkeypatch.setattr(resource_guard, "get_degradation_level", lambda: 0)
    monkeypatch.setattr(script, "HAS_COORDINATION", False)

    class Stop(Exception):
        pass

    def seeds(*options: str, rounds: int = 1, setting: str = "seed") -> list[int | None]:
        passed = []

        def stop_after_rounds(_seconds):
            if len(passed) == rounds:
                raise Stop

        for function in ("run_gpu_selfplay", "run_quality_tier_selfplay"):
            monkeypatch.setattr(script, function, lambda **kwargs: passed.append(kwargs[setting]))
        monkeypatch.setattr(script.time, "sleep", stop_after_rounds)
        monkeypatch.setattr(sys, "argv", [
            "run_gpu_selfplay.py", "--board", "square8", "--num-players", "2", "--batch-size", "2",
            "--output-dir", str(tmp_path), *options,
        ])
        if "--continuous" in options:
            with pytest.raises(Stop):
                script.main()
        else:
            script.main()
        return passed

    return seeds


@pytest.mark.parametrize("tier", [(), ("--quality-tier", "maxn")], ids=["bulk", "maxn"])
def test_the_command_passes_its_seed_on(seeds_from_command, tier):
    assert seeds_from_command(*tier, "--seed", "0") == [0]
    assert seeds_from_command(*tier, "--seed", "11") == [11]
    assert seeds_from_command(*tier) == [None]  # The run then draws a fresh one


@pytest.mark.parametrize(("level", "asked", "made"), [
    (0, 100, 100), (2, 100, 50), (3, 100, 25), (3, 12, 10), (2, 4, 4), (3, 4, 4),
])
def test_a_busy_computer_never_makes_more_games_than_asked_for(seeds_from_command, monkeypatch, level, asked, made):
    monkeypatch.setattr(resource_guard, "get_degradation_level", lambda: level)
    assert seeds_from_command("--num-games", str(asked), setting="num_games") == [made]


def test_each_continuous_round_has_its_own_seed(seeds_from_command):
    seeds = seeds_from_command("--continuous", "--seed", "0", rounds=3)
    assert seeds == [0, script.seed_for_iteration(0, 2), script.seed_for_iteration(0, 3)]
    assert len(set(seeds)) == 3
    assert seeds_from_command("--continuous", rounds=3) == [None] * 3


@pytest.mark.parametrize("seed", ["-1", str(2**63)])
def test_the_command_refuses_a_seed_that_does_not_fit(seeds_from_command, seed):
    with pytest.raises(SystemExit):
        seeds_from_command("--seed", seed)


def test_nearby_seeds_rounds_and_batches_never_share_a_batch_seed():
    batch_seeds = [
        script.derive_seed(script.seed_for_iteration(seed, iteration), batch)
        for seed in (*range(50), 1000, 10000, 2**63 - 1)
        for iteration in range(1, 6)
        for batch in range(20)
    ]
    assert len(set(batch_seeds)) == len(batch_seeds)
    assert max(batch_seeds) < 2**script.SEED_BITS
