"""The chunked converter and its four callers refuse GPU simulator files, out loud.

The simulator files here are written by the simulator itself, in both of its formats.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import scripts.p2p.managers.data_pipeline_manager as manager_module
from app.training.high_tier_config import create_multi_config_selfplay_args, get_high_tier_selfplay_config
from scripts import (
    chunked_jsonl_converter as converter,
    generate_gumbel_selfplay,
    run_data_pipeline,
)
from scripts.lib.simulator_games import is_simulator_game
from scripts.run_gpu_selfplay import GPUSelfPlayGenerator

AI_SERVICE = Path(__file__).resolve().parents[2]
IMPORTER = "scripts/import_gpu_selfplay_to_db.py"


@pytest.fixture(scope="module")
def simulator_files(tmp_path_factory) -> dict[str, Path]:
    """One game in the default (saved) format and one in the simulator's own (raw) format."""
    folder = tmp_path_factory.mktemp("simulator")
    files = {}
    for name, translate in (("saved", True), ("raw", False)):
        files[name] = folder / f"{name}.jsonl"
        GPUSelfPlayGenerator(
            board_size=8, board_type="square8", num_players=2, batch_size=1, max_moves=400,
            device=torch.device("cpu"), canonical_export=translate,
        ).generate_games(1, output_file=str(files[name]))
    return files


def _ordinary_game(game_id: str) -> str:
    move = {"type": "place_ring", "player": 1, "phase": "ring_placement", "to": {"x": 1, "y": 1}}
    return json.dumps({
        "game_id": game_id, "board_type": "square8", "num_players": 2, "status": "completed",
        "winner": 1, "moves": [move], "padding": "x" * 120,
    }) + "\n"


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "selfplay").mkdir()
    (tmp_path / "games").mkdir()
    return tmp_path / "selfplay", tmp_path / "games"


def _stored_games(output: Path) -> set[str]:
    with sqlite3.connect(output / "jsonl_converted_square8_2p.db") as conn:
        return {row[0] for row in conn.execute("SELECT game_id FROM games")}


@pytest.mark.parametrize("kind", ["saved", "raw", "raw without label", "after an ordinary game"])
def test_simulator_file_is_refused_before_anything_is_written(simulator_files, folders, kind):
    source, output = folders
    text = simulator_files["raw" if kind.startswith("raw") else "saved"].read_text()
    record = json.loads(text)
    assert ("move_type" in record["moves"][0]) == kind.startswith("raw")
    if kind == "raw without label":
        del record["source"]
        text = json.dumps(record)
    elif kind == "after an ordinary game":
        text = _ordinary_game("g1") + "{damaged run_gpu_selfplay.py\n" + text
    file = source / "square8_2p.jsonl"
    file.write_text(text)

    with pytest.raises(converter.SimulatorFileError, match=f"line {len(text.splitlines())} "):
        converter.process_file(file, output, 1000)
    assert list(output.iterdir()) == []


def test_games_that_only_mention_the_simulator_are_converted(folders):
    source, output = folders
    game = json.loads(_ordinary_game("g1"))
    game["note"] = "opponent weights from run_gpu_selfplay.py"
    assert not is_simulator_game(game)
    file = source / "square8_2p.jsonl"
    file.write_text(json.dumps(game))
    assert converter.process_file(file, output, 1000)[1:] == (1, 0, 0)


@pytest.fixture
def mixed_folder(simulator_files, folders) -> tuple[Path, Path]:
    """A simulator file, larger so that it is handled first, next to an ordinary one."""
    source, output = folders
    shutil.copy(simulator_files["saved"], source / "square8_2p_gpu.jsonl")
    (source / "square8_2p_cpu.jsonl").write_text(_ordinary_game("g1"))
    return source, output


def _check_only_ordinary_file_converted(source: Path, output: Path) -> None:
    assert _stored_games(output) == {"square8_2p_cpu_g1"}
    assert converter.load_marker_file(source.parent / ".jsonl_converted") == {"selfplay/square8_2p_cpu.jsonl"}


def test_local_conversion_fails_names_the_file_and_converts_the_rest(mixed_folder):
    source, output = mixed_folder
    done = subprocess.run(
        [sys.executable, str(AI_SERVICE / "scripts" / "convert_local_jsonl.py"), "--single-threaded",
         "--input-dir", str(source), "--output-dir", str(output)],
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == 1
    assert f"REFUSED {source / 'square8_2p_gpu.jsonl'}" in done.stdout
    assert IMPORTER in done.stdout
    _check_only_ordinary_file_converted(source, output)


@pytest.mark.parametrize("simulator_file", [True, False])
def test_data_pipeline_exits_with_failure_only_for_a_refusal(
    mixed_folder, tmp_path, monkeypatch, caplog, simulator_file
):
    source, output = mixed_folder
    if not simulator_file:
        (source / "square8_2p_gpu.jsonl").unlink()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_data_pipeline.py", "--convert-only", "--workers", "1", "--aggregated-dir", str(source),
        "--output-db-dir", str(output), "--comprehensive-dir", str(tmp_path / "none"),
    ])
    with caplog.at_level(logging.ERROR):
        assert run_data_pipeline.main() == int(simulator_file)

    assert ("square8_2p_gpu.jsonl" in caplog.text and IMPORTER in caplog.text) == simulator_file
    saved = json.loads((tmp_path / "logs/pipeline/data_pipeline_stats.json").read_text())
    assert (IMPORTER in "".join(saved["errors"])) == simulator_file
    _check_only_ordinary_file_converted(source, output)


@pytest.mark.parametrize("simulator_file", [True, False])
def test_cluster_manager_reports_the_background_converter(
    mixed_folder, tmp_path, monkeypatch, caplog, simulator_file
):
    source, output = mixed_folder
    if not simulator_file:
        (source / "square8_2p_gpu.jsonl").unlink()
    log = tmp_path / "converter.log"
    log.write_text("REFUSED by an earlier run\n")
    monkeypatch.setattr(manager_module, "BACKGROUND_CONVERTER_LOG", log)
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("RINGRIFT_SKIP_JSONL_CONVERSION", raising=False)
    manager = manager_module.DataPipelineManager(
        manager_module.DataPipelineConfig(large_backlog_threshold=0, max_files_per_cycle=0)
    )
    monkeypatch.setattr(manager, "_get_ai_service_path", lambda: str(AI_SERVICE))

    async def one_cycle():
        await manager.convert_jsonl_to_db(tmp_path, output)
        await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))

    with caplog.at_level(logging.ERROR):
        asyncio.run(one_cycle())

    assert manager.stats.conversion_errors == int(simulator_file)
    assert ("square8_2p_gpu.jsonl" in caplog.text and IMPORTER in caplog.text) == simulator_file
    assert "earlier run" not in caplog.text
    _check_only_ordinary_file_converted(source, output)


@pytest.mark.parametrize("refused_board", ["square8", "hex8", None])
def test_quality_pipeline_converts_both_boards_then_stops(tmp_path, refused_board):
    """Run the script with stand-ins for python and scp, in a folder of its own."""
    script = (AI_SERVICE / "scripts" / "quality_training_pipeline.sh").read_text()
    home = "cd /Users/armand/Development/RingRift/ai-service\n"
    assert script.count(home) == 1
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "scp").write_text("#!/bin/bash\nexit 0\n")
    (tools / "python").write_text(
        f'#!/bin/bash\necho "$*" >> calls.txt\n[[ "$*" != *chunked*"--board-type {refused_board} "* ]]\n'
    )
    for tool in tools.iterdir():
        tool.chmod(0o755)

    done = subprocess.run(
        ["bash", "-c", script.replace(home, "")], cwd=tmp_path, capture_output=True, text=True, check=False,
        env={"PATH": f"{tools}{os.pathsep}/usr/bin{os.pathsep}/bin"},
    )
    calls = (tmp_path / "calls.txt").read_text()
    assert calls.count("chunked_jsonl_converter.py") == 2
    assert done.returncode == (1 if refused_board else 0), done.stderr
    assert ("export_replay_dataset.py" in calls) == (refused_board is None)


def test_validate_parity_stops_before_any_game(monkeypatch, capsys):
    monkeypatch.setattr(generate_gumbel_selfplay, "run_selfplay", lambda config: pytest.fail("generated games"))
    monkeypatch.setattr(sys, "argv", ["generate_gumbel_selfplay.py", "--validate-parity"])
    with pytest.raises(SystemExit) as stopped:
        generate_gumbel_selfplay.main()
    assert stopped.value.code == 2
    assert "check_ts_python_replay_parity.py --db" in capsys.readouterr().err


def test_an_unchecked_game_is_not_saved_as_checked(tmp_path):
    result = generate_gumbel_selfplay.GameResult("g1", "square8", 2, 1, "completed", 0, 0.0)
    file = tmp_path / "games.jsonl"
    generate_gumbel_selfplay.save_game_to_jsonl(
        result, file, config=generate_gumbel_selfplay.GumbelSelfplayConfig()
    )
    assert json.loads(file.read_text())["parity_ok"] is None


def test_nothing_asks_for_the_missing_check():
    for args in create_multi_config_selfplay_args(get_high_tier_selfplay_config(), "out"):
        assert "--validate-parity" not in args
    assert "--validate-parity" not in (AI_SERVICE / "scripts" / "run_hex_anm_diagnosis.sh").read_text()
