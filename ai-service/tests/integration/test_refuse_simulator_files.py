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
from scripts.lib.simulator_games import RefusedFiles, is_simulator_game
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
            device=torch.device("cpu"), canonical_export=translate, engine_mode="random-only",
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


@pytest.mark.parametrize("source_field", [["run_gpu_selfplay.py"], {"run_gpu_selfplay.py": 1}, None, 3])
def test_an_odd_source_field_is_not_an_error(folders, source_field):
    source, output = folders
    file = source / "square8_2p.jsonl"
    file.write_text(json.dumps({**json.loads(_ordinary_game("g1")), "source": source_field}))
    assert converter.process_file(file, output, 1000)[1:] == (1, 0, 0)


def test_refusal_record_survives_odd_names_and_damaged_lines(tmp_path):
    record = tmp_path / ".jsonl_refused"
    record.write_text('\n[1, 2\nnonsense\n7\n[1, 2, "a", 3]\n[[1], 2, "b"]\n')
    files = [tmp_path / name for name in ("a b.jsonl", "line\nbreak.jsonl", "line\u2028separator.jsonl")]
    for file in files:
        file.write_text("game")
        assert RefusedFiles(record).add(file)
    refused = RefusedFiles(record)
    assert all(refused.unchanged(file) for file in files)
    assert not any(refused.add(file) for file in files)
    assert refused.paths() == {str(file.resolve()) for file in files}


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


def _manager(monkeypatch, **config) -> manager_module.DataPipelineManager:
    monkeypatch.delenv("RINGRIFT_SKIP_JSONL_CONVERSION", raising=False)
    manager = manager_module.DataPipelineManager(manager_module.DataPipelineConfig(**config))
    monkeypatch.setattr(manager, "_get_ai_service_path", lambda: str(AI_SERVICE))
    return manager


def _run_cycle(manager, data_dir: Path) -> None:
    async def cycle():
        await manager.convert_jsonl_to_db(data_dir, data_dir / "games")
        await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))

    asyncio.run(cycle())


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
    manager = _manager(monkeypatch, large_backlog_threshold=0, max_files_per_cycle=0)

    with caplog.at_level(logging.ERROR):
        _run_cycle(manager, tmp_path)

    assert manager.stats.conversion_errors == 0
    assert manager.stats.files_refused == int(simulator_file)
    assert ("square8_2p_gpu.jsonl" in caplog.text and IMPORTER in caplog.text) == simulator_file
    assert "earlier run" not in caplog.text
    _check_only_ordinary_file_converted(source, output)

    # New work starts the converter again. It must not report the refused file a second time.
    caplog.clear()
    (source / "square8_2p_later.jsonl").write_text(_ordinary_game("g2"))
    with caplog.at_level(logging.ERROR):
        _run_cycle(manager, tmp_path)
    assert caplog.text == ""
    assert manager.stats.conversion_errors == 0
    assert _stored_games(output) == {"square8_2p_cpu_g1", "square8_2p_later_g2"}


def test_a_background_converter_that_crashes_still_counts_as_an_error(folders, tmp_path, monkeypatch, caplog):
    source, _output = folders
    (source / "square8_2p.jsonl").write_text(_ordinary_game("g1"))
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "chunked_jsonl_converter.py").write_text("raise SystemExit(1)")
    monkeypatch.setattr(manager_module, "BACKGROUND_CONVERTER_LOG", tmp_path / "converter.log")
    manager = _manager(monkeypatch, large_backlog_threshold=0, max_files_per_cycle=0)
    monkeypatch.setattr(manager, "_get_ai_service_path", lambda: str(tmp_path))
    with caplog.at_level(logging.ERROR):
        _run_cycle(manager, tmp_path)
    assert manager.stats.conversion_errors == 1
    assert "Background converter failed (exit code 1)" in caplog.text


def test_cluster_manager_refuses_a_file_once_and_stays_healthy(mixed_folder, tmp_path, monkeypatch, caplog):
    source, output = mixed_folder
    for number in range(11):  # More than the ten errors after which the manager is DEGRADED.
        shutil.copy(source / "square8_2p_gpu.jsonl", source / f"square8_2p_gpu{number}.jsonl")
    opened = []
    real_check = manager_module.refuse_simulator_file
    monkeypatch.setattr(manager_module, "refuse_simulator_file", lambda f: opened.append(f.name) or real_check(f))

    with caplog.at_level(logging.ERROR):
        for _ in range(3):
            manager = _manager(monkeypatch)  # A restart must not start the reports over.
            _run_cycle(manager, tmp_path)

    assert len(opened) == len(set(opened)) == 13
    errors = [record.getMessage() for record in caplog.records]
    assert len(errors) == 12
    assert all("REFUSED" in error and IMPORTER in error for error in errors)
    assert manager.stats.conversion_errors == 0
    health = manager.health_check()
    assert health["status"] != "DEGRADED"
    assert health["stats"]["files_refused"] == 12
    _check_only_ordinary_file_converted(source, output)


def test_refused_files_leave_no_database_and_do_not_hold_up_others(mixed_folder, tmp_path, monkeypatch):
    """The manager takes the smallest files first, so an old refusal must not use up its places."""
    source, output = mixed_folder
    ordinary = source / "square8_2p_cpu.jsonl"
    ordinary.write_text(_ordinary_game("g1") * 200)
    assert ordinary.stat().st_size > (source / "square8_2p_gpu.jsonl").stat().st_size
    manager = _manager(monkeypatch, max_files_per_cycle=1)

    _run_cycle(manager, tmp_path)
    assert list(output.iterdir()) == []
    _run_cycle(manager, tmp_path)
    _check_only_ordinary_file_converted(source, output)


def test_a_refused_file_is_looked_at_again_only_when_it_changes(mixed_folder, tmp_path, monkeypatch, caplog):
    source, output = mixed_folder
    file = source / "square8_2p_gpu.jsonl"
    manager = _manager(monkeypatch)
    _run_cycle(manager, tmp_path)

    # The simulator adds a game: still refused, but not reported again.
    caplog.clear()
    file.write_text(file.read_text() * 2)
    with caplog.at_level(logging.ERROR):
        _run_cycle(manager, tmp_path)
    assert caplog.text == ""
    _check_only_ordinary_file_converted(source, output)

    # Someone replaces it with ordinary games.
    file.write_text(_ordinary_game("g3"))
    _run_cycle(manager, tmp_path)
    assert _stored_games(output) == {"square8_2p_cpu_g1", "square8_2p_gpu_g3"}


@pytest.mark.parametrize("refused_board", ["square8", "hex8", None])
def test_quality_pipeline_converts_both_boards_then_stops(tmp_path, refused_board):
    """Run the script with shell-function stand-ins for python and scp, in a folder of its own."""
    script = (AI_SERVICE / "scripts" / "quality_training_pipeline.sh").read_text()
    home = "cd /Users/armand/Development/RingRift/ai-service\n"
    assert script.count(home) == 1
    # Use bash functions rather than newly written executable files in PATH so
    # Linux execve() cannot hit transient ETXTBSY under multithreaded pytest.
    stubs = (
        "scp() { return 0; }\n"
        "python() {\n"
        '  printf "%s\\n" "$*" >> calls.txt\n'
        f'  [[ "$*" != *chunked*"--board-type {refused_board} "* ]]\n'
        "}\n"
    )

    done = subprocess.run(
        ["bash", "-c", stubs + script.replace(home, "")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"/usr/bin{os.pathsep}/bin"},
    )
    assert done.returncode == (1 if refused_board else 0), done.stderr
    calls = (tmp_path / "calls.txt").read_text()
    assert calls.count("chunked_jsonl_converter.py") == 2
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
