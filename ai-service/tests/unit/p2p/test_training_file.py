"""The P2P data loop trains only a network that fits the board, players and input a file names.

Small made-up files: no position is read, and no training is started.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.training import training_exclusions
from app.training.checked_games import VERSION
from app.training.config import TrainConfig
from app.training.replay_filter import REPLAY_FILTER_VERSION
from scripts import run_nn_training_baseline
from scripts.p2p import training_file
from scripts.p2p.loops.data_loops import DataManagementConfig, DataManagementLoop
from scripts.p2p.training_file import TrainingFileKind, read_training_file_kind

SQUARE8 = TrainingFileKind("square8", 2, "v3")


def _write(path: Path, *, leave_out: str = "", padding: int = 0, **changes) -> Path:
    named = {
        "board_type": "square8", "num_players": [2, 2], "feature_version": 2, "in_channels": 56,
        VERSION: REPLAY_FILTER_VERSION,
        "policy_indices": np.array([[1], [1, 2]], dtype=object),  # The real files hold such entries too
        "padding": np.zeros(padding, np.uint8), **changes,
    }
    named.pop(leave_out, None)
    np.savez(path, **{name: np.asarray(value) for name, value in named.items()})
    return path


@pytest.mark.parametrize(
    ("named", "kind"),
    [
        ({}, SQUARE8),
        ({"board_type": "SQUARE8"}, SQUARE8),
        ({"policy_encoding": "board_aware", "game_ids": ["a", "b"]}, SQUARE8),
        ({"board_type": "square19", "num_players": [4]}, TrainingFileKind("square19", 4, "v3")),
        ({"board_type": "hexagonal", "in_channels": 64}, TrainingFileKind("hexagonal", 2, "v3")),
        ({"board_type": "HEXAGONAL", "in_channels": 40}, TrainingFileKind("hexagonal", 2, "v2")),
    ],
)
def test_a_file_trains_what_it_names(tmp_path, named, kind):
    assert read_training_file_kind(_write(tmp_path / "a.npz", **named)) == kind


@pytest.mark.parametrize(
    ("named", "reason"),
    [
        ({"leave_out": "board_type"}, "names no board_type"),
        ({"leave_out": "num_players"}, "names no num_players"),
        ({"leave_out": "feature_version"}, "names no feature_version"),
        ({"leave_out": "in_channels"}, "names no in_channels"),
        ({"num_players": [2, 3]}, "mixes several num_players"),
        ({"board_type": "hex8", "in_channels": 64}, "can't train hex8"),
        ({"feature_version": 4}, "input version 4"),
        ({"in_channels": 64}, "64 channels, which fits no network for square8"),
        ({"policy_encoding": "legacy_max_n"}, "legacy_max_n"),
        ({"analysis_only": True}, "Analysis-only"),
        ({"leave_out": VERSION}, "doesn't say that its games passed the replay check"),
        ({VERSION: REPLAY_FILTER_VERSION - 1}, "passed version .* of the replay check"),
    ],
)
def test_other_files_are_refused_with_the_reason(tmp_path, named, reason):
    with pytest.raises(ValueError, match=reason):
        read_training_file_kind(_write(tmp_path / "a.npz", **named))


def test_a_file_that_the_training_excludes_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Analysis-only"):
        read_training_file_kind(_write(tmp_path / "experimental_a.npz"))
    monkeypatch.setattr(training_exclusions, "is_reserved_id", lambda name: name == "b")
    with pytest.raises(ValueError, match="Reserved evaluation"):
        read_training_file_kind(_write(tmp_path / "a.npz", game_ids=["a", "b"]))


@pytest.mark.parametrize("content", [b"", b"made up", b"PK\x03\x04 cut off"])
def test_a_damaged_file_is_refused(tmp_path, content):
    path = tmp_path / "a.npz"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="can't be read"):
        read_training_file_kind(path)


def test_the_limits_are_those_of_the_training_script():
    assert training_file.TRAINABLE_FEATURE_VERSION == TrainConfig().feature_version
    for board in training_file.TRAINABLE_BOARDS:
        for players in training_file.TRAINABLE_PLAYERS:
            for version in training_file.TRAINABLE_MODEL_VERSIONS:
                args = ["--run-dir", "x", "--board", board, "--num-players", str(players), "--model-version", version]
                assert run_nn_training_baseline.parse_args(args).board == board


@pytest.fixture
def loop(monkeypatch) -> DataManagementLoop:
    monkeypatch.setenv("RINGRIFT_TRAINING_AUTOSTART", "true")
    return DataManagementLoop(
        is_leader=lambda: True,
        check_disk_capacity=lambda _percent: (True, 0.0),
        cleanup_disk=AsyncMock(),
        convert_jsonl_to_db=AsyncMock(),
        convert_jsonl_to_npz=AsyncMock(),
        start_training=AsyncMock(),
        is_gpu_node=lambda: True,
        config=DataManagementConfig(auto_training_threshold_mb=0.1),
    )


@pytest.mark.asyncio
async def test_the_largest_file_of_another_board_is_not_taken_for_square8(tmp_path, loop):
    """It used to be: the largest file was trained as square8 with 2 players, whatever it held."""
    _write(tmp_path / "small.npz", padding=30_000)
    large = _write(tmp_path / "large.npz", padding=200_000, board_type="square19", num_players=[3])
    await loop._check_and_trigger_training(tmp_path)
    loop._start_training.assert_awaited_once_with(large, TrainingFileKind("square19", 3, "v3"))


@pytest.mark.asyncio
async def test_files_of_one_kind_count_together(tmp_path, loop):
    _write(tmp_path / "a.npz", padding=60_000)
    larger = _write(tmp_path / "b.npz", padding=70_000)
    _write(tmp_path / "other.npz", padding=90_000, num_players=[4])
    await loop._check_and_trigger_training(tmp_path)
    loop._start_training.assert_awaited_once_with(larger, SQUARE8)


@pytest.mark.asyncio
async def test_a_file_that_the_training_refuses_does_not_block_a_smaller_one(tmp_path, loop):
    _write(tmp_path / "old_moves.npz", padding=300_000, policy_encoding="legacy_max_n")
    _write(tmp_path / "analysis.npz", padding=300_000, analysis_only=True)
    _write(tmp_path / "unchecked.npz", padding=300_000, leave_out=VERSION)
    usable = _write(tmp_path / "usable.npz", padding=120_000)
    await loop._check_and_trigger_training(tmp_path)
    loop._start_training.assert_awaited_once_with(usable, SQUARE8)


@pytest.mark.asyncio
async def test_different_kinds_do_not_add_up(tmp_path, loop, caplog):
    for players in (2, 3, 4):
        _write(tmp_path / f"{players}.npz", padding=60_000, num_players=[players])
    with caplog.at_level(logging.INFO):
        await loop._check_and_trigger_training(tmp_path)
    loop._start_training.assert_not_awaited()
    assert "No training started" in caplog.text


@pytest.mark.asyncio
async def test_nothing_starts_without_a_usable_file_and_the_log_says_why_once(tmp_path, loop, caplog):
    path = _write(tmp_path / "nameless.npz", padding=200_000, leave_out="board_type")
    with caplog.at_level(logging.INFO):
        await loop._check_and_trigger_training(tmp_path)
        await loop._check_and_trigger_training(tmp_path)
    loop._start_training.assert_not_awaited()
    assert caplog.text.count("nameless.npz is not used for training: it names no board_type") == 1
    assert "no file can be used" in caplog.text

    _write(path, padding=300_000)  # A new export under the same name is read again
    await loop._check_and_trigger_training(tmp_path)
    loop._start_training.assert_awaited_once_with(path, SQUARE8)


@pytest.mark.asyncio
async def test_the_training_is_started_for_that_board(tmp_path):
    from scripts import p2p_orchestrator

    program = MagicMock(self_info=SimpleNamespace(training_jobs=0))
    program._get_ai_service_path.return_value = str(tmp_path)
    with patch.object(p2p_orchestrator.subprocess, "Popen") as start:
        await p2p_orchestrator.P2POrchestrator._start_auto_training(
            program, tmp_path / "a.npz", TrainingFileKind("hexagonal", 3, "v2")
        )
    command = start.call_args.args[0]
    options = dict(zip(command[2::2], command[3::2], strict=True))
    assert (options["--board"], options["--num-players"], options["--model-version"]) == ("hexagonal", "3", "v2")
    assert options["--data-path"] == str(tmp_path / "a.npz")
