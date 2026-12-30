"""Exercise the export checks with synthetic generator output, without self-play or training."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from app.models import BoardType
from scripts import test_gpu_data_generation as cli


@pytest.fixture
def exports(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    options = {}

    def generate(*, output_file, board_type, **kwargs):
        if options.get("missing"):
            return
        n = options.get("count", 120)
        size = 9 if board_type == BoardType.HEX8 else 8
        fields = {
            "features": np.zeros((n, 40 if size == 9 else 56, size, size), dtype=np.float32),
            "globals": np.zeros((n, 20), dtype=np.float32),
            "values": np.full(n, 0.75, dtype=np.float32),
            "policy_indices": np.array([[1]] * n, dtype=object),
            "policy_values": np.array([[1.0]] * n, dtype=object),
        }
        if "drop" in options:
            del fields[options["drop"]]
        fields.update(options.get("replace", {}))
        np.savez_compressed(output_file, **fields)

    monkeypatch.setattr(cli, "generate_dataset_gpu_parallel", generate)
    return cli.GPUDataGenTester(verbose=False), options


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
def test_reads_actual_training_sample(exports, board):
    tester, _ = exports
    assert tester.test_training_compatibility(board), tester.results[-1].message
    assert tester.results[-1].metrics["num_samples"] == 120


def test_quick_command_uses_generated_data(exports, monkeypatch):
    monkeypatch.setattr("sys.argv", ["test_gpu_data_generation.py", "--quick", "--quiet"])
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 0


@pytest.mark.parametrize("bad", [{"missing": True}, {"count": 3}, {"drop": "policy_values"}])
def test_no_dummy_or_value_only_success(exports, bad):
    tester, options = exports
    options.update(bad)
    assert not tester.test_training_compatibility()


@pytest.mark.parametrize("field", ["globals", "policy_indices", "policy_values"])
def test_quality_rejects_short_columns(exports, field):
    tester, options = exports
    options["replace"] = {field: np.ones((119, 1))}
    assert not tester.test_data_quality()
    assert field in tester.results[-1].message


def test_quality_rejects_mismatched_sparse_entries(exports):
    tester, options = exports
    options["replace"] = {"policy_values": np.ones((120, 2))}
    assert not tester.test_data_quality()
    assert "row 0" in tester.results[-1].message


@pytest.mark.parametrize("bad", [{"drop": "values"}, {"replace": {"values": np.array(1.0)}}])
def test_quick_command_rejects_incomplete_archive(exports, monkeypatch, bad):
    _, options = exports
    options.update(bad)
    monkeypatch.setattr("sys.argv", ["test_gpu_data_generation.py", "--quick", "--quiet"])
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 1


def test_quality_rejects_infinite_globals(exports):
    tester, options = exports
    options["replace"] = {"globals": np.full((120, 20), np.inf)}
    assert not tester.test_data_quality()


def test_late_nonfinite_policy_weight_fails_quality(exports):
    tester, options = exports
    weights = np.ones((120, 1), dtype=object)
    weights[-1, 0] = np.nan
    options["replace"] = {"policy_values": weights}
    assert not tester.test_data_quality()
    assert "row 119" in tester.results[-1].message


def test_accepts_aligned_boards(exports):
    tester, _ = exports
    assert tester.test_multi_board_types()
    boards = tester.results[-1].metrics["results"]
    assert any(row["board_type"] == "square8" for row in boards)
    assert all(row["success"] and row["num_samples"] == 120 for row in boards)


@pytest.mark.parametrize("shape", [(120, 56, 7, 8), (120, 56, 8, 9), (120, 8, 8)])
def test_wrong_feature_geometry_fails(exports, shape):
    tester, options = exports
    options["replace"] = {"features": np.zeros(shape)}
    assert not tester.test_multi_board_types()
    rows = tester.results[-1].metrics["results"]
    square = next(row for row in rows if row["board_type"] == "square8")
    assert not square["success"] and square["num_samples"] == 120
    assert not tester.test_training_compatibility()


@pytest.mark.parametrize("board, group", [(BoardType.SQUARE8, 8), (BoardType.HEX8, 12)])
def test_checks_complete_symmetry_groups_without_guessing_game_length(exports, board, group):
    tester, options = exports
    options["count"] = group * 100
    assert tester.test_augmentation(board, num_games=1)
    options["count"] = 121
    assert not tester.test_augmentation(board, num_games=1)
    options["count"] = 120
    options["replace"] = {"values": np.tile([1.0, -1.0], 60)}
    assert not tester.test_augmentation(board, num_games=1)
