"""Tests for atomic NPZ and progress.json writes in minimal_alphazero_loop and convert_jsonl_to_npz."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from app.training.data_quality import embed_checksums_in_save_kwargs
from app.training.replay_filter import REPLAY_FILTER_VERSION
from scripts import (
    convert_jsonl_to_npz,
    minimal_alphazero_loop as loop,
)


def _make_shard(path: Path, marker: int, version: int = 2) -> Path:
    game = f"synthetic-{marker}"
    columns = {
        "features": np.full((1, 1, 1, 1), marker, dtype=np.float32),
        "game_ids": np.array([game]),
        "game_keys": np.asarray(json.dumps({game: game})),
        "replay_filter_version": np.asarray(REPLAY_FILTER_VERSION),
        "feature_version": np.asarray(version),
    }
    np.savez(path, **embed_checksums_in_save_kwargs(columns))
    return path


def test_combine_npz_files_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted _combine_npz_files must not corrupt an existing output NPZ or leave temp files."""
    monkeypatch.setattr(loop, "FEATURE_VERSION", 2)
    inputs = [_make_shard(tmp_path / f"shard_{i}.npz", i) for i in range(2)]
    output = tmp_path / "combined.npz"
    sentinel = b"EXISTING_VALID_NPZ_SENTINEL"
    output.write_bytes(sentinel)

    def _failing_savez(file_or_path, **_kwargs):
        if hasattr(file_or_path, "write"):
            file_or_path.write(b"TRUNCATED")
            file_or_path.flush()
        else:
            Path(file_or_path).write_bytes(b"TRUNCATED")
        raise OSError("simulated disk full")

    monkeypatch.setattr(loop.np, "savez_compressed", _failing_savez)

    with pytest.raises(OSError, match="simulated disk full"):
        loop._combine_npz_files(inputs, output)

    assert output.read_bytes() == sentinel
    leftovers = [
        p.name for p in tmp_path.iterdir()
        if p.name not in {"shard_0.npz", "shard_1.npz", "combined.npz"}
    ]
    assert leftovers == []


def test_minimal_alphazero_progress_writes_use_atomic_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """progress.json updates must go through write_atomic, preserving prior content on failure."""
    from tests.unit.scripts.test_minimal_alphazero_loop import _run_loop_once

    real_write_atomic = loop.write_atomic
    progress_calls: list[dict] = []

    def _spy_write_atomic(path, content, *args, **kwargs):
        if Path(path).name == "progress.json":
            progress_calls.append(json.loads(content))
        return real_write_atomic(path, content, *args, **kwargs)

    monkeypatch.setattr(loop, "write_atomic", _spy_write_atomic)

    _run_loop_once(monkeypatch, tmp_path, extra_args=[])

    stages = [entry["stage"] for entry in progress_calls]
    assert "selfplay_started" in stages
    assert "selfplay_done" in stages
    assert "training_done" in stages
    assert "evaluation_started" in stages
    assert "complete" in stages
    final_progress = json.loads((tmp_path / "work" / "progress.json").read_text(encoding="utf-8"))
    assert final_progress["stage"] == "complete"


def test_convert_jsonl_to_npz_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted convert_jsonl_to_npz must preserve an existing output NPZ and clean temp files."""
    jsonl_path = tmp_path / "games.jsonl"
    jsonl_path.write_text(
        json.dumps(
            {
                "winner": 1,
                "moves": [
                    {"player": 1, "type": "place_ring", "to": {"x": 0, "y": 0}},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "ebmo.npz"
    sentinel = b"EXISTING_EBMO_NPZ_SENTINEL"
    output.write_bytes(sentinel)

    def _failing_savez(file_or_path, **_kwargs):
        if hasattr(file_or_path, "write"):
            file_or_path.write(b"PARTIAL")
            file_or_path.flush()
        else:
            Path(file_or_path).write_bytes(b"PARTIAL")
        raise OSError("simulated disk full")

    monkeypatch.setattr(convert_jsonl_to_npz.np, "savez", _failing_savez)
    monkeypatch.setattr(
        sys,
        "argv",
        ["convert_jsonl_to_npz.py", "--input", str(jsonl_path), "--output", str(output)],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        convert_jsonl_to_npz.main()

    assert output.read_bytes() == sentinel
    leftovers = [p.name for p in tmp_path.iterdir() if p.name not in {"games.jsonl", "ebmo.npz"}]
    assert leftovers == []


@pytest.mark.parametrize("out_name", ["out.npz", "out_no_ext"])
def test_convert_jsonl_to_npz_writes_valid_npz_and_preserves_suffix_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, out_name: str
) -> None:
    """convert_jsonl_to_npz writes readable NPZ via atomic_write and appends .npz when omitted."""
    jsonl_path = tmp_path / "games.jsonl"
    jsonl_path.write_text(
        json.dumps(
            {
                "winner": 1,
                "moves": [
                    {"player": 1, "type": "place_ring", "to": {"x": 1, "y": 2}},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    requested = tmp_path / out_name
    expected = requested if requested.suffix == ".npz" else requested.with_name(requested.name + ".npz")

    monkeypatch.setattr(
        sys,
        "argv",
        ["convert_jsonl_to_npz.py", "--input", str(jsonl_path), "--output", str(requested)],
    )

    convert_jsonl_to_npz.main()

    assert expected.exists()
    with np.load(expected, allow_pickle=False) as loaded:
        assert int(loaded["num_samples"]) == 1
        assert loaded["actions"].shape[0] == 1
        assert loaded["outcomes"].tolist() == [1.0]
