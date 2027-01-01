"""Tests for atomic NPZ writes in generate_antiheuristic_data and generate_mcts_data_56ch."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import generate_antiheuristic_data, generate_mcts_data_56ch


def _failing_savez(target, *_args, **_kwargs) -> None:
    if hasattr(target, "write"):
        target.write(b"partial-npz")
        target.flush()
    else:
        Path(target).write_bytes(b"partial-npz")
    raise OSError("simulated disk full")


def _make_sample() -> generate_antiheuristic_data.ExtractedSample:
    return generate_antiheuristic_data.ExtractedSample(
        game_id="g1",
        move_number=1,
        player=1,
        features=np.zeros((2, 4, 4), dtype=np.float32),
        global_features=np.zeros((4,), dtype=np.float32),
        heuristic_move_idx=0,
        model_move_idx=1,
        heuristic_value=0.6,
        model_value=0.2,
        game_outcome=1.0,
        is_mistake=True,
    )


def test_antiheuristic_samples_to_npz_preserves_existing_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """samples_to_npz must preserve an existing .npz and leave no temp files on failure."""
    out_path = tmp_path / "antiheuristic.npz"
    sentinel = b"existing-antiheuristic-npz"
    out_path.write_bytes(sentinel)

    cfg = generate_antiheuristic_data.AntiHeuristicConfig(
        model_path="m.pth", board_type="square8", num_players=2
    )
    monkeypatch.setattr(generate_antiheuristic_data.np, "savez_compressed", _failing_savez)

    with pytest.raises(OSError, match="simulated disk full"):
        generate_antiheuristic_data.samples_to_npz([_make_sample()], str(out_path), cfg)

    assert out_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["antiheuristic.npz"]


def test_antiheuristic_samples_to_npz_appends_npz_suffix_when_omitted(tmp_path: Path) -> None:
    """samples_to_npz must keep NumPy's .npz suffix convention when output_path omits .npz."""
    stem_path = tmp_path / "antiheuristic_no_ext"
    cfg = generate_antiheuristic_data.AntiHeuristicConfig(
        model_path="m.pth", board_type="square8", num_players=2
    )

    generate_antiheuristic_data.samples_to_npz([_make_sample()], str(stem_path), cfg)

    expected = tmp_path / "antiheuristic_no_ext.npz"
    assert expected.exists()
    assert not stem_path.exists()
    with np.load(expected) as data:
        assert data["features"].shape == (1, 2, 4, 4)


def test_generate_mcts_data_56ch_main_preserves_existing_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """generate_mcts_data_56ch.main must preserve an existing .npz and leave no temp files on failure."""
    out_path = tmp_path / "ebmo_mcts_56ch.npz"
    sentinel = b"existing-mcts-56ch-npz"
    out_path.write_bytes(sentinel)

    monkeypatch.setattr(
        sys,
        "argv",
        ["generate_mcts_data_56ch.py", "--output", str(out_path), "--num-games", "1"],
    )
    monkeypatch.setattr(
        generate_mcts_data_56ch,
        "generate_data",
        lambda **_kw: (
            np.zeros((1, 56, 8, 8), dtype=np.float32),
            np.zeros((1, 4), dtype=np.float32),
            np.zeros((1, 4), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
        ),
    )
    monkeypatch.setattr(generate_mcts_data_56ch.np, "savez", _failing_savez)

    with pytest.raises(OSError, match="simulated disk full"):
        generate_mcts_data_56ch.main()

    assert out_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["ebmo_mcts_56ch.npz"]


def test_generate_mcts_data_56ch_main_appends_npz_suffix_when_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """generate_mcts_data_56ch.main must keep NumPy's .npz suffix convention when omitted."""
    stem_path = tmp_path / "ebmo_mcts_no_ext"

    monkeypatch.setattr(
        sys,
        "argv",
        ["generate_mcts_data_56ch.py", "--output", str(stem_path), "--num-games", "1"],
    )
    monkeypatch.setattr(
        generate_mcts_data_56ch,
        "generate_data",
        lambda **_kw: (
            np.zeros((1, 56, 8, 8), dtype=np.float32),
            np.zeros((1, 4), dtype=np.float32),
            np.zeros((1, 4), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
        ),
    )

    generate_mcts_data_56ch.main()

    expected = tmp_path / "ebmo_mcts_no_ext.npz"
    assert expected.exists()
    assert not stem_path.exists()
    with np.load(expected) as data:
        assert data["boards"].shape == (1, 56, 8, 8)
