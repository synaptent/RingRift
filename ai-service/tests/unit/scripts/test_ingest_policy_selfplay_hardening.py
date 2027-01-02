"""Regression tests for scripts/ingest_policy_selfplay.py input, symlink, and gate hardening."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import ingest_policy_selfplay as ingest


def _valid_record(game_id: str = "g-1") -> dict[str, object]:
    return {
        "game_id": game_id,
        "board_type": "hex8",
        "num_players": 2,
        "status": "completed",
        "moves": [
            {"policy_target": True, "mcts_policy": {"0": 0.5, "1": 0.5}},
        ],
    }


def _patch_fast_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_convert(_files, candidate: Path, *_args, **_kwargs):
        np.savez_compressed(candidate, features=np.zeros((2, 1), dtype=np.float32))
        return SimpleNamespace(
            games_skipped_error=0,
            games_processed=1,
            games_left_out={},
            copies_left_out={},
            positions_extracted=2,
        )

    monkeypatch.setattr(ingest, "convert_jsonl_to_npz", fake_convert)
    monkeypatch.setattr(
        ingest,
        "compute_fingerprint",
        lambda _path: SimpleNamespace(value_std=0.5, policy_entropy_median=0.9),
    )


def test_iter_input_files_skips_jsonl_named_directories(tmp_path: Path) -> None:
    dir_as_jsonl = tmp_path / "subdir.jsonl"
    dir_as_jsonl.mkdir()
    real_file = dir_as_jsonl / "games.jsonl"
    real_file.write_text(json.dumps(_valid_record()) + "\n", encoding="utf-8")

    found = ingest._iter_input_files([tmp_path])
    assert found == [real_file]


def test_iter_input_files_warns_on_missing_path_when_another_exists_and_fails_when_none_exist(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    missing = tmp_path / "missing_default_selfplay"
    real_dir = tmp_path / "extra_input"
    real_dir.mkdir()
    real_file = real_dir / "games.jsonl"
    real_file.write_text(json.dumps(_valid_record()) + "\n", encoding="utf-8")

    # Mirrors ingest_p2p_selfplay.sh passing data/selfplay alongside --input X.
    with caplog.at_level("WARNING"):
        found = ingest._iter_input_files([missing, real_dir])
    assert found == [real_file]
    assert "missing_default_selfplay" in caplog.text

    # When no given path exists, fail clearly instead of silently returning empty.
    with pytest.raises(FileNotFoundError, match=r"missing_default_selfplay"):
        ingest._iter_input_files([missing])


def test_iter_input_files_raises_on_broken_symlink_and_cyclic_symlink(
    tmp_path: Path,
) -> None:
    # Broken symlink inside a scanned directory must raise (not be silently dropped).
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    broken_link = scan_dir / "unplugged.jsonl"
    os.symlink(tmp_path / "missing_target.jsonl", broken_link)
    with pytest.raises(FileNotFoundError, match=r"unplugged\.jsonl"):
        ingest._iter_input_files([scan_dir])

    # Broken symlink passed directly must also raise.
    with pytest.raises(FileNotFoundError, match=r"unplugged\.jsonl"):
        ingest._iter_input_files([broken_link])

    # Cyclic symlink must raise a clear ValueError naming the path.
    cycle_dir = tmp_path / "cycle"
    cycle_dir.mkdir()
    loop_a = cycle_dir / "loop_a.jsonl"
    loop_b = cycle_dir / "loop_b.jsonl"
    os.symlink(loop_b, loop_a)
    os.symlink(loop_a, loop_b)
    with pytest.raises(ValueError, match=r"loop_a\.jsonl|loop_b\.jsonl"):
        ingest._iter_input_files([cycle_dir])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"policy_entropy_threshold": float("nan")}, "policy_entropy_threshold"),
        ({"policy_entropy_threshold": -0.1}, "policy_entropy_threshold"),
        ({"completion_rate_threshold": float("nan")}, "completion_rate_threshold"),
        ({"completion_rate_threshold": -0.1}, "completion_rate_threshold"),
        ({"completion_rate_threshold": 1.5}, "completion_rate_threshold"),
        ({"min_value_std": float("nan")}, "min_value_std"),
        ({"min_value_std": -1e-3}, "min_value_std"),
    ],
)
def test_ingest_rejects_nonfinite_or_out_of_range_quality_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, float],
    match: str,
) -> None:
    jsonl_path = tmp_path / "input.jsonl"
    jsonl_path.write_text(json.dumps(_valid_record()) + "\n", encoding="utf-8")
    _patch_fast_conversion(monkeypatch)

    with pytest.raises(ValueError, match=match):
        ingest.ingest_policy_selfplay_files(
            input_paths=[jsonl_path],
            output_dir=tmp_path / "out",
            state_dir=tmp_path / "state",
            board_type="hex8",
            num_players=2,
            **kwargs,
        )


@pytest.mark.parametrize("bad_num_players", ["two", [2], True, 2.5])
def test_ingest_raises_on_unreadable_num_players_for_wanted_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_num_players: object
) -> None:
    _patch_fast_conversion(monkeypatch)
    jsonl_path = tmp_path / "bad_np.jsonl"
    record = {
        **_valid_record("bad-np-1"),
        "num_players": bad_num_players,
    }
    jsonl_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Invalid num_players in bad_np\.jsonl"):
        ingest.ingest_policy_selfplay_files(
            input_paths=[jsonl_path],
            output_dir=tmp_path / "out",
            state_dir=tmp_path / "state",
            board_type="hex8",
            num_players=2,
        )


def test_ingest_accepts_whole_float_num_players_and_ignores_other_boards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fast_conversion(monkeypatch)
    jsonl_path = tmp_path / "mixed.jsonl"
    records = [
        {"game_id": "other-board", "board_type": "square8", "num_players": "two", "moves": []},
        {**_valid_record("whole-float-1"), "num_players": 2.0},
    ]
    jsonl_path.write_text(
        "".join(json.dumps(r) + "\n" for r in records),
        encoding="utf-8",
    )

    summary = ingest.ingest_policy_selfplay_files(
        input_paths=[jsonl_path],
        output_dir=tmp_path / "out",
        state_dir=tmp_path / "state",
        board_type="hex8",
        num_players=2,
    )
    assert summary.games_seen == 2
    assert summary.games_kept == 1


def test_load_index_uses_utf8_encoding(tmp_path: Path) -> None:
    index_path = tmp_path / "seen_game_ids.txt"
    index_path.write_text("game-α\ngame-β\n", encoding="utf-8")
    assert ingest._load_index(index_path) == {"game-α", "game-β"}
