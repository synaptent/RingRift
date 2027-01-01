"""Tests for atomic NPZ writes in convert_jsonl_to_npz."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import convert_jsonl_to_npz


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
