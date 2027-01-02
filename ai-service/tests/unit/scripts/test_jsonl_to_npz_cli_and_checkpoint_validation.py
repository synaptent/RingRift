"""Regression tests for input validation, directory filtering, and corrupt checkpoints in scripts/jsonl_to_npz.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts import jsonl_to_npz as j2n


def test_find_jsonl_files_skips_directories_named_jsonl(tmp_path: Path) -> None:
    """find_jsonl_files() must return only files and skip directories ending in .jsonl."""
    real_file = tmp_path / "games.jsonl"
    real_file.write_text("", encoding="utf-8")
    fake_dir = tmp_path / "archive.jsonl"
    fake_dir.mkdir()
    nested = fake_dir / "nested.jsonl"
    nested.write_text("", encoding="utf-8")

    found_recursive = j2n.find_jsonl_files(tmp_path, recursive=True)
    assert found_recursive == sorted([real_file, nested])
    assert fake_dir not in found_recursive

    found_flat = j2n.find_jsonl_files(tmp_path, recursive=False)
    assert found_flat == [real_file]


def test_find_jsonl_files_keeps_broken_symlink_so_conversion_fails_loudly(tmp_path: Path) -> None:
    """Broken *.jsonl symlinks must not be silently dropped by find_jsonl_files()."""
    good = tmp_path / "good.jsonl"
    good.write_text("", encoding="utf-8")
    broken = tmp_path / "unplugged_drive.jsonl"
    missing_target = tmp_path / "unmounted" / "games.jsonl"
    broken.symlink_to(missing_target)

    found = j2n.find_jsonl_files(tmp_path, recursive=True)
    assert broken in found
    assert found == sorted([good, broken])

    out = tmp_path / "out.npz"
    with pytest.raises(j2n.ConversionError, match=r"games\.jsonl"):
        j2n.convert_jsonl_to_npz(found, out, "square8")


def test_convert_jsonl_to_npz_rejects_negative_history_length_and_invalid_inputs(tmp_path: Path) -> None:
    """convert_jsonl_to_npz() must fail fast with ConversionError on history_length < 0 or missing/dir inputs."""
    sample = tmp_path / "sample.jsonl"
    sample.write_text("", encoding="utf-8")
    out = tmp_path / "out.npz"

    with pytest.raises(j2n.ConversionError, match="history_length"):
        j2n.convert_jsonl_to_npz([sample], out, "square8", history_length=-1)

    with pytest.raises(j2n.ConversionError, match=r"(?i)input"):
        j2n.convert_jsonl_to_npz([], out, "square8")

    missing = tmp_path / "does_not_exist.jsonl"
    with pytest.raises(j2n.ConversionError, match=r"(?i)input"):
        j2n.convert_jsonl_to_npz([missing], out, "square8")

    dir_input = tmp_path / "folder.jsonl"
    dir_input.mkdir()
    with pytest.raises(j2n.ConversionError, match=r"(?i)input"):
        j2n.convert_jsonl_to_npz([dir_input], out, "square8")


@pytest.mark.parametrize(
    "payload",
    [
        "{corrupt-json",
        "[]",
        '{"job": {"v": 1}, "stats": "bad", "chunks": {}}',
        '{"job": {"v": 1}, "stats": {}, "chunks": ["not-a-dict"]}',
        '{"job": {"v": 1}}',
    ],
)
def test_checkpoint_restore_turns_corrupt_progress_json_into_conversion_error(
    tmp_path: Path,
    payload: str,
) -> None:
    """Corrupt or malformed progress.json must raise ConversionError rather than raw JSON/type exceptions."""
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "progress.json").write_text(payload, encoding="utf-8")

    mgr = j2n.CheckpointManager(checkpoint_dir=ckpt_dir, enabled=True)
    with pytest.raises(j2n.ConversionError, match="checkpoint"):
        mgr.restore(resume=True, job={"v": 1})


def test_cli_exits_cleanly_on_negative_history_length(tmp_path: Path) -> None:
    """Real CLI invocation with --history-length -1 must exit non-zero cleanly with Conversion failed."""
    sample = tmp_path / "sample.jsonl"
    sample.write_text("", encoding="utf-8")
    out = tmp_path / "out.npz"

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/jsonl_to_npz.py",
            "--input",
            str(sample),
            "--output",
            str(out),
            "--board-type",
            "square8",
            "--history-length",
            "-1",
        ],
        cwd=str(Path(j2n.__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Conversion failed:" in (proc.stdout + proc.stderr)
    assert "history_length" in (proc.stdout + proc.stderr)
    assert "Traceback" not in (proc.stdout + proc.stderr)
    assert not out.exists()
