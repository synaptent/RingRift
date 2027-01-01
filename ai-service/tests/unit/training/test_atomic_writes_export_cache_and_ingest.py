"""Regression tests for atomic writes and temp-file cleanup in export cache, ingest, and combiner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


def test_export_cache_save_entry_preserves_existing_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_save_cache_entry must not truncate an existing cache file if serialization fails mid-write."""
    import app.training.export_cache as mod

    cache = mod.ExportCache(cache_dir=tmp_path)
    cache_file = tmp_path / "export_k1.json"
    original = {"version": "old", "sample_count": 42}
    cache_file.write_text(json.dumps(original), encoding="utf-8")

    def _boom(_obj, fp, **_kw):
        fp.write('{"partial":')
        raise OSError("disk full")

    monkeypatch.setattr(mod.json, "dump", _boom)

    entry = mod.ExportCacheEntry(
        output_path=str(tmp_path / "out.npz"),
        board_type="square8",
        num_players=2,
        db_sources={},
        export_timestamp="2026-12-31T00:00:00",
        samples_exported=100,
        games_exported=10,
        output_size=1024,
        output_mtime=1234.0,
    )

    with pytest.raises(OSError, match="disk full"):
        cache._save_cache_entry("k1", entry)

    assert json.loads(cache_file.read_text(encoding="utf-8")) == original


def test_ingest_augment_npz_preserves_original_shard_on_save_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_augment_npz_with_manifest must not corrupt an existing NPZ shard if savez fails mid-write."""
    import scripts.ingest_policy_selfplay as mod

    npz_path = tmp_path / "shard.npz"
    np.savez_compressed(npz_path, values=np.array([1.0, -1.0], dtype=np.float32))
    original_bytes = npz_path.read_bytes()

    def _fail_savez(target, **_kw):
        if hasattr(target, "write"):
            target.write(b"corrupt")
        else:
            Path(target).write_bytes(b"corrupt")
        raise OSError("ENOSPC")

    monkeypatch.setattr(mod.np, "savez_compressed", _fail_savez)

    manifest = {
        "board_type": "square8",
        "num_players": 2,
        "provenance": {"model_sha": "abc", "node_ids": ["n1"], "opponent_types": ["self"]},
    }
    with pytest.raises(OSError, match="ENOSPC"):
        mod._augment_npz_with_manifest(npz_path, manifest)

    assert npz_path.read_bytes() == original_bytes


def test_npz_combiner_cleans_up_temp_file_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """combine_npz_files must unlink its temporary file on BaseException (e.g. KeyboardInterrupt)."""
    import app.training.npz_combiner as mod

    src = tmp_path / "src.npz"
    np.savez_compressed(
        src,
        features=np.zeros((2, 4, 8, 8), dtype=np.float32),
        globals=np.zeros((2, 20), dtype=np.float32),
        values=np.array([1.0, -1.0], dtype=np.float32),
        policy_indices=np.array([np.array([0], dtype=np.int32), np.array([1], dtype=np.int32)], dtype=object),
        policy_values=np.array([np.array([1.0], dtype=np.float32), np.array([1.0], dtype=np.float32)], dtype=object),
        board_type=np.asarray("square8"),
        num_players=np.asarray(2),
    )
    out = tmp_path / "combined.npz"

    def _interrupt(*_a, **_kw):
        raise KeyboardInterrupt()

    monkeypatch.setattr(mod.np, "savez_compressed", _interrupt)

    with pytest.raises(KeyboardInterrupt):
        mod.combine_npz_files(
            [src],
            out,
            config=mod.NPZCombinerConfig(deduplicate=False, max_samples=None),
        )

    leftovers = [p.name for p in tmp_path.iterdir() if p.name != "src.npz"]
    assert leftovers == []
