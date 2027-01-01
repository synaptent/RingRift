"""Regression tests for atomic checkpoint and JSON writes in GMO training and evaluation modules."""

from __future__ import annotations

import builtins
import datetime as real_datetime
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from app.training import (
    evaluate_gmo_baselines,
    exploration_diversity_cli,
    train_gmo,
    train_gmo_online,
    train_gmo_v2,
    train_ig_gmo,
)
from app.utils.torch_utils import safe_load_checkpoint

_REAL_OPEN = builtins.open
_REAL_PATH_OPEN = Path.open


class _PartialFailStream:
    """Wrap a writable stream so the first write writes partial bytes then fails."""

    def __init__(self, inner: Any, message: str = "simulated disk full") -> None:
        self._inner = inner
        self._message = message

    def write(self, data: str) -> int:
        if data:
            self._inner.write(data[: min(len(data), 8)])
            self._inner.flush()
        raise OSError(self._message)

    def __enter__(self) -> _PartialFailStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return self._inner.__exit__(exc_type, exc, tb)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _patch_mid_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    target_dir: Path,
) -> None:
    """Fail the first text write open inside target_dir (direct or .atomic-* staged)."""
    resolved_dir = target_dir.resolve()
    armed = {"active": True}

    def _is_target_write(path_obj: Path, mode: str) -> bool:
        if "w" not in mode:
            return False
        resolved = path_obj.resolve()
        if resolved.parent == resolved_dir:
            return True
        return (
            resolved.parent.parent == resolved_dir
            and resolved.parent.name.startswith(".atomic-")
        )

    def _maybe_wrap(handle: Any, path_obj: Path, mode: str) -> Any:
        if isinstance(handle, _PartialFailStream) or not armed["active"]:
            return handle
        if _is_target_write(path_obj, mode):
            armed["active"] = False
            return _PartialFailStream(handle)
        return handle

    def _patched_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = _REAL_OPEN(file, mode, *args, **kwargs)
        if isinstance(file, (str, os.PathLike)):
            return _maybe_wrap(handle, Path(file), mode)
        return handle

    def _patched_path_open(
        self: Path, mode: str = "r", *args: Any, **kwargs: Any
    ) -> Any:
        handle = _REAL_PATH_OPEN(self, mode, *args, **kwargs)
        return _maybe_wrap(handle, self, mode)

    monkeypatch.setattr(builtins, "open", _patched_open)
    monkeypatch.setattr(Path, "open", _patched_path_open)


def _failing_torch_save(_obj: Any, f: Any, *_args: Any, **_kwargs: Any) -> None:
    """Simulate a mid-write disk error during torch.save."""
    if isinstance(f, (str, os.PathLike)):
        with _REAL_OPEN(f, "wb") as handle:
            handle.write(b"CORRUPT_PARTIAL")
            handle.flush()
    else:
        f.write(b"CORRUPT_PARTIAL")
        f.flush()
    raise OSError("simulated disk full")


def _leftover_staging_entries(directory: Path) -> list[str]:
    return [p.name for p in directory.iterdir() if p.name.startswith(".atomic-")]


class _FixedDatetime(real_datetime.datetime):
    @classmethod
    def now(cls, tz: Any = None) -> _FixedDatetime:
        return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)


class _DummyDataset:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self._items = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> int:
        return self._items[idx]


def test_train_gmo_checkpoints_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "gmo_out"
    out_dir.mkdir()
    best_path = out_dir / "gmo_best.pt"
    final_path = out_dir / "gmo_final.pt"
    orig_best = {"marker": "prev-best"}
    orig_final = {"marker": "prev-final"}
    torch.save(orig_best, best_path)
    torch.save(orig_final, final_path)

    def _install_fakes() -> None:
        monkeypatch.setattr(train_gmo, "GMODataset", _DummyDataset)
        monkeypatch.setattr(train_gmo, "train_epoch", lambda *_a, **_k: 0.4)
        monkeypatch.setattr(train_gmo, "evaluate_epoch", lambda *_a, **_k: (0.2, 0.8))

    # Fail during gmo_best.pt save (1st torch.save).
    _install_fakes()
    monkeypatch.setattr(train_gmo.torch, "save", _failing_torch_save)
    with pytest.raises(OSError, match="simulated disk full"):
        train_gmo.train_gmo(
            data_path=tmp_path / "data.jsonl",
            output_dir=out_dir,
            num_epochs=1,
            batch_size=2,
            eval_interval=99,
            device_str="cpu",
        )
    assert safe_load_checkpoint(best_path) == orig_best
    assert _leftover_staging_entries(out_dir) == []

    # Fail during gmo_final.pt save (2nd torch.save, after best succeeds).
    monkeypatch.undo()
    _install_fakes()
    real_torch_save = torch.save
    calls = {"n": 0}

    def _fail_second_save(obj: Any, f: Any, *args: Any, **kwargs: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            _failing_torch_save(obj, f, *args, **kwargs)
        real_torch_save(obj, f, *args, **kwargs)

    monkeypatch.setattr(train_gmo.torch, "save", _fail_second_save)
    with pytest.raises(OSError, match="simulated disk full"):
        train_gmo.train_gmo(
            data_path=tmp_path / "data.jsonl",
            output_dir=out_dir,
            num_epochs=1,
            batch_size=2,
            eval_interval=99,
            device_str="cpu",
        )
    assert safe_load_checkpoint(final_path) == orig_final
    assert _leftover_staging_entries(out_dir) == []

    # Positive run writes both checkpoints cleanly.
    monkeypatch.undo()
    _install_fakes()
    train_gmo.train_gmo(
        data_path=tmp_path / "data.jsonl",
        output_dir=out_dir,
        num_epochs=1,
        batch_size=2,
        eval_interval=99,
        device_str="cpu",
    )
    assert safe_load_checkpoint(best_path)["epoch"] == 0
    assert safe_load_checkpoint(final_path)["epoch"] == 1
    assert _leftover_staging_entries(out_dir) == []


def test_train_gmo_v2_cache_and_checkpoint_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cache_path = cache_dir / "samples_cached.pt"
    orig_cache = {"marker": "prev-cache"}
    torch.save(orig_cache, cache_path)

    ds = train_gmo_v2.GMOv2Dataset.__new__(train_gmo_v2.GMOv2Dataset)
    ds.samples = [
        (torch.zeros(4), torch.ones(4), 1.0),
        (torch.ones(4), torch.zeros(4), -1.0),
    ]

    monkeypatch.setattr(train_gmo_v2.torch, "save", _failing_torch_save)
    with pytest.raises(OSError, match="simulated disk full"):
        ds._save_to_cache(cache_path)
    assert safe_load_checkpoint(cache_path) == orig_cache
    assert _leftover_staging_entries(cache_dir) == []

    monkeypatch.undo()
    ds._save_to_cache(cache_path)
    loaded_cache = safe_load_checkpoint(cache_path)
    assert len(loaded_cache["outcomes"]) == 2
    assert _leftover_staging_entries(cache_dir) == []

    out_dir = tmp_path / "gmo_v2_out"
    out_dir.mkdir()
    best_path = out_dir / "gmo_v2_best.pt"
    orig_best = {"marker": "prev-v2-best"}
    torch.save(orig_best, best_path)

    def _install_v2_fakes() -> None:
        monkeypatch.setattr(train_gmo_v2, "GMOv2Dataset", _DummyDataset)
        monkeypatch.setattr(train_gmo_v2, "get_dataloader_workers", lambda: 0)
        monkeypatch.setattr(train_gmo_v2, "train_epoch", lambda *_a, **_k: 0.4)
        monkeypatch.setattr(train_gmo_v2, "evaluate_epoch", lambda *_a, **_k: (0.2, 0.8))

    _install_v2_fakes()
    monkeypatch.setattr(train_gmo_v2.torch, "save", _failing_torch_save)
    with pytest.raises(OSError, match="simulated disk full"):
        train_gmo_v2.train_gmo_v2(
            data_path=tmp_path / "data.jsonl",
            output_dir=out_dir,
            num_epochs=1,
            batch_size=2,
            device="cpu",
        )
    assert safe_load_checkpoint(best_path) == orig_best
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    _install_v2_fakes()
    train_gmo_v2.train_gmo_v2(
        data_path=tmp_path / "data.jsonl",
        output_dir=out_dir,
        num_epochs=1,
        batch_size=2,
        device="cpu",
    )
    assert safe_load_checkpoint(best_path)["epoch"] == 0
    assert _leftover_staging_entries(out_dir) == []


def test_train_ig_gmo_checkpoint_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "ig_gmo_out"
    out_dir.mkdir()
    best_path = out_dir / "ig_gmo_best.pt"
    orig_best = {"marker": "prev-ig-best"}
    torch.save(orig_best, best_path)

    def _install_ig_fakes() -> None:
        monkeypatch.setattr(train_ig_gmo, "IGGMODataset", _DummyDataset)
        monkeypatch.setattr(
            train_ig_gmo, "train_epoch", lambda *_a, **_k: (0.4, 0.0)
        )
        monkeypatch.setattr(
            train_ig_gmo, "evaluate_epoch", lambda *_a, **_k: (0.2, 0.0, 0.8)
        )

    _install_ig_fakes()
    monkeypatch.setattr(train_ig_gmo.torch, "save", _failing_torch_save)
    with pytest.raises(OSError, match="simulated disk full"):
        train_ig_gmo.train_ig_gmo(
            data_path=tmp_path / "data.jsonl",
            output_dir=out_dir,
            num_epochs=1,
            batch_size=2,
            device="cpu",
            use_soft_legality=False,
        )
    assert safe_load_checkpoint(best_path) == orig_best
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    _install_ig_fakes()
    train_ig_gmo.train_ig_gmo(
        data_path=tmp_path / "data.jsonl",
        output_dir=out_dir,
        num_epochs=1,
        batch_size=2,
        device="cpu",
        use_soft_legality=False,
    )
    assert safe_load_checkpoint(best_path)["epoch"] == 0
    assert _leftover_staging_entries(out_dir) == []


def test_evaluate_gmo_baselines_results_json_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "eval_out"
    out_dir.mkdir()
    results_file = out_dir / "baseline_eval_20260102_030405.json"
    original = {"results": [{"baseline": "prev"}]}
    results_file.write_text(json.dumps(original), encoding="utf-8")

    def _install_fakes() -> None:
        monkeypatch.setattr(evaluate_gmo_baselines, "datetime", _FixedDatetime)
        monkeypatch.setattr(
            evaluate_gmo_baselines,
            "evaluate_against_baseline",
            lambda _ckpt, baseline, _games: {
                "baseline": baseline,
                "wins": 2,
                "losses": 0,
                "draws": 0,
                "win_rate": 100.0,
            },
        )

    _install_fakes()
    _patch_mid_write_failure(monkeypatch, out_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        evaluate_gmo_baselines.run_baseline_evaluation(
            checkpoint_path=None,
            num_games=2,
            baselines=["policy"],
            output_dir=str(out_dir),
        )
    assert json.loads(results_file.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    _install_fakes()
    evaluate_gmo_baselines.run_baseline_evaluation(
        checkpoint_path=None,
        num_games=2,
        baselines=["policy"],
        output_dir=str(out_dir),
    )
    written = json.loads(results_file.read_text(encoding="utf-8"))
    assert written["results"][0]["baseline"] == "policy"
    assert _leftover_staging_entries(out_dir) == []


def test_train_gmo_online_stats_json_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "online_out"
    out_dir.mkdir()
    stats_file = out_dir / "online_stats_20260102_030405.json"
    original = {"games_played": 99}
    stats_file.write_text(json.dumps(original), encoding="utf-8")

    class _FakeGMOAI:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def load_checkpoint(self, _path: Any) -> None:
            pass

        def enable_online_learning(self, **_kwargs: Any) -> None:
            pass

        def reset_for_new_game(self, **_kwargs: Any) -> None:
            pass

        def update_on_game_end(self, _outcome: float) -> float:
            return 0.25

        def save_checkpoint(self, _path: Any) -> None:
            pass

    def _install_fakes() -> None:
        monkeypatch.setattr(train_gmo_online, "datetime", _FixedDatetime)
        monkeypatch.setattr(train_gmo_online, "GMOAI", _FakeGMOAI)
        monkeypatch.setattr(
            train_gmo_online.AIFactory, "create", lambda *_a, **_k: object()
        )
        monkeypatch.setattr(
            train_gmo_online,
            "play_game_with_learning",
            lambda *_a, **_k: (1, 10),
        )

    _install_fakes()
    _patch_mid_write_failure(monkeypatch, out_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        train_gmo_online.run_online_training(
            checkpoint_path=None,
            num_games=1,
            opponents=["random"],
            save_every=10,
            output_dir=str(out_dir),
        )
    assert json.loads(stats_file.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    _install_fakes()
    train_gmo_online.run_online_training(
        checkpoint_path=None,
        num_games=1,
        opponents=["random"],
        save_every=10,
        output_dir=str(out_dir),
    )
    written = json.loads(stats_file.read_text(encoding="utf-8"))
    assert written["games_played"] == 1
    assert _leftover_staging_entries(out_dir) == []


def test_exploration_diversity_cli_results_json_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "diversity_out"
    out_dir.mkdir()
    results_file = out_dir / "diversity_comparison_20260102_030405.json"
    original = {"num_games_per_config": 99, "results": {}}
    results_file.write_text(json.dumps(original), encoding="utf-8")

    fake_metrics = exploration_diversity_cli.DiversityMetrics(
        unique_moves=5,
        total_moves=10,
        move_entropy=2.0,
        position_coverage=0.5,
        move_type_distribution={"place_ring": 10},
        avg_game_length=10.0,
        win_rate=0.6,
    )

    def _install_fakes() -> None:
        monkeypatch.setattr(exploration_diversity_cli, "datetime", _FixedDatetime)
        monkeypatch.setattr(
            exploration_diversity_cli,
            "play_games_and_collect_data",
            lambda **_kwargs: ([], fake_metrics),
        )

    _install_fakes()
    _patch_mid_write_failure(monkeypatch, out_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        exploration_diversity_cli.run_diversity_comparison(
            num_games=1,
            checkpoint_path=None,
            output_dir=str(out_dir),
        )
    assert json.loads(results_file.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    _install_fakes()
    exploration_diversity_cli.run_diversity_comparison(
        num_games=1,
        checkpoint_path=None,
        output_dir=str(out_dir),
    )
    written = json.loads(results_file.read_text(encoding="utf-8"))
    assert written["num_games_per_config"] == 1
    assert "baseline" in written["results"]
    assert _leftover_staging_entries(out_dir) == []
