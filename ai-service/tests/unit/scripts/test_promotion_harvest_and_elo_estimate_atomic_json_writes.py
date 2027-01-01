"""Tests for atomic JSON writes in auto_promote, model_promotion_manager, harvest_local_training_data, and estimate_elo."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pytest

from scripts import (
    auto_promote,
    estimate_elo,
    harvest_local_training_data,
    model_promotion_manager,
)


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def test_auto_promote_save_promotion_history_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_promotion_history must preserve PROMOTION_LOG and leave no temp files on failure."""
    log_path = tmp_path / "promotion_history.json"
    sentinel = '{"promoted": ["m1"], "last_check": "2027-01-01"}\n'
    log_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(auto_promote, "PROMOTION_LOG", log_path)
    monkeypatch.setattr(auto_promote.json, "dump", _failing_json_dump)

    def _failing_write_text(self: Path, _data: str, *_args, **_kwargs) -> int:
        with open(self, "w", encoding="utf-8") as handle:
            handle.write('{"partial": ')
        raise OSError("simulated disk full")

    monkeypatch.setattr(Path, "write_text", _failing_write_text)

    with pytest.raises(OSError, match="simulated disk full"):
        auto_promote.save_promotion_history({"promoted": ["m2"], "last_check": "2027-01-02"})

    assert log_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["promotion_history.json"]


def test_auto_promote_gauntlet_metadata_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """promote_after_gauntlet must preserve an existing model metadata JSON on write failure."""
    model_path = tmp_path / "candidate.pth"
    model_path.write_bytes(b"weights")
    prod_dir = tmp_path / "production"
    config_dir = prod_dir / "square8_2p"
    config_dir.mkdir(parents=True)
    metadata_path = config_dir / "cand_20270101_000000.json"
    sentinel = '{"previous": "metadata"}\n'
    metadata_path.write_text(sentinel, encoding="utf-8")

    class _FixedDatetime(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 1, 1, 0, 0, 0, tzinfo=tz)

    monkeypatch.setattr(auto_promote, "PRODUCTION_DIR", prod_dir)
    monkeypatch.setattr(auto_promote, "find_config_problems", lambda *_a, **_kw: [])
    monkeypatch.setattr(auto_promote, "name_from_checkpoint_hash", lambda *_a, **_kw: "cand")
    monkeypatch.setattr(auto_promote, "datetime", _FixedDatetime)
    monkeypatch.setattr(auto_promote.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        auto_promote.promote_after_gauntlet(
            model_path=model_path,
            board_type="square8",
            num_players=2,
            gauntlet_results={"estimated_elo": 1800},
            dry_run=False,
        )

    assert metadata_path.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in config_dir.iterdir()) == [
        "cand_20270101_000000.json",
        "cand_20270101_000000.pth",
    ]


def test_model_promotion_manager_update_sandbox_config_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """update_sandbox_config must preserve SANDBOX_CONFIG_PATH and leave no temp files on failure."""
    cfg_path = tmp_path / "sandbox_models.json"
    sentinel = '{"models": {"square8_2p": {"elo_rating": 1700}}}\n'
    cfg_path.write_text(sentinel, encoding="utf-8")

    promoted = [
        model_promotion_manager.PromotedModel(
            board_type="square8",
            num_players=2,
            model_path="m.pth",
            model_id="m",
            elo_rating=1800.0,
            games_played=50,
            promoted_at="2027-01-01T00:00:00Z",
            symlink_name="square8_2p_best.pth",
            alias_id="ringrift_best_sq8_2p",
            alias_paths=[],
        )
    ]

    monkeypatch.setattr(model_promotion_manager, "SANDBOX_CONFIG_PATH", cfg_path)
    monkeypatch.setattr(model_promotion_manager.json, "dump", _failing_json_dump)

    ok = model_promotion_manager.update_sandbox_config(promoted)

    assert ok is False
    assert cfg_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["sandbox_models.json"]


def test_harvest_local_data_stats_preserves_existing_file_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """harvest_local_data must preserve an existing .stats.json on write failure."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    output_file = out_dir / "harvest.jsonl"
    stats_file = output_file.with_suffix(".stats.json")
    sentinel = '{"games_harvested": 42}\n'
    stats_file.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(harvest_local_training_data.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        harvest_local_training_data.harvest_local_data(
            data_dir=data_dir,
            board_type="square8",
            num_players=2,
            min_quality=0.5,
            max_games=10,
            output_file=output_file,
        )

    assert stats_file.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in out_dir.iterdir()) == ["harvest.jsonl", "harvest.stats.json"]


def test_estimate_elo_main_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """estimate_elo.main must preserve an existing output JSON on write failure."""
    out_path = tmp_path / "elo_ratings.json"
    sentinel = '{"players": [{"name": "baseline", "elo": 1500}]}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        ["estimate_elo.py", "--num-games", "1", "--output", str(out_path)],
    )
    monkeypatch.setattr(estimate_elo, "run_tournament", lambda *_a, **_kw: [])
    monkeypatch.setattr(estimate_elo.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        estimate_elo.main()

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["elo_ratings.json"]
