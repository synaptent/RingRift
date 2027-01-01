"""Regression tests for atomic model swaps, self-promotion, symlinks, and history integrity in auto_promote.py."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
import torch

import scripts.auto_promote as auto_promote
from app.models import BoardType
from app.training.model_config_contract import BOARD_POLICY_SIZES


def _save_valid_hex8_2p_model(path: Path, marker: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": {"value_fc2.weight": torch.full((2, 8), marker)},
        "_versioning_metadata": {
            "config": {
                "board_type": "hex8",
                "num_players": 2,
                "policy_size": BOARD_POLICY_SIZES[BoardType.HEX8],
            }
        },
    }
    torch.save(payload, path)
    return path


def _configure_isolated_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(auto_promote, "AI_SERVICE_ROOT", tmp_path)
    monkeypatch.setattr(auto_promote, "PRODUCTION_DIR", tmp_path / "models" / "production")
    monkeypatch.setattr(auto_promote, "PROMOTION_LOG", tmp_path / "data" / ".promotion_history.json")
    monkeypatch.setattr(auto_promote, "HAS_ELO_SERVICE", False)
    monkeypatch.setattr(auto_promote, "HAS_EVENT_EMITTERS", False)
    return tmp_path


def test_promote_after_gauntlet_preserves_live_canonical_on_mid_copy_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An interrupted copy to canonical_{config}.pth must never truncate/corrupt the live model."""
    _configure_isolated_roots(monkeypatch, tmp_path)
    canonical = _save_valid_hex8_2p_model(tmp_path / "models" / "canonical_hex8_2p.pth", marker=1.0)
    candidate = _save_valid_hex8_2p_model(tmp_path / "models" / "candidate_v2.pth", marker=2.0)
    original_bytes = canonical.read_bytes()

    real_copyfileobj = shutil.copyfileobj
    call_count = {"n": 0}

    def _failing_copyfileobj(fsrc, fdst, *args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            # Fail midway through copying into canonical_hex8_2p.pth (after writing partial data)
            fdst.write(b"partial-truncated-bytes")
            fdst.flush()
            raise OSError("simulated disk full during canonical copy")
        return real_copyfileobj(fsrc, fdst, *args, **kwargs)

    monkeypatch.setattr(shutil, "_HAS_FCOPYFILE", False, raising=False)
    monkeypatch.setattr(shutil, "_USE_CP_SENDFILE", False, raising=False)
    monkeypatch.setattr(shutil, "copyfileobj", _failing_copyfileobj)

    with pytest.raises(OSError, match="simulated disk full"):
        auto_promote.promote_after_gauntlet(
            candidate,
            "hex8",
            2,
            {"estimated_elo": 1650, "win_rate_vs_random": 0.95, "win_rate_vs_heuristic": 0.75},
            dry_run=False,
        )

    assert canonical.read_bytes() == original_bytes
    leftover_temps = list(canonical.parent.glob("*.tmp"))
    assert leftover_temps == []


def test_promote_after_gauntlet_handles_self_promotion_of_canonical_and_best_symlink(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Promoting canonical_{config}.pth or ringrift_best_{config}.pth must not crash with SameFileError."""
    _configure_isolated_roots(monkeypatch, tmp_path)
    canonical = _save_valid_hex8_2p_model(tmp_path / "models" / "canonical_hex8_2p.pth", marker=3.0)
    original_bytes = canonical.read_bytes()
    best_link = tmp_path / "models" / "ringrift_best_hex8_2p.pth"
    best_link.symlink_to("canonical_hex8_2p.pth")

    results = {"estimated_elo": 1700, "win_rate_vs_random": 0.96, "win_rate_vs_heuristic": 0.80}

    assert auto_promote.promote_after_gauntlet(canonical, "hex8", 2, results, dry_run=False) is True
    assert canonical.read_bytes() == original_bytes
    assert best_link.is_symlink()
    assert os.readlink(best_link) == "canonical_hex8_2p.pth"

    assert auto_promote.promote_after_gauntlet(best_link, "hex8", 2, results, dry_run=False) is True
    assert canonical.read_bytes() == original_bytes
    assert best_link.is_symlink()
    assert os.readlink(best_link) == "canonical_hex8_2p.pth"


def test_promote_model_replaces_dangling_latest_symlink_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """promote_model must atomically replace a dangling latest.pt symlink without FileExistsError."""
    _configure_isolated_roots(monkeypatch, tmp_path)
    model = tmp_path / "models" / "best_hex8_2p.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"model-payload-v1")

    dest_dir = tmp_path / "models" / "production" / "hex8_2p"
    dest_dir.mkdir(parents=True, exist_ok=True)
    latest = dest_dir / "latest.pt"
    latest.symlink_to("deleted_old_model.pt")
    assert latest.is_symlink() and not latest.exists()

    assert auto_promote.promote_model("best_hex8_2p", 1800.0, dry_run=False) is True
    assert latest.is_symlink()
    assert latest.read_bytes() == b"model-payload-v1"


def test_run_promotion_preserves_structured_gauntlet_history_and_handles_corrupt_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """ELO promotion checks must not wipe structured gauntlet records in .promotion_history.json."""
    _configure_isolated_roots(monkeypatch, tmp_path)
    gauntlet_entry = {
        "model_id": "candidate_v1.pth",
        "config": "hex8_2p",
        "elo": 1680,
        "timestamp": "2027-01-01T00:00:00",
        "method": "gauntlet",
        "gauntlet_results": {"estimated_elo": 1680, "win_rate_vs_random": 0.95},
    }
    auto_promote.save_promotion_history({"promoted": [gauntlet_entry], "last_check": None})

    model = tmp_path / "models" / "elo_winner_hex8_2p.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"elo-winner")

    monkeypatch.setattr(auto_promote, "HAS_PROMOTION_CONTROLLER", False)
    monkeypatch.setattr(
        auto_promote,
        "get_production_candidates",
        lambda _db: [{"model_id": "elo_winner_hex8_2p", "rating": 1900.0, "games": 200}],
    )
    monkeypatch.setattr(auto_promote, "send_notification", lambda *_a, **_kw: None)

    newly = auto_promote.run_promotion(tmp_path / "fake.db", dry_run=False)
    assert newly == ["elo_winner_hex8_2p"]

    saved = json.loads(auto_promote.PROMOTION_LOG.read_text(encoding="utf-8"))
    assert gauntlet_entry in saved["promoted"], (
        f"Structured gauntlet history record was wiped: {saved['promoted']!r}"
    )
    assert any(
        (entry == "elo_winner_hex8_2p")
        or (isinstance(entry, dict) and entry.get("model_id") == "elo_winner_hex8_2p")
        for entry in saved["promoted"]
    )

    # Non-dict JSON in .promotion_history.json must not crash load_promotion_history/run_promotion
    auto_promote.PROMOTION_LOG.write_text('["not-a-dict"]', encoding="utf-8")
    loaded = auto_promote.load_promotion_history()
    assert loaded == {"promoted": [], "last_check": None}


def test_run_promotion_via_controller_preserves_structured_gauntlet_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Controller-backed ELO promotion checks must also preserve existing structured records."""
    _configure_isolated_roots(monkeypatch, tmp_path)
    gauntlet_entry = {
        "model_id": "candidate_v1.pth",
        "config": "hex8_2p",
        "elo": 1680,
        "timestamp": "2027-01-01T00:00:00",
        "method": "gauntlet",
    }
    auto_promote.save_promotion_history({"promoted": [gauntlet_entry], "last_check": None})

    class _DummyDecision:
        should_promote = False
        reason = "already evaluated"

    class _DummyController:
        def evaluate_promotion(self, **_kwargs):
            return _DummyDecision()

    monkeypatch.setattr(auto_promote, "HAS_PROMOTION_CONTROLLER", True)
    monkeypatch.setattr(auto_promote, "PromotionController", _DummyController)
    monkeypatch.setattr(
        auto_promote,
        "get_production_candidates",
        lambda _db: [{"model_id": "other_hex8_2p", "rating": 1850.0, "games": 150}],
    )

    assert auto_promote.run_promotion(tmp_path / "fake.db", dry_run=False) == []
    saved = json.loads(auto_promote.PROMOTION_LOG.read_text(encoding="utf-8"))
    assert saved["promoted"] == [gauntlet_entry]


def test_promote_after_gauntlet_positive_control_updates_canonical_and_symlinks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Normal promotion atomically updates production copy, canonical model, symlinks, and history."""
    _configure_isolated_roots(monkeypatch, tmp_path)
    candidate = _save_valid_hex8_2p_model(tmp_path / "models" / "candidate_v3.pth", marker=7.0)
    expected_bytes = candidate.read_bytes()

    ok = auto_promote.promote_after_gauntlet(
        candidate,
        "hex8",
        2,
        {"estimated_elo": 1720, "win_rate_vs_random": 0.98, "win_rate_vs_heuristic": 0.82},
        dry_run=False,
    )
    assert ok is True

    canonical = tmp_path / "models" / "canonical_hex8_2p.pth"
    best_link = tmp_path / "models" / "ringrift_best_hex8_2p.pth"
    latest_link = tmp_path / "models" / "production" / "hex8_2p" / "latest.pth"

    assert canonical.read_bytes() == expected_bytes
    assert best_link.is_symlink() and os.readlink(best_link) == "canonical_hex8_2p.pth"
    assert latest_link.is_symlink() and latest_link.read_bytes() == expected_bytes
    saved = json.loads(auto_promote.PROMOTION_LOG.read_text(encoding="utf-8"))
    assert len(saved["promoted"]) == 1
    assert saved["promoted"][0]["model_id"] == "candidate_v3.pth"
    assert saved["promoted"][0]["method"] == "gauntlet"

