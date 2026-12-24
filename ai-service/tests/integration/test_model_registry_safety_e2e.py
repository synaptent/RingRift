"""End-to-end tests for ModelRegistry and UnifiedModelStore safety.

Real SQLite transactions and rollbacks, atomic export and import, and negative
controls across:
1. ModelRegistry & AutoPromoter (`app/training/model_registry.py`)
2. UnifiedModelStore (`app/training/unified_model_store.py`)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from app.training.model_registry import (
    AutoPromoter,
    ModelMetrics,
    ModelRegistry,
    ModelStage,
    ModelType,
    reset_model_registry,
)
from app.training.unified_model_store import UnifiedModelStore


def test_model_registry_atomic_promotion_rollback_export_import_and_autopromoter_guards(
    tmp_path: Path,
) -> None:
    """Prove ModelRegistry rolls back failed production swaps atomically, rejects non-dict imports, and blocks unrated AutoPromoter promotions."""
    reg = ModelRegistry(registry_dir=tmp_path / "reg")
    m_file = tmp_path / "weights.pt"
    m_file.write_bytes(b"real-weights-v1")

    # 1. Register v1 and promote to PRODUCTION
    mid, v1 = reg.register_model(
        name="Hex8 Prod",
        model_path=m_file,
        metrics=ModelMetrics(elo=1550.0, games_played=120),
    )
    reg.promote(mid, v1, ModelStage.STAGING)
    reg.promote(mid, v1, ModelStage.PRODUCTION)

    # Register v2 in STAGING; simulate failure during second update_stage inside promote()
    _, v2 = reg.register_model(
        name="Hex8 Prod",
        model_path=m_file,
        model_id=mid,
        metrics=ModelMetrics(elo=1620.0, games_played=120),
        initial_stage=ModelStage.STAGING,
    )
    real_update_stage = reg.db.update_stage
    calls = {"n": 0}

    def _fail_second_update(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise sqlite3.OperationalError("simulated disk error mid-promotion")
        return real_update_stage(*args, **kwargs)

    with (
        patch.object(reg.db, "update_stage", side_effect=_fail_second_update),
        pytest.raises(sqlite3.OperationalError, match="simulated disk error"),
    ):
        reg.promote(mid, v2, ModelStage.PRODUCTION)

    # Atomic rollback proved: v1 MUST still be PRODUCTION (NOT archived!) and v2 still STAGING
    assert reg.get_model(mid, v1).stage == ModelStage.PRODUCTION
    assert reg.get_model(mid, v2).stage == ModelStage.STAGING

    # 2. Export atomic + corrupt non-dict import metadata rejected cleanly
    export_pt = tmp_path / "export" / "hex8_prod.pt"
    reg.export_model(mid, v1, export_pt)
    assert export_pt.exists()
    assert export_pt.with_suffix(".json").exists()
    assert not list(export_pt.parent.glob("*.tmp"))

    bad_meta = export_pt.with_suffix(".json")
    bad_meta.write_text(json.dumps(["not", "a", "dict"]))
    with pytest.raises(ValueError, match="expected object"):
        reg.import_model(export_pt)

    # 3. AutoPromoter rejects elo=None and bool elo/games_played even when NO production model exists
    reg_empty = ModelRegistry(registry_dir=tmp_path / "reg_empty")
    u_id, u_v = reg_empty.register_model(
        name="Unrated",
        model_path=m_file,
        model_type=ModelType.EXPERIMENTAL,
        metrics=ModelMetrics(elo=None, games_played=200),
        initial_stage=ModelStage.STAGING,
    )
    b_id, b_v = reg_empty.register_model(
        name="BoolElo",
        model_path=m_file,
        model_type=ModelType.EXPERIMENTAL,
        metrics=ModelMetrics(elo=True, games_played=200),  # type: ignore[arg-type]
        initial_stage=ModelStage.STAGING,
    )
    promoter = AutoPromoter(reg_empty, min_games=100)
    ok_none, reason_none = promoter.evaluate_for_production(u_id, u_v)
    assert ok_none is False
    assert "No Elo" in reason_none
    ok_bool, _ = promoter.evaluate_for_production(b_id, b_v)
    assert ok_bool is False

    reg.close()
    reg_empty.close()
    reset_model_registry()


def test_unified_model_store_rejects_out_of_range_win_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UnifiedModelStore accepts a win rate only between 0 and 1."""
    monkeypatch.setattr(UnifiedModelStore, "_instance", None)
    model_file = tmp_path / "hex8_2p_v1.pt"
    model_file.write_bytes(b"weights")
    store = UnifiedModelStore(tmp_path / "store_reg")

    # Negative controls: out-of-range win_rate rejected
    for bad_wr in (-0.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError):
            store.register(name="hex8_2p_bad", model_path=model_file, win_rate=bad_wr)  # type: ignore[arg-type]

    with patch.object(store, "_register_composite_participant"):
        mid, ver = store.register(
            name="hex8_2p_good", model_path=model_file, elo=1520.0, win_rate=0.62
        )
    assert store.get(mid, ver).win_rate == 0.62
    store._get_registry().close()
