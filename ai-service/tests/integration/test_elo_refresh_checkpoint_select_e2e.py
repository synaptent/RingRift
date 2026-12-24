"""End-to-end integration tests for the cluster Elo refresh and the checkpoint
Elo selector.

Exercises real entrypoints with synthetic fixtures and negative controls:
- scripts/run_cluster_elo_refresh.py
- scripts/select_best_checkpoint_by_elo.py
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_ROOT))


# ---------------------------------------------------------------------------
# 1. run_cluster_elo_refresh.py
# ---------------------------------------------------------------------------


def test_cluster_elo_refresh_errors_do_not_become_draws_and_draws_credit_half(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gauntlet exceptions must return an error (never 100 bogus draws); draws must credit 0.5."""
    from app.training import game_gauntlet
    from scripts import run_cluster_elo_refresh as rcer

    # Negative control: both gauntlets raise -> must report error and 0 games (NOT 100 draws!)
    def _failing_gauntlet(**kwargs):
        raise RuntimeError("checkpoint load failed")

    monkeypatch.setattr(game_gauntlet, "run_baseline_gauntlet", _failing_gauntlet)
    ev_fail = asyncio.run(
        rcer.run_evaluation_games(
            config_key="hex8_3p",
            model_path=tmp_path / "m.pth",
            harness="gumbel_mcts",
            budget=200,
            games_vs_random=50,
            games_vs_heuristic=50,
        )
    )
    assert "error" in ev_fail
    assert ev_fail["games_played"] == 0
    assert ev_fail["draws"] == 0

    # Partial success: random succeeds (8W/1L/1D), heuristic crashes -> only count 10 completed games!
    def _partial_gauntlet(**kwargs):
        if kwargs["opponents"][0].value == "random":
            return SimpleNamespace(
                opponent_results={"random": {"wins": 8, "losses": 1, "draws": 1, "games": 10}}
            )
        raise RuntimeError("heuristic timeout")

    monkeypatch.setattr(game_gauntlet, "run_baseline_gauntlet", _partial_gauntlet)
    ev_partial = asyncio.run(
        rcer.run_evaluation_games(
            config_key="hex8_3p",
            model_path=tmp_path / "m.pth",
            harness="gumbel_mcts",
            budget=200,
            games_vs_random=10,
            games_vs_heuristic=10,
        )
    )
    assert "error" not in ev_partial
    assert (ev_partial["games_played"], ev_partial["wins"], ev_partial["losses"], ev_partial["draws"]) == (
        10, 8, 1, 1
    )

    # record_elo_result credits all-draw match as 0.5 (1500.0), NOT 0.0 loss (1450.0)!
    db_path = tmp_path / "elo.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE elo_ratings (
            participant_id TEXT, board_type TEXT, num_players INTEGER,
            rating REAL, games_played INTEGER, wins INTEGER, losses INTEGER, draws INTEGER,
            last_update REAL,
            PRIMARY KEY (participant_id, board_type, num_players)
        )
        """
    )
    conn.commit()
    conn.close()

    elo_draw = rcer.record_elo_result(
        db_path=db_path,
        composite_id="canonical_hex8_3p:gumbel_mcts:b200",
        config_key="hex8_3p",
        games_played=10,
        wins=0,
        losses=0,
        draws=10,
        harness="gumbel_mcts",
        budget=200,
    )
    assert elo_draw == pytest.approx(1500.0)

    # Negative control: inconsistent counts raise ValueError
    with pytest.raises(ValueError):
        rcer.record_elo_result(
            db_path=db_path,
            composite_id="canonical_hex8_3p:gumbel_mcts:b200",
            config_key="hex8_3p",
            games_played=0,
            wins=0,
            losses=0,
            draws=0,
            harness="gumbel_mcts",
            budget=200,
        )


# ---------------------------------------------------------------------------
# 2. select_best_checkpoint_by_elo.py
# ---------------------------------------------------------------------------


def test_select_best_checkpoint_fails_closed_supports_hex8_and_rejects_nan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disqualified or NaN checkpoints must return None (never silently fall back to main ckpt),
    and hex8 must be accepted in CLI and selection."""
    from app.models import BoardType
    from scripts import select_best_checkpoint_by_elo as sbce

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    main_ckpt = models_dir / "hex8_2p_cand.pth"
    ep1_ckpt = models_dir / "hex8_2p_cand_ep1.pth"
    ep2_ckpt = models_dir / "hex8_2p_cand_ep2.pth"
    for p in (main_ckpt, ep1_ckpt, ep2_ckpt):
        p.write_bytes(b"FAKE_CKPT")

    monkeypatch.setattr(sbce, "is_versioned_checkpoint", lambda p: True)

    # Negative control 1: all checkpoints fail gating or have NaN -> returns None!
    def _eval_all_fail(ckpt, **kw):
        if ckpt == ep1_ckpt:
            return {
                "checkpoint": str(ckpt),
                "win_rate": 0.9,
                "estimated_elo": float("nan"),
                "vs_random": {"win_rate": 0.95},
                "vs_heuristic": {"win_rate": 0.8},
            }
        return {
            "checkpoint": str(ckpt),
            "win_rate": 0.1,
            "estimated_elo": 600.0,
            "vs_random": {"win_rate": 0.1},
            "vs_heuristic": {"win_rate": 0.0},
        }

    monkeypatch.setattr(sbce, "evaluate_checkpoint", _eval_all_fail)
    best, results = sbce.select_best_checkpoint(
        candidate_id="hex8_2p_cand",
        models_dir=str(models_dir),
        board_type=BoardType.HEX8,
        num_players=2,
    )
    assert best is None
    assert len(results) == 3

    # Positive control: ep2 qualifies with finite Elo -> selected cleanly and atomic copy works
    def _eval_ep2_passes(ckpt, **kw):
        if ckpt == ep2_ckpt:
            return {
                "checkpoint": str(ckpt),
                "win_rate": 0.8,
                "estimated_elo": 1620.0,
                "vs_random": {"win_rate": 0.95},
                "vs_heuristic": {"win_rate": 0.90},
            }
        return _eval_all_fail(ckpt, **kw)

    monkeypatch.setattr(sbce, "evaluate_checkpoint", _eval_ep2_passes)
    best_ok, _ = sbce.select_best_checkpoint(
        candidate_id="hex8_2p_cand",
        models_dir=str(models_dir),
        board_type=BoardType.HEX8,
        num_players=2,
    )
    assert best_ok == ep2_ckpt.resolve()

    # CLI accepts --board-type hex8 and --copy-best atomically writes _elo_best.pth
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "select_best_checkpoint_by_elo.py",
            "--candidate-id",
            "hex8_2p_cand",
            "--models-dir",
            str(models_dir),
            "--board-type",
            "hex8",
            "--copy-best",
        ],
    )
    assert sbce.main() == 0
    assert (models_dir / "hex8_2p_cand_elo_best.pth").read_bytes() == b"FAKE_CKPT"
    assert not list(models_dir.glob("*.tmp"))
