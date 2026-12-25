"""End-to-end tests for loading models in the baseline gauntlet and for the
export for all architectures.

- scripts/baseline_gauntlet.py
- scripts/export_for_all_architectures.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_ROOT))


# ---------------------------------------------------------------------------
# 1. baseline_gauntlet.py
# ---------------------------------------------------------------------------


def test_baseline_gauntlet_refuses_missing_or_corrupt_checkpoints(tmp_path: Path) -> None:
    """Missing or corrupt checkpoints raise an error, never play as HeuristicAI."""
    from app.models import BoardType
    from scripts import baseline_gauntlet as bg

    # Negative control 1: missing checkpoint must raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        bg.create_ai_from_model(
            {"path": str(tmp_path / "missing_hex8_2p.pth"), "type": "nn"},
            player=1,
            board_type=BoardType.HEX8,
            num_players=2,
        )

    # Negative control 2: corrupt checkpoint must raise RuntimeError
    corrupt_ckpt = tmp_path / "corrupt_hex8_2p.pth"
    corrupt_ckpt.write_bytes(b"NOT A VALID PYTORCH CHECKPOINT")
    with pytest.raises(RuntimeError):
        bg.create_ai_from_model(
            {"path": str(corrupt_ckpt), "type": "nn"},
            player=1,
            board_type=BoardType.HEX8,
            num_players=2,
        )

    # Negative control 3: num_games <= 0 raises ValueError (no ZeroDivisionError)
    with pytest.raises(ValueError):
        bg.run_gauntlet_for_model(
            {"path": "", "type": "random"},
            num_games=0,
            board_type=BoardType.SQUARE8,
            num_players=2,
        )

    # Positive control: a named baseline still loads
    ai, players = bg.create_ai_from_model(
        {"path": "", "type": "mcts"}, player=2, board_type=BoardType.SQUARE8, num_players=2
    )
    assert ai.player_number == 2
    assert players == 2


def test_promotion_daemon_does_not_rate_a_model_that_cannot_load(tmp_path: Path) -> None:
    """The daemon gets no result for a missing or broken checkpoint, so it can't promote it."""
    from scripts import unified_promotion_daemon as upd

    runner = upd.GauntletRunner(upd.DaemonConfig(games_per_baseline=1))
    assert runner.run_gauntlet(tmp_path / "missing_square8_2p.pth") is None

    broken = tmp_path / "broken_square8_2p.pth"
    broken.write_bytes(b"NOT A VALID PYTORCH CHECKPOINT")
    assert runner.run_gauntlet(broken) is None


# ---------------------------------------------------------------------------
# 2. export_for_all_architectures.py
# ---------------------------------------------------------------------------


def test_export_for_all_architectures_relative_dir_stale_rejection_and_zero_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative output_dir anchors to caller cwd, no-op exporter cannot reuse stale NPZ,
    and 0-sample NPZs are rejected."""
    from scripts import export_for_all_architectures as efaa

    caller_dir = tmp_path / "caller"
    out_rel = Path("rel_out")
    (caller_dir / out_rel).mkdir(parents=True)
    monkeypatch.chdir(caller_dir)

    # Pre-populate a stale valid NPZ at the final output path
    stale_npz = caller_dir / out_rel / "arch_comparison_hex8_2p_v4.npz"
    np.savez_compressed(stale_npz, features=np.zeros((2, 64, 9, 9), dtype=np.float32))
    stale_bytes = stale_npz.read_bytes()

    # Negative control 1: no-op exporter exiting 0 must fail and keep stale NPZ untouched
    monkeypatch.setattr(
        efaa.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr=""),
    )
    ok_noop, _ = efaa.run_export("hex8", 2, "v4", str(out_rel), use_discovery=False)
    assert ok_noop is False
    assert stale_npz.read_bytes() == stale_bytes

    # Negative control 2: 0-sample NPZ must be rejected by verify_npz_channels
    empty_npz = tmp_path / "empty.npz"
    np.savez_compressed(empty_npz, features=np.zeros((0, 64, 9, 9), dtype=np.float32))
    ok_empty, _ = efaa.verify_npz_channels(str(empty_npz), expected_channels=64)
    assert ok_empty is False

    # Positive control: exporter writing fresh valid staged NPZ replaces output atomically
    def _writing_exporter(cmd, **kw):
        staged = Path(cmd[cmd.index("--output") + 1])
        assert staged.is_absolute()
        np.savez_compressed(staged, features=np.ones((5, 64, 9, 9), dtype=np.float32))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(efaa.subprocess, "run", _writing_exporter)
    ok_good, msg = efaa.run_export("hex8", 2, "v4", str(out_rel), use_discovery=False)
    assert ok_good is True
    assert "5 samples, 64 channels" in msg
    assert not list((caller_dir / out_rel).glob("*.tmp.npz"))
