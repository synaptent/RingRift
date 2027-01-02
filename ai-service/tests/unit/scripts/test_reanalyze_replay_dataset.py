"""Regression tests for scripts/reanalyze_replay_dataset.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, Move
from app.training.initial_state import create_initial_state
from scripts import reanalyze_replay_dataset as reanalyze


def _create_replay_db(db_path: Path, game_id: str = "reanalyze-1") -> None:
    initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    state = initial.model_copy(deep=True)
    moves: list[Move] = []
    for idx in range(5):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        base = legal[0] if legal else GameEngine.synthesize_bookkeeping_move(
            GameEngine.get_phase_requirement(state, state.current_player), state
        )
        assert base is not None
        mv = base.model_copy(update={"id": f"m{idx + 1}", "move_number": idx + 1, "timestamp": datetime.now()})
        moves.append(mv)
        state = GameEngine.apply_move(state, mv, trace_mode=True)

    final = state.model_copy(deep=True)
    final.game_status = GameStatus.COMPLETED
    final.winner = 1

    with GameReplayDB(str(db_path)) as db:
        db.store_game(
            game_id=game_id,
            initial_state=initial,
            final_state=final,
            moves=moves,
            metadata={"source": "test", "termination_reason": "ring_elimination"},
        )


def _patch_lightweight_reanalysis(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubEncoder:
        def _extract_features(self, _state):
            return np.zeros((2, 8, 8), dtype=np.float32), np.zeros((4,), dtype=np.float32)

        def encode_move(self, _move, _board):
            return 0

    monkeypatch.setattr(reanalyze, "_build_encoder", lambda *_a, **_kw: _StubEncoder())
    monkeypatch.setattr(
        reanalyze,
        "encode_state_with_history",
        lambda *_a, **_kw: (np.zeros((2, 8, 8), dtype=np.float32), np.zeros((4,), dtype=np.float32)),
    )
    monkeypatch.setattr(
        reanalyze,
        "_reanalyze_mcts_policy",
        lambda *_a, **_kw: (np.array([0], dtype=np.int32), np.array([1.0], dtype=np.float32)),
    )


def test_reanalyze_no_rank_aware_values_uses_player_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """use_rank_aware_values=False must use Player.player_number instead of raising AttributeError."""
    db_path = tmp_path / "games.db"
    out_npz = tmp_path / "out.npz"
    _create_replay_db(db_path)
    _patch_lightweight_reanalysis(monkeypatch)
    monkeypatch.setattr(
        reanalyze,
        "value_from_final_winner",
        lambda _state, perspective: 1.0 if perspective == 1 else -1.0,
    )

    reanalyze.reanalyze_replay_dataset(
        db_path=str(db_path),
        board_type=BoardType.SQUARE8,
        num_players=2,
        output_path=str(out_npz),
        use_rank_aware_values=False,
    )

    assert out_npz.exists()
    with np.load(out_npz, allow_pickle=True) as data:
        assert len(data["values"]) == 5
        assert data["values_mp"][0, 0] == pytest.approx(1.0)
        assert data["values_mp"][0, 1] == pytest.approx(-1.0)


def test_parity_fixtures_dir_ignores_non_dict_dirs_and_bool_diverged_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Malformed fixture files, *.json directories, and bool diverged_at must not crash or drop games."""
    db_path = tmp_path / "games.db"
    out_npz = tmp_path / "out.npz"
    fix_dir = tmp_path / "fixtures"
    fix_dir.mkdir()
    (fix_dir / "nested.json").mkdir()
    (fix_dir / "list.json").write_text("[1, 2, 3]", encoding="utf-8")
    (fix_dir / "bool_div.json").write_text(
        json.dumps({"game_id": "reanalyze-1", "diverged_at": True}), encoding="utf-8"
    )
    _create_replay_db(db_path, game_id="reanalyze-1")
    _patch_lightweight_reanalysis(monkeypatch)

    reanalyze.reanalyze_replay_dataset(
        db_path=str(db_path),
        board_type=BoardType.SQUARE8,
        num_players=2,
        output_path=str(out_npz),
        parity_fixtures_dir=str(fix_dir),
        use_rank_aware_values=True,
    )

    assert out_npz.exists()
    with np.load(out_npz, allow_pickle=True) as data:
        assert len(data["values"]) == 5


def test_standalone_cli_help_works_without_pythonpath() -> None:
    """Direct python3 scripts/reanalyze_replay_dataset.py --help must work without PYTHONPATH."""
    script = Path(reanalyze.__file__).resolve()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=script.parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--policy-target" in proc.stdout


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--sample-every", "0"],
        ["--history-length", "-1"],
        ["--policy-search-think-time-ms", "0"],
        ["--policy-temperature", "0"],
        ["--policy-temperature", "nan"],
        ["--max-games", "0"],
    ],
)
def test_cli_rejects_invalid_numeric_bounds_and_directories(
    tmp_path: Path, extra_args: list[str]
) -> None:
    """CLI must reject invalid numeric bounds and directory --db/--output paths with exit code 2."""
    db_file = tmp_path / "games.db"
    db_file.write_bytes(b"")
    out_npz = tmp_path / "out.npz"
    base = [
        "--db",
        str(db_file),
        "--board-type",
        "square8",
        "--num-players",
        "2",
        "--output",
        str(out_npz),
    ]

    with pytest.raises(SystemExit) as exc:
        reanalyze._parse_args([*base, *extra_args])
    assert exc.value.code == 2

    for bad_paths in (
        ["--db", str(tmp_path), "--board-type", "square8", "--num-players", "2", "--output", str(out_npz)],
        ["--db", str(db_file), "--board-type", "square8", "--num-players", "2", "--output", str(tmp_path)],
    ):
        with pytest.raises(SystemExit) as path_exc:
            reanalyze._parse_args(bad_paths)
        assert path_exc.value.code == 2
