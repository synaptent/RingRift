"""Tests that import, distillation, gauntlet, and invariant soak scripts close GameReplayDB handles."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class _TrackingDB:
    """Minimal GameReplayDB stand-in that tracks close() calls."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.closed = False
        self.unreadable_games: list[str] = []

    def close(self) -> None:
        self.closed = True

    def get_game_count(self) -> int:
        return 1

    @contextlib.contextmanager
    def _get_conn(self):
        conn = MagicMock()
        cursor = MagicMock()
        cursor.fetchone.return_value = (3,)
        cursor.fetchall.return_value = []
        conn.execute.return_value = cursor
        yield conn

    def iterate_games(self, *args, **kwargs):
        return iter(())


def test_import_gpu_selfplay_to_db_closes_db_handle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main() closes the output GameReplayDB handle before exiting."""
    import scripts.import_gpu_selfplay_to_db as mod

    jsonl_path = tmp_path / "games.jsonl"
    jsonl_path.write_text('{"game_id": "g1"}\n', encoding="utf-8")
    out_db = tmp_path / "out.db"

    created: list[_TrackingDB] = []

    def _make_db(*args, **kwargs):
        db = _TrackingDB(*args, **kwargs)
        created.append(db)
        return db

    monkeypatch.setattr(mod, "GameReplayDB", _make_db)
    monkeypatch.setattr(mod, "import_game", lambda *a, **kw: True)
    monkeypatch.setattr(
        sys,
        "argv",
        ["import_gpu_selfplay_to_db.py", "--input", str(jsonl_path), "--output", str(out_db)],
    )

    with pytest.raises(SystemExit) as exc_info:
        mod.main()

    assert exc_info.value.code == 0
    assert len(created) == 1
    assert created[0].closed is True


def test_distill_to_nnue_dataset_iter_closes_db_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DistillationDataset.__iter__ closes each GameReplayDB handle after iterating."""
    import scripts.distill_to_nnue as mod

    db_file = tmp_path / "train.db"
    db_file.write_bytes(b"")

    created: list[_TrackingDB] = []

    def _make_db(*args, **kwargs):
        db = _TrackingDB(*args, **kwargs)
        created.append(db)
        return db

    monkeypatch.setattr(mod, "GameReplayDB", _make_db)
    monkeypatch.setattr(mod.MoveDataValidator, "require_normalized_moves", lambda _p: None)
    monkeypatch.setattr(mod, "marked_games", lambda _conn: set())

    dataset = mod.DistillationDataset(
        db_paths=[str(db_file)],
        teacher_model=MagicMock(),
        config=mod.DistillationConfig(num_positions=5),
    )

    assert list(dataset) == []
    assert len(created) == 1
    assert created[0].closed is True


def test_two_stage_gauntlet_closes_summary_db_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_gauntlet closes the GameReplayDB handle opened for end-of-run game count."""
    import app.db.game_replay as game_replay_mod
    import scripts.two_stage_gauntlet as mod
    from app.models import BoardType

    db_file = tmp_path / "gauntlet.db"
    created: list[_TrackingDB] = []

    def _make_db(*args, **kwargs):
        db = _TrackingDB(*args, **kwargs)
        created.append(db)
        return db

    monkeypatch.setattr(mod, "STAGE1_DIR", tmp_path)
    monkeypatch.setattr(mod, "get_gauntlet_db_path", lambda *_a, **_kw: db_file)
    monkeypatch.setattr(game_replay_mod, "GameReplayDB", _make_db)

    results = mod.run_two_stage_gauntlet(
        models=[],
        board_type=BoardType.SQUARE8,
        num_players=2,
        parallel=1,
        record_games=True,
    )

    assert results == []
    assert len(created) == 1
    assert created[0].closed is True


def test_run_invariant_soak_closes_db_handle_on_empty_and_missing_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_python_soak_for_db closes its GameReplayDB handle on empty DB and early error returns."""
    import scripts.run_invariant_soak as mod

    db_file = tmp_path / "canonical_square8_2p.db"
    created: list[_TrackingDB] = []

    def _make_db(*args, **kwargs):
        db = _TrackingDB(*args, **kwargs)
        created.append(db)
        return db

    monkeypatch.setattr(mod, "GameReplayDB", _make_db)

    assert mod._python_soak_for_db(db_file, max_games=5) is True
    assert len(created) == 1
    assert created[0].closed is True

    # Also verify early return when get_initial_state() returns None.
    class _MissingStateDB(_TrackingDB):
        @contextlib.contextmanager
        def _get_conn(self):
            conn = MagicMock()
            cursor = MagicMock()
            cursor.fetchall.return_value = [{"game_id": "g_missing"}]
            conn.execute.return_value = cursor
            yield conn

        def get_initial_state(self, _gid: str):
            return None

    created_err: list[_MissingStateDB] = []

    def _make_err_db(*args, **kwargs):
        db = _MissingStateDB(*args, **kwargs)
        created_err.append(db)
        return db

    with patch.object(mod, "GameReplayDB", side_effect=_make_err_db):
        assert mod._python_soak_for_db(db_file, max_games=5) is False

    assert len(created_err) == 1
    assert created_err[0].closed is True
