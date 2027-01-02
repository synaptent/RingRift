"""Regression tests for data integrity in OWCImportDaemon and scripts/auto_deploy_models.py."""

from __future__ import annotations

import asyncio
import json
import shlex
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import app.coordination.owc_import_daemon as owc_mod
import scripts.auto_deploy_models as deploy_mod
from app.coordination.owc_import_daemon import OWCImportConfig, OWCImportDaemon
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _sandbox_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def _create_wal_db_with_uncheckpointed_row(db_path: Path) -> sqlite3.Connection:
    """Create a WAL SQLite DB with one checkpointed game and one WAL-only game."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner INTEGER)")
    conn.execute("INSERT INTO games VALUES ('base_game', 1)")
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("INSERT INTO games VALUES ('wal_only_game', 2)")
    conn.commit()
    wal_path = Path(f"{db_path}-wal")
    assert wal_path.exists() and wal_path.stat().st_size > 0
    return conn


def _game_ids(db_path: Path) -> set[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return {row[0] for row in conn.execute("SELECT game_id FROM games")}


class TestOWCImportDaemonIntegrity:
    """Tests for WAL/journal fail-closed snapshots, rsync reaping, and safe quoting."""

    @pytest.mark.asyncio
    async def test_local_wal_snapshot_failure_fails_closed_without_raw_copy(
        self, tmp_path: Path
    ) -> None:
        """If WAL snapshotting fails, local OWC import must fail closed instead of falling back to raw shutil.copy2."""
        owc_dir = tmp_path / "owc"
        staging_dir = tmp_path / "staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        src_db = owc_dir / "games" / "wal_test.db"
        writer_conn = _create_wal_db_with_uncheckpointed_row(src_db)

        existing_local = staging_dir / "games_wal_test.db"
        with closing(sqlite3.connect(existing_local)) as conn:
            conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner INTEGER)")
            conn.execute("INSERT INTO games VALUES ('keep_existing_game', 1)")
            conn.commit()

        daemon = OWCImportDaemon(
            OWCImportConfig(owc_base_path=str(owc_dir), staging_dir=staging_dir)
        )
        daemon._is_local = True

        try:
            # Force snapshot failure: must NOT fall back to raw shutil.copy2 and clobber existing_local
            with (
                patch.object(owc_mod, "is_pull_to_internal_allowed", return_value=True),
                patch.object(owc_mod, "should_backoff_internal_write", return_value=False),
                patch(
                    "app.utils.sqlite_utils.write_sqlite_snapshot",
                    side_effect=sqlite3.OperationalError("database is locked"),
                ),
            ):
                failed_result = await daemon._sync_database("games/wal_test.db")

            assert failed_result is None
            assert _game_ids(existing_local) == {"keep_existing_game"}

            # Positive control: when snapshot succeeds, WAL-only row is preserved in staged DB
            with (
                patch.object(owc_mod, "is_pull_to_internal_allowed", return_value=True),
                patch.object(owc_mod, "should_backoff_internal_write", return_value=False),
                patch.object(
                    daemon,
                    "_validate_import",
                    new_callable=AsyncMock,
                    return_value=SimpleNamespace(valid=True, error=None),
                ),
            ):
                ok_result = await daemon._sync_database("games/wal_test.db")

            assert ok_result == existing_local
            assert _game_ids(existing_local) == {"base_game", "wal_only_game"}
        finally:
            writer_conn.close()

    @pytest.mark.asyncio
    async def test_local_hot_journal_uses_snapshot_and_fails_closed(self, tmp_path: Path) -> None:
        """A .db with a non-empty -journal sidecar must snapshot rather than raw-copy via shutil.copy2."""
        owc_dir = tmp_path / "owc"
        staging_dir = tmp_path / "staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        src_db = owc_dir / "games" / "journaled.db"
        src_db.parent.mkdir(parents=True, exist_ok=True)
        # Simulate a 0-byte DB beside a non-empty rollback journal (must fail closed, never raw-copy)
        src_db.write_bytes(b"")
        Path(f"{src_db}-journal").write_bytes(b"hot-journal-bytes" * 32)

        daemon = OWCImportDaemon(
            OWCImportConfig(owc_base_path=str(owc_dir), staging_dir=staging_dir)
        )
        daemon._is_local = True

        with (
            patch.object(owc_mod, "is_pull_to_internal_allowed", return_value=True),
            patch.object(owc_mod, "should_backoff_internal_write", return_value=False),
            patch.object(shutil, "copy2", wraps=shutil.copy2) as mock_copy2,
        ):
            result = await daemon._sync_database("games/journaled.db")

        mock_copy2.assert_not_called()
        assert result is None
        assert not (staging_dir / "games_journaled.db").exists()

    @pytest.mark.asyncio
    async def test_remote_rsync_kills_and_reaps_subprocess_on_cancellation(
        self, tmp_path: Path
    ) -> None:
        """Cancelling remote rsync in _sync_database must kill and reap the child process."""
        daemon = OWCImportDaemon(
            OWCImportConfig(owc_base_path="/owc", staging_dir=tmp_path / "staging")
        )
        daemon._is_local = False

        mock_proc = MagicMock()
        mock_proc.returncode = None
        mock_proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock(return_value=-9)

        with (
            patch.object(owc_mod, "is_pull_to_internal_allowed", return_value=True),
            patch.object(owc_mod, "should_backoff_internal_write", return_value=False),
            patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=mock_proc)),
            pytest.raises(asyncio.CancelledError),
        ):
            await daemon._sync_database("games/test.db")

        mock_proc.kill.assert_called_once()
        mock_proc.wait.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_scan_owc_database_safely_quotes_special_characters(self, tmp_path: Path) -> None:
        """_scan_owc_database must shell-quote paths containing single quotes or spaces."""
        daemon = OWCImportDaemon(
            OWCImportConfig(owc_base_path="/owc/data", staging_dir=tmp_path / "staging")
        )
        captured_cmds: list[str] = []

        async def fake_run(cmd: str) -> tuple[bool, str]:
            captured_cmds.append(cmd)
            return True, "hex8_2p|42\n"

        with patch.object(daemon, "_run_ssh_command", side_effect=fake_run):
            info = await daemon._scan_owc_database("sub dir/o'brien.db")

        assert info is not None and info.configs == {"hex8_2p": 42}
        assert len(captured_cmds) == 1
        tokens = shlex.split(captured_cmds[0])
        assert tokens[0] == "sqlite3"
        assert tokens[1] == "/owc/data/sub dir/o'brien.db"


class TestAutoDeployModelsIntegrity:
    """Tests for temp output isolation, atomic model writes, and safe archive/samefile handling."""

    def test_evaluate_model_uses_private_temp_output_path(self, tmp_path: Path) -> None:
        """evaluate_model must not pass hardcoded /tmp/eval_result.json to the tournament subprocess."""
        model = tmp_path / "cand.pt"
        baseline = tmp_path / "base.pt"
        model.write_bytes(b"cand")
        baseline.write_bytes(b"base")

        captured_output_paths: list[Path] = []

        def fake_run(cmd, **_kwargs):
            idx = cmd.index("--output-json")
            out_path = Path(cmd[idx + 1])
            captured_output_paths.append(out_path)
            out_path.write_text(json.dumps({"model_a_win_rate": 0.62}), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with patch.object(deploy_mod.subprocess, "run", side_effect=fake_run):
            res = deploy_mod.evaluate_model(model, baseline, "hex8", 2, games=10)

        assert res.passed is True
        assert res.win_rate == pytest.approx(0.62)
        assert len(captured_output_paths) == 1
        assert str(captured_output_paths[0]) != "/tmp/eval_result.json"
        assert not captured_output_paths[0].exists(), "Private temp directory should be cleaned up"

    def test_deploy_to_sandbox_preserves_existing_model_on_copy_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mid-copy failure in deploy_to_sandbox must leave the live sandbox model intact."""
        sandbox_dir = tmp_path / "public" / "models"
        sandbox_dir.mkdir(parents=True)
        live_target = sandbox_dir / "nnue_hex8_2p.pt"
        live_target.write_bytes(b"live-sandbox-weights")
        src_model = tmp_path / "new_model.pt"
        src_model.write_bytes(b"new-weights-payload")

        monkeypatch.setattr(deploy_mod, "SANDBOX_MODEL_DIR", sandbox_dir)
        monkeypatch.setattr(shutil, "_HAS_FCOPYFILE", False, raising=False)
        monkeypatch.setattr(shutil, "_USE_CP_SENDFILE", False, raising=False)

        def failing_copyfileobj(fsrc, fdst, length=0):
            fdst.write(b"partial")
            raise OSError("simulated disk full")

        monkeypatch.setattr(shutil, "copyfileobj", failing_copyfileobj)

        ok = deploy_mod.deploy_to_sandbox(src_model, "hex8", 2)

        assert ok is False
        assert live_target.read_bytes() == b"live-sandbox-weights"

    def test_run_deployment_pipeline_same_second_archives_and_samefile_symlink(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Same-second deployments must preserve earlier archives and tolerate symlinked current_model."""
        nnue_dir = tmp_path / "models" / "nnue"
        sandbox_dir = tmp_path / "public" / "models"
        log_path = tmp_path / "logs" / "deployments.json"
        nnue_dir.mkdir(parents=True)
        sandbox_dir.mkdir(parents=True)
        log_path.parent.mkdir(parents=True)

        monkeypatch.setattr(deploy_mod, "NNUE_DIR", nnue_dir)
        monkeypatch.setattr(deploy_mod, "SANDBOX_MODEL_DIR", sandbox_dir)
        monkeypatch.setattr(deploy_mod, "DEPLOYMENT_LOG", log_path)

        class _FixedDateTime:
            @classmethod
            def now(cls):
                class _Stamp:
                    def strftime(self, _fmt: str) -> str:
                        return "20270101_120000"

                    def isoformat(self) -> str:
                        return "2027-01-01T12:00:00"

                return _Stamp()

        monkeypatch.setattr(deploy_mod, "datetime", _FixedDateTime)

        current_model = nnue_dir / "nnue_hex8_2p.pt"
        current_model.write_bytes(b"v0-weights")

        cand1 = tmp_path / "cand1.pt"
        cand1.write_bytes(b"v1-weights")
        cand2 = tmp_path / "cand2.pt"
        cand2.write_bytes(b"v2-weights")

        assert deploy_mod.run_deployment_pipeline(cand1, "hex8", 2, skip_eval=True) is True
        assert deploy_mod.run_deployment_pipeline(cand2, "hex8", 2, skip_eval=True) is True

        archives = sorted((nnue_dir / "archive").glob("nnue_hex8_2p_20270101_120000*.pt"))
        assert len(archives) == 2
        assert {p.read_bytes() for p in archives} == {b"v0-weights", b"v1-weights"}
        assert current_model.read_bytes() == b"v2-weights"

        # Symlink pointing to current_model must not raise SameFileError or truncate current_model
        alias = tmp_path / "alias_current.pt"
        alias.symlink_to(current_model)
        assert deploy_mod.run_deployment_pipeline(alias, "hex8", 2, skip_eval=True) is True
        assert current_model.read_bytes() == b"v2-weights"
