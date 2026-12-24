"""Test cleanup_owc and cleanup_s3 using fake subprocess.run and fake boto3 only."""

from __future__ import annotations

import io
import os
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import types
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import pytest

from scripts import cluster_cleanup_orphan_games as cleanup


def _make_db(path: Path, *, with_orphan: bool = True, with_live: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                total_moves INTEGER,
                created_at TEXT,
                game_status TEXT,
                moves TEXT,
                moves_json TEXT
            );
            CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_json TEXT);
            CREATE TABLE game_players (game_id TEXT);
            CREATE TABLE game_initial_state (game_id TEXT);
            """
        )
        if with_orphan:
            conn.executescript(
                """
                INSERT INTO games VALUES ('orphan','hex8',2,6,'now','completed',NULL,NULL);
                INSERT INTO game_players VALUES ('orphan');
                INSERT INTO game_initial_state VALUES ('orphan');
                """
            )
        if with_live:
            conn.executescript(
                """
                INSERT INTO games VALUES ('live','hex8',2,2,'now','completed',NULL,NULL);
                INSERT INTO game_moves VALUES ('live', 0, '{}');
                INSERT INTO game_moves VALUES ('live', 1, '{}');
                INSERT INTO game_players VALUES ('live');
                INSERT INTO game_initial_state VALUES ('live');
                """
            )


def _game_ids(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return [row[0] for row in conn.execute("SELECT game_id FROM games ORDER BY game_id")]


class FakeOWC:
    """In-process fake for ssh against a temporary directory tree."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.commands: list[list[str]] = []
        self.download_hook: Any = None
        self.upload_hook: Any = None
        self.commit_hook: Any = None

    def _check_inside_root(self, target: Path) -> Path:
        resolved = target.resolve()
        assert resolved == self.root or self.root in resolved.parents, f"Refusing path outside fake root: {resolved}"
        return resolved

    def run(self, cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(cmd))
        if cmd[0] == "ssh":
            if cmd[-1].startswith("cat "):
                return self._run_transfer(cmd, **kwargs)
            return self._run_ssh(cmd)
        raise AssertionError(f"Unexpected subprocess command: {cmd!r}")

    def _run_ssh(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        remote_cmd = cmd[-1]
        try:
            tokens = shlex.split(remote_cmd)
        except ValueError as exc:
            return subprocess.CompletedProcess(cmd, 2, "", str(exc))

        if tokens and tokens[0] == "find":
            if len(tokens) < 2 or any(tok in (";", "&&", "||", "|") for tok in tokens):
                return subprocess.CompletedProcess(cmd, 1, "", "shell parse error")
            base = Path(tokens[1])
            if not base.exists():
                return subprocess.CompletedProcess(cmd, 1, "", f"missing {base}")
            self._check_inside_root(base)
            found = sorted(str(p) for p in base.rglob("*.db") if p.is_file())
            stdout = "\n".join(found) + ("\n" if found else "")
            return subprocess.CompletedProcess(cmd, 0, stdout, "")

        if len(tokens) >= 3 and tokens[0] == "python3" and tokens[1] == "-c":
            code = tokens[2]
            script_args = tokens[3:]
            # Ensure every path argument is inside our temporary fake root.
            for arg in script_args:
                if arg.startswith("/"):
                    self._check_inside_root(Path(arg))
            if self.commit_hook is not None and ("replace" in code or "rename" in code):
                self.commit_hook(script_args)
            return self._exec_remote_python(cmd, code, script_args)

        if tokens[:3] == ["rm", "-f", "--"] and len(tokens) == 4:
            target = self._check_inside_root(Path(tokens[3]))
            target.unlink(missing_ok=True)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        raise AssertionError(f"Unsupported fake ssh command: {remote_cmd!r}")

    def _exec_remote_python(
        self, cmd: list[str], code: str, script_args: list[str]
    ) -> subprocess.CompletedProcess[str]:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["-c", *script_args]
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                exec(compile(code, "<fake-remote>", "exec"), {"__name__": "__main__"})
            return subprocess.CompletedProcess(cmd, 0, stdout_buf.getvalue(), stderr_buf.getvalue())
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
            err = stderr_buf.getvalue()
            if isinstance(exc.code, str):
                err += exc.code
            return subprocess.CompletedProcess(cmd, rc, stdout_buf.getvalue(), err)
        except Exception as exc:  # noqa: BLE001
            return subprocess.CompletedProcess(cmd, 1, stdout_buf.getvalue(), str(exc))
        finally:
            sys.argv = old_argv

    @property
    def transfers(self) -> list[str]:
        return [cmd[-1] for cmd in self.commands if cmd[-1].startswith("cat ")]

    def _run_transfer(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        tokens = shlex.split(cmd[-1])
        remote = self._check_inside_root(Path(tokens[-1]))
        if tokens[1:-1] == [">"]:
            local = Path(kwargs["stdin"].name)
            if self.upload_hook is not None:
                return self.upload_hook(cmd, local, remote)
            remote.write_bytes(local.read_bytes())
        else:
            assert len(tokens) == 2, f"Unquoted remote path: {cmd[-1]!r}"
            local = Path(kwargs["stdout"].name)
            if self.download_hook is not None:
                return self.download_hook(cmd, remote, local)
            local.write_bytes(remote.read_bytes())
        return subprocess.CompletedProcess(cmd, 0, "", "")


@pytest.fixture
def owc_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[FakeOWC, Path, Path]:
    remote_root = tmp_path / "owc_remote"
    local_tmp = tmp_path / "local_tmp"
    local_tmp.mkdir()
    fake = FakeOWC(remote_root)
    monkeypatch.setattr(cleanup, "OWC_PATH", str(remote_root))
    monkeypatch.setattr(cleanup.subprocess, "run", fake.run)
    monkeypatch.setattr(tempfile, "tempdir", str(local_tmp))
    return fake, remote_root, local_tmp


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_owc_refuses_non_empty_sidecar_and_leaves_original_untouched(owc_env, suffix):
    fake, remote_root, local_tmp = owc_env
    db = remote_root / "archive.db"
    _make_db(db)
    sidecar = Path(f"{db}{suffix}")
    sidecar.write_bytes(b"pending uncommitted frames")
    original_bytes = db.read_bytes()

    stats = cleanup.cleanup_owc(dry_run=False)

    assert len(stats.errors) == 1
    assert stats.orphans_removed == 0
    assert stats.databases_processed == 0
    assert db.read_bytes() == original_bytes
    assert sidecar.read_bytes() == b"pending uncommitted frames"
    assert fake.transfers == []
    assert list(local_tmp.iterdir()) == []


def test_owc_allows_empty_wal_sidecar(owc_env):
    _, remote_root, local_tmp = owc_env
    db = remote_root / "archive.db"
    _make_db(db)
    db.chmod(0o640)
    Path(f"{db}-wal").write_bytes(b"")

    stats = cleanup.cleanup_owc(dry_run=False)

    assert db.stat().st_mode & 0o777 == 0o640  # Others keep the access they had.

    assert stats.errors == []
    assert stats.orphans_removed == 1
    assert stats.games_preserved == 1
    assert stats.databases_processed == 1
    assert _game_ids(db) == ["live"]
    assert list(local_tmp.iterdir()) == []


@pytest.mark.parametrize("dry_run", [True, False])
def test_owc_handles_a_closed_database_in_wal_mode(owc_env, dry_run):
    _, remote_root, local_tmp = owc_env
    db = remote_root / "archive.db"
    _make_db(db)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    for suffix in ("-wal", "-shm"):
        Path(f"{db}{suffix}").unlink(missing_ok=True)

    stats = cleanup.cleanup_owc(dry_run=dry_run)

    assert stats.errors == []
    assert (stats.orphans_found, stats.orphans_removed) == (1, 0 if dry_run else 1)
    # The main file alone holds the result.
    assert [path.name for path in remote_root.iterdir()] == ["archive.db"]
    assert _game_ids(db) == (["live", "orphan"] if dry_run else ["live"])
    assert list(local_tmp.iterdir()) == []


def test_owc_download_nonzero_exit_never_cleans_or_uploads(owc_env):
    fake, remote_root, local_tmp = owc_env
    db = remote_root / "archive.db"
    _make_db(db)
    original_bytes = db.read_bytes()

    def failing_download(cmd: list[str], remote: Path, local: Path) -> subprocess.CompletedProcess[str]:
        # Even if partial/full bytes landed locally, non-zero exit must abort.
        local.write_bytes(remote.read_bytes())
        return subprocess.CompletedProcess(cmd, 1, "", "connection reset")

    fake.download_hook = failing_download
    stats = cleanup.cleanup_owc(dry_run=False)

    assert len(stats.errors) == 1
    assert stats.orphans_removed == 0
    assert stats.databases_processed == 0
    assert db.read_bytes() == original_bytes
    # Only the download ran.
    assert len(fake.transfers) == 1
    assert list(local_tmp.iterdir()) == []


def test_owc_download_short_copy_never_cleans_or_uploads(owc_env, tmp_path: Path):
    fake, remote_root, local_tmp = owc_env
    db = remote_root / "archive.db"
    _make_db(db)
    # Add enough move data to force extra SQLite pages so the real remote DB is larger.
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO game_moves VALUES ('live', 2, ?)", ("x" * 16384,))
    original_bytes = db.read_bytes()

    smaller = tmp_path / "smaller.db"
    _make_db(smaller, with_orphan=True, with_live=False)
    smaller_bytes = smaller.read_bytes()
    assert len(smaller_bytes) < len(original_bytes)

    def short_download(cmd: list[str], remote: Path, local: Path) -> subprocess.CompletedProcess[str]:
        local.write_bytes(smaller_bytes)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    fake.download_hook = short_download
    stats = cleanup.cleanup_owc(dry_run=False)

    assert len(stats.errors) == 1
    assert stats.orphans_removed == 0
    assert stats.databases_processed == 0
    assert db.read_bytes() == original_bytes
    assert len(fake.transfers) == 1
    assert list(local_tmp.iterdir()) == []


def test_owc_uploads_to_temp_in_same_folder_and_cleans_on_upload_failure(owc_env):
    fake, remote_root, local_tmp = owc_env
    db = remote_root / "archive.db"
    _make_db(db)
    original_bytes = db.read_bytes()
    unrelated = remote_root / ".archive.db.other.tmp"
    unrelated.write_bytes(b"do not delete me")
    uploaded_targets: list[Path] = []

    def failing_upload(cmd: list[str], local: Path, remote: Path) -> subprocess.CompletedProcess[str]:
        uploaded_targets.append(remote)
        remote.write_bytes(b"truncated partial upload")
        return subprocess.CompletedProcess(cmd, 1, "", "disk full")

    fake.upload_hook = failing_upload
    stats = cleanup.cleanup_owc(dry_run=False)

    assert len(uploaded_targets) == 1
    assert uploaded_targets[0].parent == db.parent
    assert uploaded_targets[0] != db
    assert not uploaded_targets[0].exists()
    assert unrelated.read_bytes() == b"do not delete me"
    assert db.read_bytes() == original_bytes
    assert len(stats.errors) == 1
    assert stats.orphans_removed == 0
    assert stats.databases_processed == 0
    assert list(local_tmp.iterdir()) == []


def test_owc_short_upload_aborts_and_removes_only_own_temp_file(owc_env):
    fake, remote_root, local_tmp = owc_env
    db = remote_root / "archive.db"
    _make_db(db)
    original_bytes = db.read_bytes()
    uploaded_targets: list[Path] = []

    def short_upload(cmd: list[str], local: Path, remote: Path) -> subprocess.CompletedProcess[str]:
        uploaded_targets.append(remote)
        data = local.read_bytes()
        remote.write_bytes(data[: len(data) // 2])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    fake.upload_hook = short_upload
    stats = cleanup.cleanup_owc(dry_run=False)

    assert len(uploaded_targets) == 1
    assert uploaded_targets[0] != db
    assert not uploaded_targets[0].exists()
    assert db.read_bytes() == original_bytes
    assert len(stats.errors) == 1
    assert stats.orphans_removed == 0
    assert stats.databases_processed == 0
    assert list(local_tmp.iterdir()) == []


@pytest.mark.parametrize("change", ["content", "mtime", "wal", "journal"])
def test_owc_refuses_rename_if_original_changed_or_sidecar_appeared(owc_env, change):
    fake, remote_root, local_tmp = owc_env
    db = remote_root / "archive.db"
    _make_db(db)
    uploaded_targets: list[Path] = []

    def mutate_before_commit(script_args: list[str]) -> None:
        if change == "content":
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("INSERT INTO games VALUES ('new_game','hex8',2,1,'now','active',NULL,NULL)")
        elif change == "mtime":
            st = db.stat()
            os.utime(db, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        elif change == "wal":
            Path(f"{db}-wal").write_bytes(b"new wal data")
        elif change == "journal":
            Path(f"{db}-journal").write_bytes(b"new journal data")

    def track_upload(cmd: list[str], local: Path, remote: Path) -> subprocess.CompletedProcess[str]:
        uploaded_targets.append(remote)
        remote.write_bytes(local.read_bytes())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    fake.upload_hook = track_upload
    fake.commit_hook = mutate_before_commit

    stats = cleanup.cleanup_owc(dry_run=False)

    assert len(uploaded_targets) == 1
    assert uploaded_targets[0] != db
    assert not uploaded_targets[0].exists()
    assert len(stats.errors) == 1
    assert stats.orphans_removed == 0
    assert stats.databases_processed == 0
    if change == "content":
        assert "new_game" in _game_ids(db)
    assert "orphan" in _game_ids(db)
    assert list(local_tmp.iterdir()) == []


def test_owc_handles_spaces_and_shell_characters_safely(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    remote_root = tmp_path / "owc archive" / "dir; $HOME"
    local_tmp = tmp_path / "local_tmp"
    local_tmp.mkdir()
    fake = FakeOWC(remote_root)
    db = remote_root / "sub dir" / "game 'one'; $(bad) $USER.db"
    _make_db(db)

    monkeypatch.setattr(cleanup, "OWC_PATH", str(remote_root))
    monkeypatch.setattr(cleanup.subprocess, "run", fake.run)
    monkeypatch.setattr(tempfile, "tempdir", str(local_tmp))

    stats = cleanup.cleanup_owc(dry_run=False)

    assert stats.errors == []
    assert stats.orphans_found == 1
    assert stats.orphans_removed == 1
    assert stats.games_preserved == 1
    assert stats.databases_processed == 1
    assert _game_ids(db) == ["live"]
    # Verify no stray temp files left remotely or locally.
    assert sorted(p.name for p in db.parent.iterdir()) == [db.name]
    assert list(local_tmp.iterdir()) == []


def test_owc_dry_run_makes_no_remote_changes(owc_env):
    fake, remote_root, local_tmp = owc_env
    db = remote_root / "archive.db"
    _make_db(db)
    original_bytes = db.read_bytes()

    stats = cleanup.cleanup_owc(dry_run=True)

    assert stats.errors == []
    assert stats.orphans_found == 1
    assert stats.orphans_removed == 0
    assert stats.games_preserved == 1
    assert stats.databases_processed == 1
    assert db.read_bytes() == original_bytes
    # No upload and no rm/replace command ran.
    assert not any(command.startswith("cat >") for command in fake.transfers)
    assert not any(c[0] == "ssh" and ("rm " in c[-1] or "replace" in c[-1]) for c in fake.commands)
    assert list(local_tmp.iterdir()) == []


# ---------------------------------------------------------------------------
# Fake boto3 + S3 tests
# ---------------------------------------------------------------------------


class FakeClientError(Exception):
    pass


class FakeS3Client:
    """In-memory fake S3 client supporting both modern IfMatch and legacy fallback."""

    def __init__(
        self,
        objects: dict[str, dict[str, Any]],
        *,
        supports_if_match: bool = True,
        omit_listing_etag: bool = False,
    ) -> None:
        self.objects = objects
        self.supports_if_match = supports_if_match
        self.omit_listing_etag = omit_listing_etag
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.after_download_hook: Any = None
        self.upload_error: Exception | None = None
        self.short_download: bytes | None = None

        members = {"Bucket": object(), "Key": object(), "Body": object()}
        if supports_if_match:
            members["IfMatch"] = object()
        input_shape = types.SimpleNamespace(members=members)
        op_model = types.SimpleNamespace(input_shape=input_shape)
        service_model = types.SimpleNamespace(operation_model=lambda name: op_model)
        self.meta = types.SimpleNamespace(service_model=service_model)

    def list_objects_v2(self, Bucket: str, Prefix: str) -> dict[str, Any]:
        self.calls.append(("list_objects_v2", {"Bucket": Bucket, "Prefix": Prefix}))
        contents = []
        for key, obj in self.objects.items():
            if key.startswith(Prefix):
                entry: dict[str, Any] = {"Key": key, "Size": len(obj["body"])}
                if not self.omit_listing_etag:
                    entry["ETag"] = obj["etag"]
                contents.append(entry)
        return {"Contents": contents}

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        self.calls.append(("head_object", {"Bucket": Bucket, "Key": Key}))
        obj = self.objects[Key]
        return {"ETag": obj["etag"], "ContentLength": len(obj["body"])}

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
        self.calls.append(("download_file", {"Bucket": Bucket, "Key": Key}))
        data = self.short_download if self.short_download is not None else self.objects[Key]["body"]
        Path(Filename).write_bytes(data)
        if self.after_download_hook is not None:
            self.after_download_hook(self, Key)

    def put_object(self, Bucket: str, Key: str, Body: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("put_object", {"Bucket": Bucket, "Key": Key, **kwargs}))
        if not self.supports_if_match and "IfMatch" in kwargs:
            raise TypeError("IfMatch is not supported in this fake boto3")
        if self.upload_error is not None:
            raise self.upload_error
        if "IfMatch" in kwargs and kwargs["IfMatch"] != self.objects[Key]["etag"]:
            raise FakeClientError("PreconditionFailed: ETag mismatch")
        data = Body.read() if hasattr(Body, "read") else bytes(Body)
        self.objects[Key] = {"body": data, "etag": f'"updated-{len(data)}"'}
        return {"ETag": self.objects[Key]["etag"]}

    def upload_file(self, Filename: str, Bucket: str, Key: str, **kwargs: Any) -> None:
        self.calls.append(("upload_file", {"Bucket": Bucket, "Key": Key, **kwargs}))
        if self.upload_error is not None:
            raise self.upload_error
        data = Path(Filename).read_bytes()
        self.objects[Key] = {"body": data, "etag": f'"updated-{len(data)}"'}


def _install_fake_boto3(monkeypatch: pytest.MonkeyPatch, client: FakeS3Client) -> None:
    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.client = lambda service: client if service == "s3" else pytest.fail(f"Unexpected service: {service}")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)


@pytest.fixture
def s3_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, bytes]:
    local_tmp = tmp_path / "s3_local_tmp"
    local_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(local_tmp))
    seed = tmp_path / "seed.db"
    _make_db(seed)
    return local_tmp, seed.read_bytes()


def test_s3_if_match_uploads_when_etag_unchanged(s3_tmp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    local_tmp, db_bytes = s3_tmp
    key = f"{cleanup.S3_PREFIX}sample.db"
    client = FakeS3Client({key: {"body": db_bytes, "etag": '"etag-1"'}}, supports_if_match=True)
    _install_fake_boto3(monkeypatch, client)

    stats = cleanup.cleanup_s3(dry_run=False)

    assert stats.errors == []
    assert stats.orphans_found == 1
    assert stats.orphans_removed == 1
    assert stats.games_preserved == 1
    assert stats.databases_processed == 1
    put_calls = [args for name, args in client.calls if name == "put_object"]
    assert len(put_calls) == 1
    assert put_calls[0].get("IfMatch") == '"etag-1"'
    verify_path = tmp_path / "uploaded.db"
    verify_path.write_bytes(client.objects[key]["body"])
    assert _game_ids(verify_path) == ["live"]
    assert list(local_tmp.iterdir()) == []


def test_s3_if_match_refuses_upload_when_etag_changed(s3_tmp, monkeypatch: pytest.MonkeyPatch):
    local_tmp, db_bytes = s3_tmp
    key = f"{cleanup.S3_PREFIX}sample.db"
    newer_bytes = b"newer database written concurrently"
    client = FakeS3Client({key: {"body": db_bytes, "etag": '"etag-1"'}}, supports_if_match=True)

    def concurrent_write(s3: FakeS3Client, k: str) -> None:
        s3.objects[k] = {"body": newer_bytes, "etag": '"etag-2"'}

    client.after_download_hook = concurrent_write
    _install_fake_boto3(monkeypatch, client)

    stats = cleanup.cleanup_s3(dry_run=False)

    assert len(stats.errors) == 1
    assert stats.orphans_removed == 0
    assert stats.databases_processed == 0
    assert client.objects[key]["body"] == newer_bytes
    assert client.objects[key]["etag"] == '"etag-2"'
    assert list(local_tmp.iterdir()) == []


def test_s3_fallback_head_object_refuses_upload_when_etag_changed(s3_tmp, monkeypatch: pytest.MonkeyPatch):
    local_tmp, db_bytes = s3_tmp
    key = f"{cleanup.S3_PREFIX}sample.db"
    newer_bytes = b"newer database written concurrently"
    client = FakeS3Client({key: {"body": db_bytes, "etag": '"etag-1"'}}, supports_if_match=False)

    def concurrent_write(s3: FakeS3Client, k: str) -> None:
        s3.objects[k] = {"body": newer_bytes, "etag": '"etag-2"'}

    client.after_download_hook = concurrent_write
    _install_fake_boto3(monkeypatch, client)

    stats = cleanup.cleanup_s3(dry_run=False)

    assert len(stats.errors) == 1
    assert stats.orphans_removed == 0
    assert stats.databases_processed == 0
    assert client.objects[key]["body"] == newer_bytes
    assert not any(name in ("upload_file", "put_object") for name, _ in client.calls)
    assert any(name == "head_object" for name, _ in client.calls)
    assert list(local_tmp.iterdir()) == []


def test_s3_fallback_head_object_uploads_when_etag_unchanged(s3_tmp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    local_tmp, db_bytes = s3_tmp
    key = f"{cleanup.S3_PREFIX}sample.db"
    client = FakeS3Client(
        {key: {"body": db_bytes, "etag": '"etag-1"'}},
        supports_if_match=False,
        omit_listing_etag=True,
    )
    _install_fake_boto3(monkeypatch, client)

    stats = cleanup.cleanup_s3(dry_run=False)

    assert stats.errors == []
    assert stats.orphans_removed == 1
    assert stats.databases_processed == 1
    head_calls = [name for name, _ in client.calls if name == "head_object"]
    assert len(head_calls) >= 2  # once to get ETag, once just before upload
    verify_path = tmp_path / "uploaded_fallback.db"
    verify_path.write_bytes(client.objects[key]["body"])
    assert _game_ids(verify_path) == ["live"]
    assert list(local_tmp.iterdir()) == []


def test_s3_upload_error_does_not_count_removal_and_deletes_temp_file(s3_tmp, monkeypatch: pytest.MonkeyPatch):
    local_tmp, db_bytes = s3_tmp
    key = f"{cleanup.S3_PREFIX}sample.db"
    client = FakeS3Client({key: {"body": db_bytes, "etag": '"etag-1"'}}, supports_if_match=True)
    client.upload_error = FakeClientError("AccessDenied")
    _install_fake_boto3(monkeypatch, client)

    stats = cleanup.cleanup_s3(dry_run=False)

    assert len(stats.errors) == 1
    assert stats.orphans_removed == 0
    assert stats.databases_processed == 0
    assert client.objects[key]["body"] == db_bytes
    assert list(local_tmp.iterdir()) == []


def test_s3_short_download_refuses_cleanup_and_deletes_temp_file(s3_tmp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    local_tmp, _ = s3_tmp
    key = f"{cleanup.S3_PREFIX}sample.db"
    larger = tmp_path / "larger_s3.db"
    _make_db(larger)
    with closing(sqlite3.connect(larger)) as conn, conn:
        conn.execute("INSERT INTO game_moves VALUES ('live', 2, ?)", ("x" * 16384,))
    db_bytes = larger.read_bytes()
    smaller = tmp_path / "smaller_s3.db"
    _make_db(smaller, with_orphan=True, with_live=False)
    smaller_bytes = smaller.read_bytes()
    assert len(smaller_bytes) < len(db_bytes)
    client = FakeS3Client({key: {"body": db_bytes, "etag": '"etag-1"'}}, supports_if_match=True)
    client.short_download = smaller_bytes
    _install_fake_boto3(monkeypatch, client)

    stats = cleanup.cleanup_s3(dry_run=False)

    assert len(stats.errors) == 1
    assert stats.orphans_removed == 0
    assert stats.databases_processed == 0
    assert client.objects[key]["body"] == db_bytes
    assert not any(name in ("upload_file", "put_object") for name, _ in client.calls)
    assert list(local_tmp.iterdir()) == []


def test_s3_dry_run_makes_no_remote_changes(s3_tmp, monkeypatch: pytest.MonkeyPatch):
    local_tmp, db_bytes = s3_tmp
    key = f"{cleanup.S3_PREFIX}sample.db"
    client = FakeS3Client({key: {"body": db_bytes, "etag": '"etag-1"'}}, supports_if_match=True)
    _install_fake_boto3(monkeypatch, client)

    stats = cleanup.cleanup_s3(dry_run=True)

    assert stats.errors == []
    assert stats.orphans_found == 1
    assert stats.orphans_removed == 0
    assert stats.games_preserved == 1
    assert stats.databases_processed == 1
    assert client.objects[key]["body"] == db_bytes
    assert not any(name in ("upload_file", "put_object") for name, _ in client.calls)
    assert list(local_tmp.iterdir()) == []
