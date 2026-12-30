"""Storage transfers tested entirely with temporary files and fake SDK clients."""

import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.storage import GCSStorage, LocalStorage, S3Storage


@pytest.fixture(params=["upload", "download", "s3", "gcs"])
def transfer(request, tmp_path, monkeypatch):
    """Run a file transfer, replacing only the operation that fills the file."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"replacement")
    destination = tmp_path / "models" / "file.txt"

    def run(write):
        if request.param in ("upload", "download"):

            def copy(src, dest):
                assert Path(src) == source
                write(Path(dest))

            monkeypatch.setattr(shutil, "copy2", copy)
            store = LocalStorage(tmp_path)
            if request.param == "upload":
                store.upload(source, "models/file.txt")
            else:
                store.download("source.txt", destination)
            return

        if request.param == "s3":

            def download(bucket, key, dest):
                assert (bucket, key) == ("synthetic", "test/key")
                write(Path(dest))

            store = object.__new__(S3Storage)
            store._s3 = SimpleNamespace(download_file=download)
        else:

            def blob(name):
                assert name == "test/key"
                return SimpleNamespace(download_to_filename=lambda path: write(Path(path)))

            store = object.__new__(GCSStorage)
            store._bucket = SimpleNamespace(blob=blob)
        store._bucket_name = "synthetic"
        store._prefix = "test"
        store.download("key", destination)

    return run, destination


@pytest.mark.parametrize("existing", [False, True])
def test_interruption_does_not_publish_partial_data(transfer, existing):
    run, dest = transfer
    if existing:
        dest.parent.mkdir()
        dest.write_bytes(b"original")

    def interrupt(path):
        path.write_bytes(b"incomplete")
        raise OSError("interrupted transfer")

    with pytest.raises(OSError, match="interrupted transfer"):
        run(interrupt)
    if existing:
        assert dest.read_bytes() == b"original"
    else:
        assert not dest.exists()
    assert list(dest.parent.iterdir()) == ([dest] if existing else [])


def test_successful_transfer_is_visible_only_when_complete(transfer):
    run, dest = transfer
    store = LocalStorage(dest.parent)
    dest.write_bytes(b"original")

    def write(path):
        path.write_bytes(b"first")
        assert dest.read_bytes() == b"original"
        assert store.list() == ["file.txt"]
        with path.open("ab") as out:
            out.write(b" second")

    run(write)
    assert dest.read_bytes() == b"first second"
    assert list(dest.parent.iterdir()) == [dest]


def test_publish_error_preserves_prior_contents(transfer, monkeypatch):
    run, dest = transfer
    dest.parent.mkdir()
    dest.write_bytes(b"original")

    def fail(*args):
        raise OSError("publish failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="publish failed"):
        run(lambda path: path.write_bytes(b"replacement"))
    assert dest.read_bytes() == b"original"
    assert list(dest.parent.iterdir()) == [dest]


def test_local_copy_keeps_directory_and_symlink_behavior(tmp_path):
    storage = LocalStorage(tmp_path)
    source = tmp_path / "source.txt"
    source.write_bytes(b"replacement")
    source.chmod(0o600)
    folder = tmp_path / "downloads"
    folder.mkdir()
    storage.download("source.txt", folder)
    copied = folder / source.name
    assert copied.read_bytes() == source.read_bytes()
    assert copied.stat().st_mode == source.stat().st_mode
    link = tmp_path / "link.txt"
    link.symlink_to(copied)
    source.write_bytes(b"second")
    storage.upload(source, "link.txt")
    assert link.is_symlink()
    assert copied.read_bytes() == b"second"


def test_local_alias_does_not_replace_the_source(tmp_path):
    storage = LocalStorage(tmp_path)
    original = tmp_path / "a"
    original.write_bytes(b"data")
    alias = tmp_path / "b"
    alias.hardlink_to(original)
    storage.upload(original, "b")
    storage.download("a", alias)
    assert original.samefile(alias)
    assert original.read_bytes() == b"data"
    with pytest.raises(FileNotFoundError):
        storage.upload(tmp_path / "missing", "missing")


def test_storage_prefix_matches_the_key_instead_of_a_nested_filename(tmp_path):
    storage = LocalStorage(tmp_path)
    for key in ["one/a.bin", "other/one-extra", "one/child/a.bin", "one/a[0].bin", "only/new"]:
        path = tmp_path / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"complete")
    assert storage.list("one/a") == ["one/a.bin", "one/a[0].bin"]
    assert storage.list("one/a[") == ["one/a[0].bin"]
    assert storage.list("on/") == []
    assert storage.list("on") == ["one/a.bin", "one/a[0].bin", "one/child/a.bin", "only/new"]


def test_noop_provider_cannot_claim_success_without_a_file(transfer):
    run, dest = transfer
    with pytest.raises(FileNotFoundError):
        run(lambda path: None)
    assert not dest.exists()


def test_listing_keeps_existing_hidden_payload_keys(tmp_path):
    storage = LocalStorage(tmp_path)
    target = tmp_path / ".atomic-backup" / "payload.txt"
    target.parent.mkdir()
    target.write_bytes(b"ordinary object")
    assert storage.list() == [".atomic-backup/payload.txt"]


@pytest.mark.parametrize("provider", ["s3", "gcs"])
@pytest.mark.parametrize("mode", [0o600, 0o664])
def test_cloud_client_download_keeps_file_permissions(tmp_path, monkeypatch, provider, mode):
    def write(path):
        Path(path).write_bytes(b"downloaded")
        Path(path).chmod(0o644)

    if provider == "s3":
        client = SimpleNamespace(download_file=lambda bucket, key, dest: write(dest))
        monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda _: client))
        store = S3Storage("synthetic")
    else:
        blob = SimpleNamespace(download_to_filename=write)
        bucket = SimpleNamespace(blob=lambda _: blob)
        client = SimpleNamespace(bucket=lambda _: bucket)
        cloud = SimpleNamespace(storage=SimpleNamespace(Client=lambda: client))
        monkeypatch.setitem(sys.modules, "google.cloud", cloud)
        store = GCSStorage("synthetic")

    dest = tmp_path / "private"
    dest.write_bytes(b"original")
    dest.chmod(mode)
    assert store.download_if_newer("key", dest)
    assert dest.read_bytes() == b"downloaded"
    assert dest.stat().st_mode & 0o777 == mode


@pytest.mark.parametrize("prefix", ["", "mod"])
def test_list_tolerates_transfer_finishing_between_directory_scans(tmp_path, monkeypatch, prefix):
    store = LocalStorage(tmp_path)
    folder = tmp_path / "models"
    folder.mkdir()
    staged = folder / ".ringrift-transfer-finishing"
    staged.mkdir()
    (folder / "finished").write_text("complete")
    scan = os.scandir

    def finish_then_scan(path):
        if not isinstance(path, int) and Path(path) == staged and staged.exists():
            staged.rmdir()
        return scan(path)

    monkeypatch.setattr(os, "scandir", finish_then_scan)
    assert store.list(prefix) == ["models/finished"]


def test_list_single_file_preserves_existing_key_spelling(tmp_path):
    store = LocalStorage(tmp_path)
    target = tmp_path / "one"
    target.write_text("complete")
    assert store.list(str(target)) == [str(target)]
    assert store.list("./one") == ["./one"]
