"""In-memory object stores for the distributed sample writer. No cloud SDK required."""

import gzip
import json
import sys
from datetime import UTC, datetime, timezone
from types import SimpleNamespace

import pytest

from app.training import cloud_storage


class Objects:
    """Keep only the last write for each key, just like a reader fetching a part."""

    def __init__(self):
        self.files = {}
        self.puts = []
        self.fail_after_write = False

    def put(self, key, data):
        self.files[key] = data
        self.puts.append((key, data))
        if self.fail_after_write:
            raise OSError("acknowledgement lost")

    def put_object(self, *, Bucket, Key, Body, ContentType, ContentEncoding):
        assert Bucket == "synthetic"
        assert ContentType == "application/x-ndjson"
        assert ContentEncoding == ("gzip" if Key.endswith(".gz") else "identity")
        self.put(Key, Body)

    def bucket(self, name):
        assert name == "synthetic"
        return self

    def blob(self, name):
        def upload(data, *, content_type):
            assert content_type == "application/x-ndjson"
            self.put(name, data)

        return SimpleNamespace(upload_from_string=upload)

    def rows(self):
        for key, payload in self.files.items():
            if key.endswith(".gz"):
                payload = gzip.decompress(payload)
            assert payload.endswith(b"\n")
            yield from (json.loads(line) for line in payload.splitlines())


@pytest.fixture(params=["s3", "gs"])
def store(request, monkeypatch):
    objects = Objects()
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda _: objects))
    cloud = SimpleNamespace(storage=SimpleNamespace(Client=lambda: objects))
    monkeypatch.setitem(sys.modules, "google.cloud", cloud)
    monkeypatch.setenv("WORKER_ID", "worker")
    clock = SimpleNamespace(now=lambda tz: datetime(2026, 12, 30, tzinfo=tz))
    monkeypatch.setattr(cloud_storage, "datetime", clock)

    def writer(**options):
        return cloud_storage.get_storage(f"{request.param}://synthetic/train/", **options)

    return objects, writer, request.param


@pytest.mark.parametrize("compress", [True, False])
def test_same_second_automatic_checkpoint_and_final_flushes_keep_every_row(store, compress):
    objects, writer, scheme = store
    storage = writer(buffer_size=2, partition_size=5, compress=compress)
    for i in range(7):
        storage.write_line(json.dumps({"row": i}))
        if i == 2:
            storage.flush()
    storage.close()
    storage.close()
    assert list(objects.rows()) == [{"row": i} for i in range(7)]
    stats = storage.get_stats()
    assert stats["backend"] == ("s3" if scheme == "s3" else "gcs")
    assert stats["total_samples"] == 7
    assert stats["total_bytes"] == sum(map(len, objects.files.values()))
    assert stats["uploaded_files"] == [f"{scheme}://synthetic/{key}" for key in objects.files]
    assert len(objects.files) == 4
    for key, partition in zip(objects.files, [0, 0, 0, 1], strict=True):
        assert key.startswith(f"train/worker/part_{partition:06d}_20261230_000000")
        assert key.endswith(".jsonl.gz" if compress else ".jsonl")


def test_same_worker_restart_in_the_same_second_keeps_both_batches(store):
    objects, writer, _ = store
    for i in range(2):
        storage = writer()
        sample = cloud_storage.TrainingSample("{}", 0.5, "hex8", f"synthetic-{i}", 2, 4)
        storage.write_training_sample(sample)
        storage.close()
    assert [row["game_id"] for row in objects.rows()] == ["synthetic-0", "synthetic-1"]


@pytest.mark.parametrize("explicit_retry", [True, False])
def test_uncertain_upload_retries_the_same_object_before_accepting_more_data(store, monkeypatch, explicit_retry):
    objects, writer, _ = store
    storage = writer(buffer_size=1, partition_size=1)
    objects.fail_after_write = True
    with pytest.raises(OSError, match="acknowledgement"):
        storage.write_line('{"row":0}')
    stats = storage.get_stats()
    assert stats["total_samples"] == stats["total_bytes"] == 0
    assert stats["uploaded_files"] == []
    objects.fail_after_write = False
    monkeypatch.setattr(cloud_storage.datetime, "now", lambda tz: datetime(2026, 12, 31, tzinfo=UTC))
    if explicit_retry:
        storage.flush()
    storage.write_line('{"row":1}')
    storage.close()
    assert objects.puts[0] == objects.puts[1]
    assert list(objects.rows()) == [{"row": 0}, {"row": 1}]
    assert storage.get_stats()["total_samples"] == 2
    assert list(objects.files)[1].startswith("train/worker/part_000001_")
    assert stats["uploaded_files"] == []  # Older snapshots stay unchanged.


def test_stats_count_only_partitions_with_successful_uploads(store):
    _, writer, _ = store
    storage = writer(partition_size=2)
    assert storage.get_stats()["partitions"] == 0
    storage.write_line("0")
    storage.write_line("1")
    assert storage.get_stats()["partitions"] == 1
    storage.write_line("2")
    assert storage.get_stats()["partitions"] == 1
    storage.close()
    assert storage.get_stats()["partitions"] == 2


def test_a_second_failed_attempt_cannot_mix_new_rows_into_the_pending_batch(store):
    objects, writer, _ = store
    storage = writer(buffer_size=1)
    objects.fail_after_write = True
    with pytest.raises(OSError):
        storage.write_line("1")
    with pytest.raises(OSError):
        storage.write_line("2")
    assert objects.puts[0] == objects.puts[1]
    assert list(objects.rows()) == [1]
    objects.fail_after_write = False
    storage.flush()
    storage.write_line("2")
    assert list(objects.rows()) == [1, 2]
    assert storage.get_stats()["total_samples"] == 2


@pytest.mark.parametrize("compress", [True, False])
def test_local_writer_still_appends_to_one_file(tmp_path, compress):
    path = tmp_path / "experimental.jsonl"
    for row in ["1", "2"]:
        with cloud_storage.get_storage(path.as_uri(), compress=compress) as storage:
            storage.write_line(row)
    payload = path.read_bytes()
    assert (gzip.decompress(payload) if compress else payload) == b"1\n2\n"
