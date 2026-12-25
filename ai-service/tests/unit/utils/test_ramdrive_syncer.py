"""Real-file tests (confined below tmp_path) for RamdriveSyncer."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sqlite3
import tempfile
import threading
from contextlib import closing
from pathlib import Path

import pytest

from app.utils import ramdrive
from app.utils.ramdrive import _MARKER_NAME, RamdriveSyncer
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _guard_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def _create_games_db(
    db_path: Path,
    game_ids: list[str],
    *,
    wal_mode: bool = False,
) -> sqlite3.Connection | None:
    """Create a minimal games DB; returns open connection when wal_mode=True."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    if wal_mode:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS games ("
        "game_id TEXT PRIMARY KEY, "
        "payload TEXT NOT NULL)"
    )
    for gid in game_ids:
        conn.execute(
            "INSERT INTO games (game_id, payload) VALUES (?, ?)",
            (gid, f"moves-{gid}"),
        )
    conn.commit()
    if wal_mode:
        return conn
    conn.close()
    return None


def _read_game_rows(db_path: Path) -> dict[str, str]:
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT game_id, payload FROM games").fetchall()
        return {str(gid): str(payload) for gid, payload in rows}
    finally:
        conn.close()


def _read_ids(db_path: Path) -> list[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return [row[0] for row in conn.execute("SELECT game_id FROM games")]


def _write_gzip_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(data)


def _read_gzip_bytes(path: Path) -> bytes:
    with gzip.open(path, "rb") as f:
        return f.read()


def test_syncs_subfolders_preserving_relative_paths_and_skips_marker(
    tmp_path: Path,
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    (src / "data" / "games").mkdir(parents=True)

    jsonl_content = b'{"game_id": "g1"}\n{"game_id": "g2"}\n'
    (src / "data" / "games" / "games.jsonl").write_bytes(jsonl_content)
    _create_games_db(src / "data" / "games" / "games.db", ["db-1", "db-2"])

    syncer = RamdriveSyncer(
        source_dir=src,
        target_dir=dst,
        patterns=["*.db", "*.jsonl", "*.json", "*"],
    )
    assert syncer.sync_now() is True

    assert (dst / "data" / "games" / "games.jsonl").read_bytes() == jsonl_content
    assert _read_game_rows(dst / "data" / "games" / "games.db") == {
        "db-1": "moves-db-1",
        "db-2": "moves-db-2",
    }
    assert (src / _MARKER_NAME).exists()
    assert not (dst / _MARKER_NAME).exists()


def test_reboot_keeps_older_disk_files_and_writes_new_dated_files(
    tmp_path: Path,
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    dst.mkdir()

    old_jsonl = b'{"game_id": "old1"}\n{"game_id": "old2"}\n{"game_id": "old3"}\n'
    (dst / "games.jsonl").write_bytes(old_jsonl)
    _create_games_db(dst / "games.db", ["old-1", "old-2", "old-3"])

    # After reboot: RAM disk is fresh (no marker) with smaller same-name files.
    new_jsonl = b'{"game_id": "new1"}\n'
    (src / "games.jsonl").write_bytes(new_jsonl)
    _create_games_db(src / "games.db", ["new-1"])

    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.db", "*.jsonl"])
    assert syncer.sync_now() is True

    # Old disk files stay untouched and complete.
    assert (dst / "games.jsonl").read_bytes() == old_jsonl
    assert _read_game_rows(dst / "games.db") == {
        "old-1": "moves-old-1",
        "old-2": "moves-old-2",
        "old-3": "moves-old-3",
    }

    # New files got their own free names with matching endings.
    jsonl_files = sorted(p.name for p in dst.glob("*.jsonl"))
    db_files = sorted(p.name for p in dst.glob("*.db"))
    assert len(jsonl_files) == 2
    assert len(db_files) == 2
    new_jsonl_name = next(n for n in jsonl_files if n != "games.jsonl")
    new_db_name = next(n for n in db_files if n != "games.db")
    assert (dst / new_jsonl_name).read_bytes() == new_jsonl
    assert _read_game_rows(dst / new_db_name) == {"new-1": "moves-new-1"}

    # Later copies of those RAM files go to the same new names.
    extended_jsonl = new_jsonl + b'{"game_id": "new2"}\n'
    (src / "games.jsonl").write_bytes(extended_jsonl)
    conn = sqlite3.connect(str(src / "games.db"))
    conn.execute("INSERT INTO games (game_id, payload) VALUES ('new-2', 'moves-new-2')")
    conn.commit()
    conn.close()

    assert syncer.sync_now() is True
    assert sorted(p.name for p in dst.glob("*.jsonl")) == jsonl_files
    assert sorted(p.name for p in dst.glob("*.db")) == db_files
    assert (dst / new_jsonl_name).read_bytes() == extended_jsonl
    assert _read_game_rows(dst / new_db_name) == {
        "new-1": "moves-new-1",
        "new-2": "moves-new-2",
    }
    assert (dst / "games.jsonl").read_bytes() == old_jsonl
    assert _read_game_rows(dst / "games.db") == {
        "old-1": "moves-old-1",
        "old-2": "moves-old-2",
        "old-3": "moves-old-3",
    }


def test_restart_without_reboot_reuses_same_disk_name(tmp_path: Path) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()

    part1 = b'{"game_id": "g1"}\n'
    (src / "games.jsonl").write_bytes(part1)
    _create_games_db(src / "games.db", ["g1"])

    syncer1 = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.db", "*.jsonl"])
    assert syncer1.sync_now() is True

    # Program restarts (new RamdriveSyncer instance), marker on RAM disk survives.
    part2 = part1 + b'{"game_id": "g2"}\n'
    (src / "games.jsonl").write_bytes(part2)
    conn = sqlite3.connect(str(src / "games.db"))
    conn.execute("INSERT INTO games (game_id, payload) VALUES ('g2', 'moves-g2')")
    conn.commit()
    conn.close()

    syncer2 = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.db", "*.jsonl"])
    assert syncer2.sync_now() is True

    assert [p.name for p in dst.glob("*.jsonl")] == ["games.jsonl"]
    assert [p.name for p in dst.glob("*.db")] == ["games.db"]
    assert (dst / "games.jsonl").read_bytes() == part2
    assert _read_game_rows(dst / "games.db") == {
        "g1": "moves-g1",
        "g2": "moves-g2",
    }


def test_output_restarted_from_beginning_keeps_previous_and_allocates_new_name(
    tmp_path: Path,
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()

    # Large (> 64 KiB) JSONL so multi-block prefix comparison is exercised.
    prefix_block = (b'{"game_id": "pad", "data": "' + b"a" * 100 + b'"}\n') * 600
    original_jsonl = prefix_block + b'{"game_id": "orig_tail"}\n'
    (src / "games.jsonl").write_bytes(original_jsonl)
    _create_games_db(src / "games.db", ["orig-1", "orig-2"])

    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.db", "*.jsonl"])
    assert syncer.sync_now() is True

    # Rewrite JSONL with LONGER length and identical first 64 KiB block, but different tail.
    restarted_jsonl = (
        prefix_block
        + b'{"game_id": "DIFF_tail"}\n'
        + b'{"game_id": "extra_line_making_it_longer"}\n'
    )
    assert len(restarted_jsonl) > len(original_jsonl)
    (src / "games.jsonl").write_bytes(restarted_jsonl)

    # Recreate DB with MORE games, but missing orig-2.
    (src / "games.db").unlink()
    _create_games_db(src / "games.db", ["orig-1", "fresh-2", "fresh-3"])

    assert syncer.sync_now() is True

    # Originals on disk are untouched.
    assert (dst / "games.jsonl").read_bytes() == original_jsonl
    assert _read_game_rows(dst / "games.db") == {
        "orig-1": "moves-orig-1",
        "orig-2": "moves-orig-2",
    }

    jsonl_names = sorted(p.name for p in dst.glob("*.jsonl"))
    db_names = sorted(p.name for p in dst.glob("*.db"))
    assert len(jsonl_names) == 2
    assert len(db_names) == 2
    new_jsonl = next(n for n in jsonl_names if n != "games.jsonl")
    new_db = next(n for n in db_names if n != "games.db")
    assert (dst / new_jsonl).read_bytes() == restarted_jsonl
    assert _read_game_rows(dst / new_db) == {
        "orig-1": "moves-orig-1",
        "fresh-2": "moves-fresh-2",
        "fresh-3": "moves-fresh-3",
    }


def test_jsonl_gz_continuation_restart_and_corrupt_handling(tmp_path: Path) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()

    data1 = b'{"game_id": "gz1"}\n'
    _write_gzip_bytes(src / "games.jsonl.gz", data1)

    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.jsonl.gz"])
    assert syncer.sync_now() is True
    assert _read_gzip_bytes(dst / "games.jsonl.gz") == data1

    # Re-compressed continuation replaces owned disk file.
    data2 = data1 + b'{"game_id": "gz2"}\n'
    _write_gzip_bytes(src / "games.jsonl.gz", data2)
    assert syncer.sync_now() is True
    assert [p.name for p in dst.glob("*.jsonl.gz")] == ["games.jsonl.gz"]
    assert _read_gzip_bytes(dst / "games.jsonl.gz") == data2

    # Restarted output gets a free name preserving the .jsonl.gz ending.
    data3 = b'{"game_id": "gz3"}\n'
    _write_gzip_bytes(src / "games.jsonl.gz", data3)
    assert syncer.sync_now() is True
    gz_names = sorted(p.name for p in dst.glob("*.jsonl.gz"))
    assert len(gz_names) == 2
    new_gz = next(n for n in gz_names if n != "games.jsonl.gz")
    assert new_gz.endswith(".jsonl.gz")
    assert not new_gz.endswith(".jsonl.gz.gz")
    assert _read_gzip_bytes(dst / "games.jsonl.gz") == data2
    assert _read_gzip_bytes(dst / new_gz) == data3

    # Corrupt source .jsonl.gz does not overwrite the good disk copy.
    (src / "games.jsonl.gz").write_bytes(b"not-valid-gzip-data")
    assert syncer.sync_now() is True
    assert _read_gzip_bytes(dst / new_gz) == data3
    assert len(list(dst.glob("*.jsonl.gz"))) == 3


def test_wal_database_with_open_writer_copies_wal_games_and_detects_wal_updates(
    tmp_path: Path,
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()

    src_db = src / "games.db"
    writer = _create_games_db(src_db, ["g1"], wal_mode=True)
    assert writer is not None
    try:
        # Commit g2 without checkpointing: g2 exists only in games.db-wal.
        writer.execute("INSERT INTO games (game_id, payload) VALUES ('g2', 'moves-g2')")
        writer.commit()

        wal_file = Path(f"{src_db}-wal")
        assert wal_file.exists() and wal_file.stat().st_size > 0
        # Confirm g2 is NOT in the main .db file yet (exists only in -wal).
        raw_conn = sqlite3.connect(f"{src_db.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        try:
            try:
                raw_ids = {r[0] for r in raw_conn.execute("SELECT game_id FROM games").fetchall()}
            except sqlite3.OperationalError:
                raw_ids = set()
            assert "g2" not in raw_ids
        finally:
            raw_conn.close()

        syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.db", "*"])
        assert syncer.sync_now() is True

        assert _read_game_rows(dst / "games.db") == {
            "g1": "moves-g1",
            "g2": "moves-g2",
        }
        # Sidecar files must never be copied themselves.
        dst_names = {p.name for p in dst.iterdir()}
        assert "games.db" in dst_names
        assert not any(n.endswith(("-wal", "-shm", "-journal")) for n in dst_names)

        # Unchanged DB + WAL -> skipped (nothing written).
        before_stat = (dst / "games.db").stat()
        assert syncer.sync_now() is True
        after_stat = (dst / "games.db").stat()
        assert (after_stat.st_ino, after_stat.st_mtime_ns) == (
            before_stat.st_ino,
            before_stat.st_mtime_ns,
        )

        # Commit g3 into -wal only while main .db stays uncheckpointed.
        db_stat_before = src_db.stat()
        writer.execute("INSERT INTO games (game_id, payload) VALUES ('g3', 'moves-g3')")
        writer.commit()
        assert src_db.stat().st_size == db_stat_before.st_size

        assert syncer.sync_now() is True
        assert _read_game_rows(dst / "games.db") == {
            "g1": "moves-g1",
            "g2": "moves-g2",
            "g3": "moves-g3",
        }
    finally:
        writer.close()


def test_broken_database_leaves_disk_untouched_copies_good_and_returns_false(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    dst.mkdir()

    # Pre-existing good DB on disk for bad.db.
    _create_games_db(dst / "bad.db", ["keep-me"])
    (src / "bad.db").write_bytes(b"this is definitely not a sqlite database")
    _create_games_db(src / "good.db", ["ok-1", "ok-2"])

    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.db"])
    with caplog.at_level("ERROR"):
        result = syncer.sync_now()

    assert result is False
    assert _read_game_rows(dst / "bad.db") == {"keep-me": "moves-keep-me"}
    assert _read_game_rows(dst / "good.db") == {
        "ok-1": "moves-ok-1",
        "ok-2": "moves-ok-2",
    }
    assert any("bad.db" in rec.message for rec in caplog.records)
    # No leftover temporary files.
    assert not any(p.name.endswith(".part") for p in dst.iterdir())


def test_unwritable_target_returns_false_without_stopping_writable_siblings(
    tmp_path: Path,
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    (src / "locked").mkdir(parents=True)
    (src / "open").mkdir(parents=True)
    (src / "locked" / "games.jsonl").write_bytes(b'{"game_id": "l1"}\n')
    (src / "open" / "games.jsonl").write_bytes(b'{"game_id": "o1"}\n')

    # Target path blocked by a regular file at dst/locked (works even under root).
    dst.mkdir()
    (dst / "locked").write_bytes(b"not-a-directory")

    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.jsonl"])
    assert syncer.sync_now() is False
    assert (dst / "open" / "games.jsonl").read_bytes() == b'{"game_id": "o1"}\n'
    assert (dst / "locked").read_bytes() == b"not-a-directory"

    # Also test top-level target_dir blocked by a regular file.
    blocked_target = tmp_path / "blocked_target"
    blocked_target.write_bytes(b"file-not-dir")
    syncer2 = RamdriveSyncer(source_dir=src, target_dir=blocked_target, patterns=["*.jsonl"])
    assert syncer2.sync_now() is False
    assert syncer2.stats["error_count"] == 1


def test_stop_between_writing_and_replace_leaves_real_file_intact_and_keeps_same_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    dst.mkdir()

    old_disk = b'{"game_id": "old"}\n'
    (dst / "games.jsonl").write_bytes(old_disk)
    new_ram = b'{"game_id": "fresh"}\n'
    (src / "games.jsonl").write_bytes(new_ram)

    guarded_replace = os.replace
    seen_data_replace: list[tuple[Path, Path]] = []

    def fail_on_data_replace(src_p: str | os.PathLike[str], dst_p: str | os.PathLike[str]) -> None:
        s = Path(src_p)
        d = Path(dst_p)
        if d.name != _MARKER_NAME:
            seen_data_replace.append((s, d))
            # Temp file must be in target folder, fully written, and not end in a data suffix.
            assert s.parent == d.parent
            assert not s.name.endswith((".db", ".jsonl", ".json", ".npz", ".pt"))
            assert s.read_bytes() == new_ram
            # Marker must already be written BEFORE the first copy to the new name!
            marker_data = json.loads((src / _MARKER_NAME).read_text(encoding="utf-8"))
            target_key = str(Path(os.path.realpath(dst)))
            assert marker_data["targets"][target_key]["games.jsonl"] == d.name
            raise OSError("simulated stop before os.replace")
        guarded_replace(src_p, dst_p)

    monkeypatch.setattr(os, "replace", fail_on_data_replace)

    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.jsonl"])
    assert syncer.sync_now() is False
    assert len(seen_data_replace) == 1
    chosen_name = seen_data_replace[0][1].name
    assert chosen_name != "games.jsonl"
    assert chosen_name.endswith(".jsonl")
    # Real disk file is untouched, no half-written target, temp cleaned up.
    assert (dst / "games.jsonl").read_bytes() == old_disk
    assert not (dst / chosen_name).exists()
    assert not any(p.name.endswith(".part") for p in dst.iterdir())

    # After recovery, next sync uses the exact same chosen_name (no second name).
    monkeypatch.setattr(os, "replace", guarded_replace)
    assert syncer.sync_now() is True
    assert sorted(p.name for p in dst.glob("*.jsonl")) == sorted(["games.jsonl", chosen_name])
    assert (dst / "games.jsonl").read_bytes() == old_disk
    assert (dst / chosen_name).read_bytes() == new_ram


def test_nothing_changed_writes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()

    (src / "games.jsonl").write_bytes(b'{"game_id": "g1"}\n')
    (src / "meta.json").write_bytes(b'{"step": 1}')

    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.jsonl", "*.json"])
    assert syncer.sync_now() is True

    before_jsonl = (dst / "games.jsonl").stat()
    before_json = (dst / "meta.json").stat()

    real_mkstemp = tempfile.mkstemp
    mkstemp_calls: list[str] = []

    def spy_mkstemp(*args, **kwargs):
        mkstemp_calls.append(str(kwargs.get("dir", "")))
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkstemp", spy_mkstemp)

    assert syncer.sync_now() is True
    assert mkstemp_calls == []
    after_jsonl = (dst / "games.jsonl").stat()
    after_json = (dst / "meta.json").stat()
    assert (after_jsonl.st_ino, after_jsonl.st_mtime_ns) == (
        before_jsonl.st_ino,
        before_jsonl.st_mtime_ns,
    )
    assert (after_json.st_ino, after_json.st_mtime_ns) == (
        before_json.st_ino,
        before_json.st_mtime_ns,
    )


def test_symlinks_in_source_are_ignored_and_target_escape_is_refused(
    tmp_path: Path,
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    outside = tmp_path / "outside"
    src.mkdir()
    dst.mkdir()
    outside.mkdir()

    secret = outside / "secret.jsonl"
    secret.write_bytes(b'{"game_id": "secret"}\n')
    (src / "link_file.jsonl").symlink_to(secret)
    (src / "link_dir").symlink_to(outside)
    (src / "real.jsonl").write_bytes(b'{"game_id": "real"}\n')

    # Target symlink pointing outside dst.
    (src / "escape").mkdir()
    (src / "escape" / "games.jsonl").write_bytes(b'{"game_id": "esc"}\n')
    (dst / "escape").symlink_to(outside)

    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.jsonl"])
    assert syncer.sync_now() is False

    # Real file copied; symlinks in source not followed; nothing written to outside.
    assert (dst / "real.jsonl").read_bytes() == b'{"game_id": "real"}\n'
    assert not (dst / "link_file.jsonl").exists()
    assert not (dst / "link_dir").exists()
    assert not (outside / "games.jsonl").exists()
    assert secret.read_bytes() == b'{"game_id": "secret"}\n'


@pytest.fixture
def linked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    """A RAM disk with a database in games/deep, a real disk, and a storage drive."""
    ram, disk, drive = (tmp_path / name for name in ("ram", "disk", "drive"))
    for folder in (ram / "games" / "deep", disk, drive / "stored"):
        folder.mkdir(parents=True)
    _make_games(ram / "games" / "deep" / "x.db", 1)
    monkeypatch.setenv("OWC_BASE_PATH", str(drive))
    return ram, disk, drive


def _make_games(path: Path, count: int) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS games (game_id INTEGER PRIMARY KEY)")
        conn.executemany("INSERT OR IGNORE INTO games VALUES (?)", [(number,) for number in range(count)])
        conn.commit()


def _count_games(path: Path) -> int:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]


def test_linked_folder_on_the_storage_drive_is_used(linked: tuple[Path, Path, Path]) -> None:
    ram, disk, drive = linked
    (disk / "games").symlink_to(drive / "stored")
    syncer = RamdriveSyncer(source_dir=ram, target_dir=disk, patterns=["*.db"])
    assert syncer.sync_now() is True
    copy = drive / "stored" / "deep" / "x.db"
    assert _count_games(copy) == 1

    _make_games(ram / "games" / "deep" / "x.db", 3)
    assert syncer.sync_now() is True
    assert _count_games(copy) == 3
    assert [path.name for path in copy.parent.glob("*.db")] == ["x.db"]
    assert (disk / "games").is_symlink()


def test_file_that_is_on_the_storage_drive_already_stays(linked: tuple[Path, Path, Path]) -> None:
    ram, disk, drive = linked
    (disk / "games").symlink_to(drive / "stored")
    (drive / "stored" / "deep").mkdir()
    _make_games(drive / "stored" / "deep" / "x.db", 5)
    assert RamdriveSyncer(source_dir=ram, target_dir=disk, patterns=["*.db"]).sync_now() is True
    assert sorted(map(_count_games, (drive / "stored" / "deep").glob("*.db"))) == [1, 5]


@pytest.mark.parametrize("place", ["outside", "ram", "ram/games", "drive/missing", "drive/out"])
def test_other_linked_folders_are_refused(linked: tuple[Path, Path, Path], tmp_path: Path, place: str) -> None:
    ram, disk, drive = linked
    (tmp_path / "outside").mkdir()
    (drive / "out").symlink_to(tmp_path / "outside")
    (disk / "games").symlink_to(tmp_path / place)
    assert RamdriveSyncer(source_dir=ram, target_dir=disk, patterns=["*.db"]).sync_now() is False
    assert [path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.db")] == ["ram/games/deep/x.db"]
    assert not (drive / "missing").exists()


def test_a_link_that_leads_somewhere_else_now_replaces_nothing_there(linked: tuple[Path, Path, Path]) -> None:
    ram, disk, drive = linked
    link = disk / "games"
    link.symlink_to(drive / "stored")
    (ram / "games" / "result.json").write_text("first")
    syncer = RamdriveSyncer(source_dir=ram, target_dir=disk, patterns=["*.json"])
    assert syncer.sync_now() is True

    (drive / "other").mkdir()
    (drive / "other" / "result.json").write_text("not ours")
    link.unlink()
    link.symlink_to(drive / "other")
    (ram / "games" / "result.json").write_text("second")
    assert syncer.sync_now() is True
    assert (drive / "stored" / "result.json").read_text() == "first"
    assert sorted(path.read_text() for path in (drive / "other").iterdir()) == ["not ours", "second"]


@pytest.mark.parametrize("name", ["x.json", "x.jsonl", "x.db"])
def test_two_links_to_one_folder_keep_both_files(linked: tuple[Path, Path, Path], name: str) -> None:
    ram, disk, drive = linked
    for number, folder in enumerate(("a", "b"), start=1):
        (ram / folder).mkdir()
        (disk / folder).symlink_to(drive / "stored")
        if name.endswith(".db"):
            _make_games(ram / folder / name, number)
        else:
            (ram / folder / name).write_text(f'{{"game_id": "{folder}"}}\n')
    syncer = RamdriveSyncer(source_dir=ram, target_dir=disk, patterns=[f"[ab]/{name}"])
    kept = []
    for _ in range(3):
        for folder in ("a", "b"):
            os.utime(ram / folder / name)  # Or an unchanged file would be skipped
        assert syncer.sync_now() is True
        kept.append({path.name: path.read_bytes() for path in (drive / "stored").iterdir()})
    assert len(set(kept[0].values())) == 2
    assert kept[0] == kept[1] == kept[2]


def test_ram_disk_further_down_in_a_linked_folder_is_refused(linked: tuple[Path, Path, Path]) -> None:
    _, disk, drive = linked
    ram = drive / "stored" / "ram"
    (ram / "games" / "ram" / "new").mkdir(parents=True)
    _make_games(ram / "games" / "ram" / "new" / "x.db", 1)
    (disk / "games").symlink_to(drive / "stored")
    assert RamdriveSyncer(source_dir=ram, target_dir=disk, patterns=["*.db"]).sync_now() is False
    assert not (ram / "new").exists()


def test_ram_disk_on_the_storage_drive_is_refused(
    linked: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ram, disk, _ = linked
    monkeypatch.setenv("OWC_BASE_PATH", str(tmp_path))
    (disk / "games").symlink_to(ram)
    assert RamdriveSyncer(source_dir=ram, target_dir=disk, patterns=["*.db"]).sync_now() is False
    assert _count_games(ram / "games" / "deep" / "x.db") == 1


def test_unreadable_marker_treats_disk_files_as_not_written_by_us(
    tmp_path: Path,
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    dst.mkdir()

    (dst / "games.jsonl").write_bytes(b'{"game_id": "old"}\n')
    (src / "games.jsonl").write_bytes(b'{"game_id": "old"}\n{"game_id": "new"}\n')
    (src / _MARKER_NAME).write_bytes(b"{not valid json")

    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.jsonl"])
    assert syncer.sync_now() is True

    # Even though src starts with old, unreadable marker means disk file is untouched.
    assert (dst / "games.jsonl").read_bytes() == b'{"game_id": "old"}\n'
    names = sorted(p.name for p in dst.glob("*.jsonl"))
    assert len(names) == 2
    new_name = next(n for n in names if n != "games.jsonl")
    assert (dst / new_name).read_bytes() == b'{"game_id": "old"}\n{"game_id": "new"}\n'


def test_older_state_files_stay_and_own_copies_are_replaced(tmp_path: Path) -> None:
    """After a restart the RAM disk may hold a small new export under an old file's name."""
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    names = ("state.json", "weights.pt", "training/batch.npz", "quarantine/meta.json")
    for name in names:
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        (dst / name).write_bytes(b"old and long")

    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.json", "*.pt", "*.npz"])
    for content in (b"new 1", b"new", b"other"):
        for name in names:
            (src / name).write_bytes(content)
        assert syncer.sync_now() is True
        for name in names:
            found = {p.read_bytes() for p in (dst / name).parent.glob(f"*{Path(name).suffix}")}
            assert found == {b"old and long", content}


def test_database_whose_rows_change_and_grow_keeps_one_copy(tmp_path: Path) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.db"])
    with closing(sqlite3.connect(src / "a.db", isolation_level=None)) as conn:
        conn.execute("CREATE TABLE work (name TEXT PRIMARY KEY, state TEXT)")
        conn.execute("CREATE TABLE numbered (id INTEGER PRIMARY KEY AUTOINCREMENT)")  # Adds sqlite_sequence
        conn.execute("CREATE TABLE orphaned_games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO orphaned_games VALUES ('old finding')")
        for number in range(4):
            conn.execute("UPDATE work SET state = ?", (f"state {number}",))
            conn.execute("INSERT INTO work VALUES (?, 'new')", (f"work {number}",))
            conn.execute("INSERT INTO numbered DEFAULT VALUES")
            assert syncer.sync_now() is True
            conn.execute("DELETE FROM orphaned_games")

    assert [p.name for p in dst.iterdir()] == ["a.db"]


def test_database_in_use_on_disk_is_not_replaced(tmp_path: Path) -> None:
    """A new database next to the -wal file of the old one would be damaged."""
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    _create_games_db(src / "games.db", ["g1"])
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.db"])
    assert syncer.sync_now() is True

    reader = _create_games_db(dst / "games.db", [], wal_mode=True)
    assert reader is not None and (dst / "games.db-wal").exists()
    try:
        _create_games_db(src / "games.db", ["g2"])
        assert syncer.sync_now() is True
        assert set(_read_game_rows(dst / "games.db")) == {"g1"}
        other = next(p for p in dst.glob("*.db") if p.name != "games.db")
        assert set(_read_game_rows(other)) == {"g1", "g2"}
    finally:
        reader.close()


def test_left_over_wal_file_keeps_its_name(tmp_path: Path) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    dst.mkdir()
    (dst / "games.db-wal").write_bytes(b"newest games of a lost database")
    _create_games_db(src / "games.db", ["g1"])

    assert RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.db"]).sync_now() is True

    assert not (dst / "games.db").exists()
    assert (dst / "games.db-wal").read_bytes() == b"newest games of a lost database"
    assert len(list(dst.glob("games.*.db"))) == 1


def test_closed_wal_database_is_copied(tmp_path: Path) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    writer = _create_games_db(src / "games.db", ["g1"], wal_mode=True)
    assert writer is not None
    writer.close()

    assert RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.db"]).sync_now() is True
    assert set(_read_game_rows(dst / "games.db")) == {"g1"}


def test_two_ram_folders_share_a_target(tmp_path: Path) -> None:
    dst = tmp_path / "disk"
    syncers = []
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "games.jsonl").write_text(f"{name}1\n")
        syncers.append(RamdriveSyncer(source_dir=tmp_path / name, target_dir=dst))
    for syncer in syncers:
        assert syncer.sync_now() is True
    for name in ("a", "b", "c"):
        (tmp_path / name / "games.jsonl").write_text(f"{name}1\n{name}2\n")
    for syncer in syncers:
        assert syncer.sync_now() is True

    assert sorted(p.read_text() for p in dst.iterdir()) == ["a1\na2\n", "b1\nb2\n", "c1\nc2\n"]


def test_a_name_taken_meanwhile_is_not_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    (src / "games.jsonl").write_text("ours\n")
    real_copymode = shutil.copymode

    def other_program_is_faster(*args, **kwargs) -> None:
        real_copymode(*args, **kwargs)
        (dst / "games.jsonl").write_text("theirs\n")

    monkeypatch.setattr(shutil, "copymode", other_program_is_faster)
    assert RamdriveSyncer(source_dir=src, target_dir=dst).sync_now() is True

    assert (dst / "games.jsonl").read_text() == "theirs\n"
    assert sorted(p.read_text() for p in dst.iterdir()) == ["ours\n", "theirs\n"]


def test_copies_keep_the_permissions_and_reach_the_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    (src / "games.jsonl").write_text("g1\n")
    _create_games_db(src / "games.db", ["g1"])
    for path in src.iterdir():
        path.chmod(0o644)
    events: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (events.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace", lambda a, b: (events.append(Path(b).name), real_replace(a, b))[1])

    assert RamdriveSyncer(source_dir=src, target_dir=dst).sync_now() is True

    assert events.index("fsync") < events.index("games.jsonl")
    assert {p.name: p.stat().st_mode & 0o777 for p in dst.iterdir()} == {"games.jsonl": 0o644, "games.db": 0o644}


def test_growing_gz_file_keeps_one_copy(tmp_path: Path) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    whole = gzip.compress(b"".join(b'{"game_id": "%d"}\n' % n for n in range(500)))
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.jsonl.gz"])
    for size in (len(whole) // 3, len(whole) // 2, len(whole)):
        (src / "games.jsonl.gz").write_bytes(whole[:size])
        assert syncer.sync_now() is True

    assert [p.name for p in dst.iterdir()] == ["games.jsonl.gz"]
    assert (dst / "games.jsonl.gz").read_bytes() == whole


def test_two_programs_with_one_ram_folder_do_not_undo_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B must wait while A is between its check of the disk copy and the replacement."""
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    (src / "games.jsonl").write_text("g1\n")
    first, second = (RamdriveSyncer(source_dir=src, target_dir=dst) for _ in range(2))
    assert first.sync_now() is True
    (src / "games.jsonl").write_text("g1\ng2\n")

    real_check = ramdrive._file_continues
    waiting: list[threading.Thread] = []

    def check_while_another_syncs(*args) -> bool:
        result = real_check(*args)
        if not waiting:
            (src / "games.jsonl").write_text("g1\ng2\ng3\n")
            waiting.append(threading.Thread(target=second.sync_now))
            waiting[0].start()
            waiting[0].join(timeout=0.2)
            assert waiting[0].is_alive()
        return result

    monkeypatch.setattr(ramdrive, "_file_continues", check_while_another_syncs)
    assert first.sync_now() is True
    waiting[0].join(timeout=10)

    assert [(p.name, p.read_text()) for p in dst.iterdir()] == [("games.jsonl", "g1\ng2\ng3\n")]


def test_a_lock_that_is_never_released_ends_the_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fcntl = pytest.importorskip("fcntl")
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    (src / "games.jsonl").write_text("g1\n")
    monkeypatch.setattr(ramdrive, "_LOCK_TIMEOUT", 0.2)
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst)

    with open(src / ramdrive._LOCK_NAME, "ab") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert syncer.sync_now() is False
    assert list(dst.iterdir()) == []

    assert syncer.sync_now() is True


def test_a_worker_forked_meanwhile_does_not_keep_the_lock(tmp_path: Path) -> None:
    fcntl = pytest.importorskip("fcntl")
    lock_path = tmp_path / "lock"
    with ramdrive._locked(lock_path) as fd:
        copy_in_worker = os.dup(fd)  # Shares the lock, as the copy in a forked process does
    try:
        with open(lock_path, "ab") as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(copy_in_worker)


@pytest.mark.parametrize("kind", ["link", "pipe"])
def test_prepared_lock_file_is_refused(tmp_path: Path, kind: str) -> None:
    src = tmp_path / "ram"
    src.mkdir()
    (src / "games.jsonl").write_text("g1\n")
    if kind == "link":
        (src / ramdrive._LOCK_NAME).symlink_to(tmp_path / "elsewhere")
    else:
        os.mkfifo(src / ramdrive._LOCK_NAME)

    assert RamdriveSyncer(source_dir=src, target_dir=tmp_path / "disk").sync_now() is False
    assert not (tmp_path / "elsewhere").exists()


def test_disk_copy_changed_during_the_check_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    (src / "games.jsonl").write_text("g1\n")
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst)
    assert syncer.sync_now() is True
    (src / "games.jsonl").write_text("g1\ng2\n")

    real_check = ramdrive._file_continues

    def check_then_other_program_writes(*args) -> bool:
        result = real_check(*args)
        with open(dst / "games.jsonl", "a") as f:
            f.write("added on disk\n")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(ramdrive, "_file_continues", check_then_other_program_writes)
        assert syncer.sync_now() is False
    assert [p.read_text() for p in dst.iterdir()] == ["g1\nadded on disk\n"]

    assert syncer.sync_now() is True
    assert sorted(p.read_text() for p in dst.iterdir()) == ["g1\nadded on disk\n", "g1\ng2\n"]


def test_a_shortened_disk_copy_is_copied_again(tmp_path: Path) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    (src / "games.jsonl").write_text("g1\ng2\n")
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst)
    assert syncer.sync_now() is True
    (dst / "games.jsonl").write_text("g1\n")

    assert syncer.sync_now() is True
    assert [p.read_text() for p in dst.iterdir()] == ["g1\ng2\n"]


@pytest.mark.parametrize("fails", ["marker", "nothing"])
def test_data_written_into_a_reserved_file_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    (src / "state.json").write_text("ours")
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst, patterns=["*.json"])
    real_save = syncer._save_target_map

    def other_program_writes_first(*args) -> None:
        if not (dst / "state.json").stat().st_size:
            (dst / "state.json").write_text("theirs")
            if fails == "marker":
                raise OSError("disk full")
        real_save(*args)

    monkeypatch.setattr(syncer, "_save_target_map", other_program_writes_first)
    assert syncer.sync_now() is False
    assert [p.read_text() for p in dst.iterdir()] == ["theirs"]

    assert syncer.sync_now() is True
    assert sorted(p.read_text() for p in dst.iterdir()) == ["ours", "theirs"]


RECORD_CASES = {
    "results made again with fewer rows": (
        "CREATE TABLE match_history (id INTEGER PRIMARY KEY, timestamp REAL)",
        "INSERT INTO match_history VALUES (1, 1.0), (2, 2.0)",
        "DELETE FROM match_history WHERE id = 2",
    ),
    "results made again with the same numbers": (
        "CREATE TABLE match_history (id INTEGER PRIMARY KEY, timestamp REAL)",
        "INSERT INTO match_history VALUES (1, 1.0)",
        "UPDATE match_history SET timestamp = 9.0",
    ),
    "table gone": (
        "CREATE TABLE gauntlet_matches (match_id TEXT PRIMARY KEY)",
        "INSERT INTO gauntlet_matches VALUES ('m')",
        "DROP TABLE gauntlet_matches",
    ),
    "table without a key": (
        "CREATE TABLE ab_test_games (played_at REAL)",
        "INSERT INTO ab_test_games VALUES (1.0), (2.0)",
        "DELETE FROM ab_test_games WHERE played_at = 2.0",
    ),
    "same game id, other game": (
        "CREATE TABLE games (game_id TEXT PRIMARY KEY, created_at TEXT)",
        "INSERT INTO games VALUES ('seed-1', 'monday')",
        "UPDATE games SET created_at = 'tuesday'",
    ),
    "fewer moves": (
        "CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_json TEXT, "
        "PRIMARY KEY (game_id, move_number))",
        "INSERT INTO game_moves VALUES ('g', 0, 'a'), ('g', 1, 'b')",
        "DELETE FROM game_moves WHERE move_number = 1",
    ),
    "other moves": (
        "CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_json TEXT, "
        "PRIMARY KEY (game_id, move_number))",
        "INSERT INTO game_moves VALUES ('g', 0, 'a')",
        "UPDATE game_moves SET move_json = 'c'",
    ),
    "moves table made again without its rows": (
        "CREATE TABLE moves (id INTEGER PRIMARY KEY, game_id TEXT)",
        "INSERT INTO moves VALUES (1, 'g')",
        "DELETE FROM moves",
    ),
    "table that nobody has listed": (
        "CREATE TABLE playouts (id INTEGER PRIMARY KEY, line TEXT)",
        "INSERT INTO playouts VALUES (1, 'a'), (2, 'b')",
        "DELETE FROM playouts WHERE id = 1",
    ),
    "same number of other rows, table that nobody has listed": (
        "CREATE TABLE playouts (name TEXT PRIMARY KEY)",
        "INSERT INTO playouts VALUES ('a'), ('b')",
        "UPDATE playouts SET name = 'c' WHERE name = 'a'",
    ),
    "same row numbers, other rows, table that nobody has listed": (
        "CREATE TABLE playouts (id INTEGER PRIMARY KEY, line TEXT)",
        "INSERT INTO playouts VALUES (1, 'a'), (2, 'b')",
        "UPDATE playouts SET line = 'c' WHERE id = 1",
    ),
    "table that nobody has listed, without a column": (
        "CREATE TABLE playouts (id INTEGER PRIMARY KEY, line TEXT)",
        "INSERT INTO playouts VALUES (1, 'a')",
        "ALTER TABLE playouts DROP COLUMN line",
    ),
    "same number, other game": (
        "CREATE TABLE moves (id INTEGER PRIMARY KEY, game_id TEXT)",
        "INSERT INTO moves VALUES (1, 'g')",
        "UPDATE moves SET game_id = 'h'",
    ),
    "moves inside the game emptied": (
        "CREATE TABLE games (game_id TEXT PRIMARY KEY, moves_json TEXT)",
        "INSERT INTO games VALUES ('g', '[1, 2]')",
        "UPDATE games SET moves_json = NULL",
    ),
    "same game id, other moves in metadata_json": (
        "CREATE TABLE games (game_id TEXT PRIMARY KEY, created_at TEXT, metadata_json TEXT)",
        "INSERT INTO games VALUES ('games_1', '', '{\"moves\": [1]}')",
        "UPDATE games SET metadata_json = '{\"moves\": [2]}'",
    ),
    "column gone": (
        "CREATE TABLE games (game_id TEXT PRIMARY KEY, canonical_history TEXT)",
        "INSERT INTO games VALUES ('g', '[1, 2]')",
        "ALTER TABLE games DROP COLUMN canonical_history",
    ),
    "result gone": (
        "CREATE TABLE games (game_id TEXT PRIMARY KEY, winner INTEGER)",
        "INSERT INTO games VALUES ('g', 1)",
        "UPDATE games SET winner = NULL",
    ),
}


@pytest.mark.parametrize("case", RECORD_CASES)
def test_database_that_lost_a_record_does_not_replace_its_copy(tmp_path: Path, case: str) -> None:
    create, insert, lose = RECORD_CASES[case]
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst)
    with closing(sqlite3.connect(src / "a.db", isolation_level=None)) as conn:
        conn.execute(create)
        conn.execute(insert)
        assert syncer.sync_now() is True
        before = (dst / "a.db").read_bytes()
        conn.execute(lose)
        assert syncer.sync_now() is True

    assert (dst / "a.db").read_bytes() == before
    assert len(list(dst.iterdir())) == 2


def test_later_changes_to_a_game_keep_one_copy(tmp_path: Path) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst)
    with closing(sqlite3.connect(src / "a.db", isolation_level=None)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, created_at TEXT, winner INTEGER)")
        conn.execute("INSERT INTO games VALUES ('g1', 'monday', NULL)")
        assert syncer.sync_now() is True
        # A reader on disk may switch the copy to WAL and close it again
        with closing(sqlite3.connect(dst / "a.db")) as reader:
            reader.execute("PRAGMA journal_mode=WAL")
        conn.execute("UPDATE games SET winner = 2")
        conn.execute("ALTER TABLE games ADD COLUMN quality_score REAL")
        conn.execute("INSERT INTO games VALUES ('g2', 'tuesday', 1, 0.5)")
        assert syncer.sync_now() is True

    assert [p.name for p in dst.iterdir()] == ["a.db"]
    with closing(sqlite3.connect(dst / "a.db")) as conn:
        assert conn.execute("SELECT winner FROM games ORDER BY game_id").fetchall() == [(2,), (1,)]


@pytest.mark.timeout(20)
def test_locked_database_does_not_hold_up_the_other_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    _create_games_db(src / "a.db", ["g1"])
    (src / "b.jsonl").write_text("g1\n")
    monkeypatch.setattr(ramdrive, "_BACKUP_TIMEOUT", 0.3)
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst)

    with closing(sqlite3.connect(src / "a.db", isolation_level=None)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        assert syncer.sync_now() is False
        assert [p.name for p in dst.iterdir()] == ["b.jsonl"]
        writer.execute("ROLLBACK")

    assert syncer.sync_now() is True
    assert sorted(p.name for p in dst.iterdir()) == ["a.db", "b.jsonl"]


def test_unexpected_error_does_not_end_the_background_copy(tmp_path: Path) -> None:
    src = tmp_path / "ram"
    src.mkdir()
    second_time = threading.Event()
    calls: list[bool] = []

    def fails_once(source: Path, target: Path, ok: bool) -> None:
        calls.append(ok)
        if len(calls) == 1:
            raise KeyError("unexpected")
        second_time.set()

    syncer = RamdriveSyncer(source_dir=src, target_dir=tmp_path / "disk", interval=0.01, on_complete=fails_once)
    syncer.start()
    try:
        assert second_time.wait(timeout=5)
    finally:
        syncer.stop(final_sync=False)


def test_games_from_game_replay_db_keep_one_copy(tmp_path: Path) -> None:
    """The real tables: a game is checked later, and another one is added."""
    from app.db.game_replay import SCHEMA_SQL

    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    syncer = RamdriveSyncer(source_dir=src, target_dir=dst)
    insert = (
        "INSERT INTO games (game_id, board_type, num_players, created_at, game_status, total_moves, total_turns, "
        "schema_version) VALUES (?, 'square8', 2, 'monday', 'active', 0, 0, 1)"
    )
    with closing(sqlite3.connect(src / "a.db", isolation_level=None)) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute(insert, ("g1",))
        assert syncer.sync_now() is True
        conn.execute("UPDATE games SET game_status = 'completed', winner = 1, total_moves = 9, metadata_json = '{}'")
        conn.execute("UPDATE games SET parity_status = 'passed'")
        conn.execute(insert, ("g2",))
        assert syncer.sync_now() is True

    assert [p.name for p in dst.iterdir()] == ["a.db"]
    assert set(_read_ids(dst / "a.db")) == {"g1", "g2"}


def test_overlapping_source_and_target_never_copy_onto_self_or_copies_of_copies(
    tmp_path: Path,
) -> None:
    # Case 1: target inside source.
    src1 = tmp_path / "case1"
    dst1 = src1 / "backup"
    src1.mkdir()
    (src1 / "games.jsonl").write_bytes(b'{"game_id": "c1"}\n')

    syncer1 = RamdriveSyncer(source_dir=src1, target_dir=dst1, patterns=["*.jsonl"])
    assert syncer1.sync_now() is True
    assert syncer1.sync_now() is True
    assert (dst1 / "games.jsonl").read_bytes() == b'{"game_id": "c1"}\n'
    assert not (dst1 / "backup").exists()

    # Case 2: source inside target (including nested folder matching source name).
    dst2 = tmp_path / "case2"
    src2 = dst2 / "ram"
    (src2 / "ram").mkdir(parents=True)
    (src2 / "games.jsonl").write_bytes(b'{"game_id": "c2"}\n')
    (src2 / "ram" / "games.jsonl").write_bytes(b'{"game_id": "nested"}\n')

    syncer2 = RamdriveSyncer(source_dir=src2, target_dir=dst2, patterns=["*.jsonl"])
    assert syncer2.sync_now() is True
    assert syncer2.sync_now() is True
    assert (dst2 / "games.jsonl").read_bytes() == b'{"game_id": "c2"}\n'
    # Nested ram/games.jsonl must not overwrite src2/games.jsonl.
    assert (src2 / "games.jsonl").read_bytes() == b'{"game_id": "c2"}\n'

    # Case 3: source == target.
    same = tmp_path / "case3"
    same.mkdir()
    (same / "games.jsonl").write_bytes(b'{"game_id": "c3"}\n')
    syncer3 = RamdriveSyncer(source_dir=same, target_dir=same, patterns=["*.jsonl"])
    assert syncer3.sync_now() is True
    assert [p.name for p in same.glob("*.jsonl")] == ["games.jsonl"]
    assert (same / "games.jsonl").read_bytes() == b'{"game_id": "c3"}\n'


def test_start_stop_and_stats_interface(tmp_path: Path) -> None:
    src = tmp_path / "ram"
    dst = tmp_path / "disk"
    src.mkdir()
    (src / "games.jsonl").write_bytes(b'{"game_id": "final"}\n')

    completed: list[tuple[Path, Path, bool]] = []
    syncer = RamdriveSyncer(
        source_dir=src,
        target_dir=dst,
        interval=60,
        patterns=["*.jsonl"],
        on_complete=lambda s, t, ok: completed.append((s, t, ok)),
    )
    syncer.start()
    syncer.stop(final_sync=True)

    assert syncer._thread is None
    assert (dst / "games.jsonl").read_bytes() == b'{"game_id": "final"}\n'
    assert completed == [(src, dst, True)]
    stats = syncer.stats
    assert stats["sync_count"] == 1
    assert stats["error_count"] == 0
    assert stats["last_sync_time"] > 0
    assert stats["source_dir"] == str(src)
    assert stats["target_dir"] == str(dst)
    assert stats["interval"] == 60
