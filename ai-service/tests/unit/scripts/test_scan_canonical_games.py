"""Regression tests for scripts/scan_canonical_games.py."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from scripts import scan_canonical_games as scanner


def _create_source_db(db_path: Path) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER)")
        conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER)")
        conn.commit()


@pytest.mark.parametrize(
    "payload",
    [
        [1, 2, 3],
        {"scanned_dbs": "not-a-list"},
        {"scanned_dbs": [123]},
        {"validated_games": ["not-a-dict"]},
        {"validated_games": {"g1": 99}},
        {"migrated_count": True},
        {"error_count": -1},
        {"last_checkpoint": 42},
    ],
)
def test_load_state_and_from_dict_reject_corrupt_json_shapes(
    tmp_path: Path, payload: object
) -> None:
    """Malformed state JSON must fail validation in from_dict() and return None from load_state()."""
    state_file = tmp_path / "scan_state.json"
    state_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises((ValueError, TypeError)):
        scanner.ScanState.from_dict(payload)  # type: ignore[arg-type]

    assert scanner.load_state(state_file) is None


def test_load_state_valid_roundtrip(tmp_path: Path) -> None:
    """Negative control: valid ScanState saves and reloads verbatim."""
    state_file = tmp_path / "scan_state.json"
    original = scanner.ScanState(
        scanned_dbs=["/tmp/a.db"],
        validated_games={"g1": "canonical"},
        migrated_count=1,
        error_count=0,
    )
    scanner.save_state(original, state_file)
    reloaded = scanner.load_state(state_file)
    assert reloaded is not None
    assert reloaded.scanned_dbs == ["/tmp/a.db"]
    assert reloaded.validated_games == {"g1": "canonical"}
    assert reloaded.migrated_count == 1
    assert reloaded.error_count == 0


def test_discover_source_databases_skips_db_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """discover_source_databases must skip *.db directories without probing them via SQLite."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    (src_dir / "folder_named.db").mkdir()
    _create_source_db(src_dir / "canonical_square8_2p.db")
    good_db = src_dir / "selfplay_games.db"
    _create_source_db(good_db)

    probed: list[Path] = []
    real_has_tables = scanner.has_games_tables

    def _spy(path: Path) -> bool:
        probed.append(path)
        return real_has_tables(path)

    monkeypatch.setattr(scanner, "has_games_tables", _spy)

    found = scanner.discover_source_databases([src_dir])
    assert found == [good_db]
    assert (src_dir / "folder_named.db") not in probed


def test_run_scanner_and_main_validate_numeric_bounds_and_paths(tmp_path: Path) -> None:
    """CLI and run_scanner reject invalid batch_size, checkpoint_interval, and file/dir mismatches."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    target_dir = tmp_path / "targets"
    target_file = tmp_path / "target_file"
    target_file.write_text("occupied", encoding="utf-8")
    state_dir = tmp_path / "state_dir"
    state_dir.mkdir()
    state_file = tmp_path / "state.json"

    for bad_val in (0, -5, True):
        with pytest.raises(ValueError, match="batch_size"):
            scanner.run_scanner(
                scanner.ScanConfig(
                    source_dirs=[src_dir],
                    target_dir=target_dir,
                    state_file=state_file,
                    batch_size=bad_val,  # type: ignore[arg-type]
                )
            )
        with pytest.raises(ValueError, match="checkpoint_interval"):
            scanner.run_scanner(
                scanner.ScanConfig(
                    source_dirs=[src_dir],
                    target_dir=target_dir,
                    state_file=state_file,
                    checkpoint_interval=bad_val,  # type: ignore[arg-type]
                )
            )

    for bad_argv in (
        ["--source-dirs", str(src_dir), "--target-dir", str(target_dir), "--batch-size", "0"],
        ["--source-dirs", str(src_dir), "--target-dir", str(target_dir), "--checkpoint-interval", "0"],
        ["--source-dirs", str(src_dir), "--target-dir", str(target_file)],
        ["--source-dirs", str(src_dir), "--target-dir", str(target_dir), "--state-file", str(state_dir)],
    ):
        with pytest.raises(SystemExit) as exc:
            scanner.main(bad_argv)
        assert exc.value.code == 2

    # Negative control: valid dry-run succeeds cleanly and leaves state_file unwritten.
    rc = scanner.main(
        [
            "--source-dirs",
            str(src_dir),
            "--target-dir",
            str(target_dir),
            "--state-file",
            str(state_file),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not state_file.exists()
