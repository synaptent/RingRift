from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Ensure app.* and scripts.* imports resolve when running pytest from repo root.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import scripts.generate_canonical_selfplay as gcs


def test_merge_distributed_dbs_archives_existing_dest_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest_db = tmp_path / "canonical_square8.db"
    dest_db.write_text("old_db")
    sources = [tmp_path / "host1.db", tmp_path / "host2.db"]
    merged = []

    def fake_merge(source: Path, dest: Path, replay: object) -> tuple[int, str | None]:
        merged.append(source)
        dest.write_text("merged_db")
        return 3, None if source == sources[0] else "2 games fail the replay check"

    monkeypatch.setattr(gcs, "merge_pulled", fake_merge)

    result = gcs.merge_distributed_dbs(source_dbs=sources, dest_db=dest_db, reset_db=True)

    archived_path = Path(result["archived_previous_db"])
    assert archived_path.read_text() == "old_db"
    assert dest_db.read_text() == "merged_db"
    assert merged == sources
    assert result["games_merged"] == 6
    # Not everything got in, so the result isn't good
    assert result["returncode"] == 1
    assert result["problems"] == {str(sources[1]): "2 games fail the replay check"}

    monkeypatch.setattr(gcs, "merge_pulled", lambda *_args: (1, None))
    assert gcs.merge_distributed_dbs(source_dbs=sources, dest_db=dest_db, reset_db=False)["returncode"] == 0
