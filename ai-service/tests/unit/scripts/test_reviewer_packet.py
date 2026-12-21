"""Reviewer evidence should survive packaging and failures should preserve previous output."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("reviewer_packet", ROOT / "scripts/build_reviewer_packet.py")
packet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packet)


def test_includes_all_checked_in_evidence_and_original_snapshot_date(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["packet", "--out", str(tmp_path)])
    assert packet.main() == 0
    files = tmp_path / "files"
    evidence = json.loads((ROOT / "docs/data/results_evidence_manifest.json").read_text())
    for item in evidence["checked_in_sources"]:
        assert (files / item).read_bytes() == (ROOT / item).read_bytes()
    # The index must show the original training-results date (not a refresh date).
    # evidence["as_of"] is the manifest review date; training_as_of is the snapshot date.
    index = (tmp_path / "PACKET_INDEX.md").read_text()
    assert f"Training results as of `{evidence['training_as_of']}`" in index


def test_missing_or_unsafe_source_fails_before_clean(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["packet", "--out", str(tmp_path), "--clean"])
    prior = tmp_path / "PACKET_INDEX.md"
    prior.write_text("previous")
    for invalid, error in (("missing-review-document.md", FileNotFoundError), ("../outside.txt", ValueError)):
        monkeypatch.setattr(packet, "_load_manifest", lambda path=invalid: {"must_read": [path]})
        with pytest.raises(error):
            packet.main()
        assert prior.read_text() == "previous"


def test_clean_rejects_unrelated_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["packet", "--out", str(tmp_path), "--clean"])
    existing = tmp_path / "keep"
    existing.write_text("unrelated")
    with pytest.raises(SystemExit):
        packet.main()
    assert existing.read_text() == "unrelated"
