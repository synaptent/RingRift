"""Tests for the public model artifact audit gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import audit_public_model_artifacts as audit


def test_audit_accepts_config_metadata_and_matching_sidecar(monkeypatch, tmp_path: Path) -> None:
    model = tmp_path / "models" / "canonical_square8_2p.pth"
    model.parent.mkdir()
    model.write_bytes(b"checkpoint")
    Path(f"{model}.sha256").write_text("abc123  canonical_square8_2p.pth\n")

    monkeypatch.setattr(audit, "compute_model_checksum", lambda _: "abc123")
    monkeypatch.setattr(
        audit,
        "safe_load_checkpoint",
        lambda *_args, **_kwargs: {
            "_versioning_metadata": {
                "architecture_version": "v2.0.0",
                "model_class": "RingRiftCNN_v2",
                "config": {"board_type": "square8", "num_players": 2},
                "board_type": "",
                "num_players": 0,
            },
            "model_state_dict": {},
        },
    )

    result = audit.audit_artifact(
        tmp_path,
        "square8_2p",
        "models/canonical_square8_2p.pth",
        "square8",
        2,
    )

    assert result.ok
    assert result.board_type == "square8"
    assert result.num_players == 2
    assert any("top-level metadata board_type is empty" in w for w in result.warnings)


def test_audit_infers_players_from_value_head_when_metadata_is_empty(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class FakeTensor:
        shape = (2, 128)

    model = tmp_path / "models" / "canonical_hex8_2p.pth"
    model.parent.mkdir()
    model.write_bytes(b"checkpoint")
    Path(f"{model}.sha256").write_text("def456  canonical_hex8_2p.pth\n")

    monkeypatch.setattr(audit, "compute_model_checksum", lambda _: "def456")
    monkeypatch.setattr(
        audit,
        "safe_load_checkpoint",
        lambda *_args, **_kwargs: {
            "_versioning_metadata": {
                "architecture_version": "v2.0.0",
                "model_class": "HexNeuralNet_v2",
                "config": {"board_type": "hex8"},
                "board_type": "",
                "num_players": 0,
            },
            "model_state_dict": {"value_fc2.weight": FakeTensor()},
        },
    )

    result = audit.audit_artifact(
        tmp_path,
        "hex8_2p",
        "models/canonical_hex8_2p.pth",
        "hex8",
        2,
    )

    assert result.ok
    assert result.num_players == 2
    assert any("value-head width inference=2" in w for w in result.warnings)


def test_audit_rejects_checksum_mismatch(monkeypatch, tmp_path: Path) -> None:
    model = tmp_path / "models" / "canonical_square8_2p.pth"
    model.parent.mkdir()
    model.write_bytes(b"checkpoint")
    Path(f"{model}.sha256").write_text("expected  canonical_square8_2p.pth\n")

    monkeypatch.setattr(audit, "compute_model_checksum", lambda _: "actual")
    monkeypatch.setattr(audit, "safe_load_checkpoint", lambda *_args, **_kwargs: {})

    result = audit.audit_artifact(
        tmp_path,
        "square8_2p",
        "models/canonical_square8_2p.pth",
        "square8",
        2,
    )

    assert not result.ok
    assert any("checksum mismatch" in error for error in result.errors)
    assert not result.checkpoint_loads


def test_published_audit_distinguishes_a_local_pair_from_the_release(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    release = json.loads(audit.RELEASE_MANIFEST.read_text())["artifacts"]
    digests = {}
    metadata = {}
    loaded = []
    for key, (path, _, _) in audit.DEFAULT_ARTIFACTS.items():
        model = tmp_path / path
        model.parent.mkdir(exist_ok=True)
        model.write_bytes(b"synthetic")
        metadata[model] = release[key]
        digests[model] = release[key]["sha256"]
        Path(f"{model}.sha256").write_text(digests[model])

    def load(path, **kwargs):
        loaded.append(path)
        return {"_versioning_metadata": metadata[path]}

    monkeypatch.setattr(audit, "compute_model_checksum", digests.__getitem__)
    monkeypatch.setattr(audit, "safe_load_checkpoint", load)
    args = ["--root", str(tmp_path), "--json"]
    assert audit.main([*args, "--published"]) == 0
    rows = {row["config_key"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["hex8_2p"]["ok"] and rows["hex8_2p"]["quarantined"] is True
    assert rows["square8_2p"]["ok"] and rows["square8_2p"]["quarantined"] is False
    assert audit.main(["--root", str(tmp_path), "--published"]) == 0
    report = capsys.readouterr().out
    assert "OK (quarantined) hex8_2p" in report
    assert "OK square8_2p" in report

    other = tmp_path / "models/canonical_square8_2p.pth"
    digests[other] = "a" * 64
    Path(f"{other}.sha256").write_text(digests[other])
    assert audit.main(args) == 0  # The local audit still accepts a different checkpoint.
    capsys.readouterr()

    loaded.clear()
    assert audit.main([*args, "--published"]) == 1
    rows = {row["config_key"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["hex8_2p"]["ok"]
    assert rows["square8_2p"]["sidecar_matches"]
    assert not rows["square8_2p"]["ok"]
    assert rows["square8_2p"]["published_sha256"] == release["square8_2p"]["sha256"]
    assert other not in loaded


def test_quarantine_follows_file_bytes_not_filename_or_sidecar(tmp_path, monkeypatch) -> None:
    model = tmp_path / "model.pth"
    model.write_bytes(b"replacement")
    sidecar = Path(f"{model}.sha256")
    sidecar.write_text("old")
    monkeypatch.setattr(audit, "QUARANTINED", {"old"})
    monkeypatch.setattr(audit, "compute_model_checksum", lambda _: "new")
    monkeypatch.setattr(audit, "safe_load_checkpoint", lambda *a, **kw: pytest.fail("unexpected load"))
    result = audit.audit_artifact(tmp_path, "hex8_2p", model.name, "hex8", 2)
    assert not result.ok
    assert result.quarantined is False
    monkeypatch.setattr(audit, "compute_model_checksum", lambda _: "old")
    sidecar.write_text("new")
    result = audit.audit_artifact(tmp_path, "hex8_2p", model.name, "hex8", 2)
    assert not result.ok
    assert result.quarantined is True
    missing = audit.audit_artifact(tmp_path, "hex8_2p", "absent.pth", "hex8", 2)
    assert not missing.ok
    assert missing.quarantined is None


@pytest.mark.parametrize(
    "change", [None, {"sha256": None}, {"sha256": "bad"}, {"board_type": "hex8"}]
)
def test_invalid_release_entry_never_falls_back_to_local_audit(
    tmp_path: Path, monkeypatch, change
) -> None:
    manifest = json.loads(audit.RELEASE_MANIFEST.read_text())
    if change is None:
        del manifest["artifacts"]["square8_2p"]
    else:
        manifest["artifacts"]["square8_2p"].update(change)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(audit, "RELEASE_MANIFEST", path)
    with pytest.raises(SystemExit) as exc:
        audit.main(["--published", "--root", str(tmp_path)])
    assert exc.value.code == 2
