"""Regression tests for online_learning route validation and path safety."""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes import online_learning


def _make_client() -> TestClient:
    app = FastAPI()
    app.include_router(online_learning.router, prefix="/api")
    return TestClient(app)


@pytest.mark.parametrize("path", ["hex8/2", "hex8/2?games=200", "unknown_board/9"])
def test_validate_merge_is_retired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    monkeypatch.chdir(tmp_path)
    shadow_dir = tmp_path / "models/shadow"
    shadow_dir.mkdir(parents=True)
    (shadow_dir / "hex8_2p_online.pth").write_bytes(b"shadow")
    (tmp_path / "models/canonical_hex8_2p.pth").write_bytes(b"canonical")

    resp = _make_client().post(f"/api/online-learning/validate_merge/{path}")
    assert resp.status_code == 410
    assert resp.json() == {"detail": "The comparison of shadow models is retired"}


@pytest.mark.parametrize("name", ["iterdir", "stat"])
def test_list_shadow_models_fails_rather_than_shorten_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    shadow_dir = tmp_path / "shadow"
    shadow_dir.mkdir()
    unreadable = shadow_dir / "hex8_2p_online.pth"
    unreadable.write_bytes(b"kept")
    original = getattr(Path, name)

    def refuse(self: Path, *args, **kwargs):
        if self == (shadow_dir if name == "iterdir" else unreadable):
            raise PermissionError(str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(online_learning, "SHADOW_MODEL_DIR", shadow_dir)
    monkeypatch.setattr(Path, name, refuse)

    app = FastAPI()
    app.include_router(online_learning.router, prefix="/api")
    resp = TestClient(app, raise_server_exceptions=False).get("/api/online-learning/shadow_models")
    assert resp.status_code == 500


def test_list_shadow_models_skips_vanished_files_without_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shadow_dir = tmp_path / "shadow"
    shadow_dir.mkdir()
    kept = shadow_dir / "hex8_2p_online.pth"
    kept.write_bytes(b"kept")
    vanished = shadow_dir / "square8_2p_online.pth"
    vanished.write_bytes(b"gone")

    orig_stat = Path.stat

    def racing_stat(self: Path, *args, **kwargs):
        if self == vanished:
            raise FileNotFoundError(str(self))
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(online_learning, "SHADOW_MODEL_DIR", shadow_dir)
    monkeypatch.setattr(Path, "stat", racing_stat)

    client = _make_client()
    resp = client.get("/api/online-learning/shadow_models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert [m["name"] for m in body["models"]] == ["hex8_2p_online.pth"]


def test_list_shadow_models_skips_directories_and_sorts_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shadow_dir = tmp_path / "shadow"
    shadow_dir.mkdir()
    (shadow_dir / "square8_2p_online.pth").write_bytes(b"sq8")
    (shadow_dir / "hex8_2p_online.pth").write_bytes(b"hex8")
    (shadow_dir / "dir_online.pth").mkdir()
    target_dir = tmp_path / "other_dir"
    target_dir.mkdir()
    (shadow_dir / "link_dir_online.pth").symlink_to(target_dir, target_is_directory=True)
    target_file = tmp_path / "real_model.pth"
    target_file.write_bytes(b"linked")
    (shadow_dir / "alias_online.pth").symlink_to(target_file)

    monkeypatch.setattr(online_learning, "SHADOW_MODEL_DIR", shadow_dir)

    resp = _make_client().get("/api/online-learning/shadow_models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 3
    assert [m["name"] for m in body["models"]] == [
        "alias_online.pth",
        "hex8_2p_online.pth",
        "square8_2p_online.pth",
    ]
