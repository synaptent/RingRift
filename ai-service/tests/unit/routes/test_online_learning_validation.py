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


def test_model_path_helpers_reject_traversal_and_invalid_configs() -> None:
    for bad_board in ("../../etc/passwd", "../hex8", "unknown_board", "hex8/sub"):
        with pytest.raises(ValueError, match="board_type"):
            online_learning._get_shadow_model_path(bad_board, 2)
        with pytest.raises(ValueError, match="board_type"):
            online_learning._get_canonical_model_path(bad_board, 2)

    for bad_players in (0, 1, 5, -2, True):
        with pytest.raises(ValueError, match="num_players"):
            online_learning._get_shadow_model_path("hex8", bad_players)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="num_players"):
            online_learning._get_canonical_model_path("hex8", bad_players)  # type: ignore[arg-type]


def test_validate_merge_rejects_invalid_board_players_and_unbounded_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(online_learning, "SHADOW_MODEL_DIR", tmp_path / "shadow")
    client = _make_client()

    # Invalid board_type (including traversal-like segment) must return 422 before filesystem lookup.
    r1 = client.post("/api/online-learning/validate_merge/..%2F..%2Fetc/2")
    assert r1.status_code in (400, 404, 422)
    r2 = client.post("/api/online-learning/validate_merge/invalid_board/2")
    assert r2.status_code == 422

    # Out-of-range num_players must return 422.
    for bad_np in (0, 1, 5, -1):
        resp = client.post(f"/api/online-learning/validate_merge/hex8/{bad_np}")
        assert resp.status_code == 422

    # Zero, negative, or oversized games query parameter must return 422.
    for bad_games in (0, -5, 201, 1000000):
        resp = client.post(f"/api/online-learning/validate_merge/hex8/2?games={bad_games}")
        assert resp.status_code == 422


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
