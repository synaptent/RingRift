import json
import sqlite3
from app.training.canonical_sources import stable_database_digest
import os
import sys
from pathlib import Path

import pytest

# Ensure we can import from ai-service/ when pytest is invoked from repo root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.validate_canonical_training_sources import validate_canonical_sources


def _write_registry(
    path: Path,
    *,
    db_name: str,
    status: str,
    gate_summary: str,
) -> None:
    path.write_text(
        "\n".join(
            [
                "# Training Data Registry",
                "",
                "## Game Replay Databases",
                "",
                "| Database | Board Type | Players | Status | Gate Summary | Notes |",
                "| -------- | ---------- | ------- | ------ | ------------ | ----- |",
                f"| `{db_name}` | square8 | 2 | **{status}** | {gate_summary} | test |",
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_validate_canonical_sources_default_rejects_pending_gate(tmp_path: Path) -> None:
    registry_path = tmp_path / "TRAINING_DATA_REGISTRY.md"
    db_path = tmp_path / "data" / "games" / "canonical_square8.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(b"")  # existence is not required but keeps tests explicit

    gate_summary_name = "db_health.canonical_square8.json"
    gate_summary_path = tmp_path / gate_summary_name
    gate_summary_path.write_text(
        json.dumps(
            {
                "canonical_ok": True,
                "parity_gate": {"passed_canonical_parity_gate": True},
            }
        ),
        encoding="utf-8",
    )

    _write_registry(
        registry_path,
        db_name=db_path.name,
        status="pending_gate",
        gate_summary=gate_summary_name,
    )

    result = validate_canonical_sources(registry_path, [db_path])
    assert result["ok"] is False
    problems = "\n".join(result.get("problems", []))
    assert "pending_gate" in problems


def test_pending_gate_cannot_be_promoted_by_a_flag(tmp_path: Path) -> None:
    registry_path = tmp_path / "TRAINING_DATA_REGISTRY.md"
    db_path = tmp_path / "data" / "games" / "canonical_square8.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(b"")

    gate_summary_name = "db_health.canonical_square8.json"
    gate_summary_path = tmp_path / gate_summary_name
    gate_summary_path.write_text(
        json.dumps(
            {
                "canonical_ok": True,
                "parity_gate": {"passed_canonical_parity_gate": True},
            }
        ),
        encoding="utf-8",
    )

    _write_registry(
        registry_path,
        db_name=db_path.name,
        status="pending_gate",
        gate_summary=gate_summary_name,
    )

    result = validate_canonical_sources(
        registry_path,
        [db_path],
        allowed_statuses=["canonical", "pending_gate"],
    )
    assert result["ok"] is False


def test_validate_canonical_sources_finds_gate_summary_under_data_games(tmp_path: Path) -> None:
    registry_path = tmp_path / "TRAINING_DATA_REGISTRY.md"
    db_path = tmp_path / "data" / "games" / "canonical_square8.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(b"")

    gate_summary_name = "db_health.canonical_square8.json"
    gate_summary_path = tmp_path / "data" / "games" / gate_summary_name
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE games (id INTEGER)")
        conn.execute("INSERT INTO games VALUES (1)")
    digest = stable_database_digest(db_path)
    assert digest
    evidence = {"games_checked": 1, "non_canonical_games": 0}
    gate_summary_path.write_text(json.dumps({
        "canonical_ok": True, "db_sha256": digest, "board_type": "square8", "num_players": 2,
        "canonical_config": evidence, "canonical_history": evidence,
        "parity_gate": {"passed_canonical_parity_gate": True, "total_games_checked": 1}
    }))

    _write_registry(
        registry_path,
        db_name=db_path.name,
        status="canonical",
        gate_summary=gate_summary_name,
    )

    result = validate_canonical_sources(registry_path, [db_path])
    assert result["ok"] is True
    with sqlite3.connect(db_path) as conn:
        conn.execute("INSERT INTO games VALUES (2)")
    assert not validate_canonical_sources(registry_path, [db_path])["ok"]
    gate_summary_path.unlink()
    assert not validate_canonical_sources(registry_path, [db_path])["ok"]


def test_validate_canonical_sources_rejects_failed_canonical_gate(tmp_path: Path) -> None:
    registry_path = tmp_path / "TRAINING_DATA_REGISTRY.md"
    db_path = tmp_path / "data" / "games" / "canonical_square8.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(b"")

    gate_summary_name = "db_health.canonical_square8.json"
    gate_summary_path = tmp_path / gate_summary_name
    gate_summary_path.write_text(
        json.dumps(
            {
                "canonical_ok": False,
                "parity_gate": {"passed_canonical_parity_gate": True},
            }
        ),
        encoding="utf-8",
    )

    _write_registry(
        registry_path,
        db_name=db_path.name,
        status="canonical",
        gate_summary=gate_summary_name,
    )

    result = validate_canonical_sources(registry_path, [db_path])
    assert result["ok"] is False
    problems = "\n".join(result.get("problems", []))
    assert "failed canonical gate" in problems


def test_validate_canonical_sources_rejects_parity_gate_fallback(tmp_path: Path) -> None:
    registry_path = tmp_path / "TRAINING_DATA_REGISTRY.md"
    db_path = tmp_path / "data" / "games" / "canonical_square8.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(b"")

    gate_summary_name = "parity_gate.square8.json"
    gate_summary_path = tmp_path / gate_summary_name
    gate_summary_path.write_text(
        json.dumps(
            {
                "passed_canonical_parity_gate": False,
            }
        ),
        encoding="utf-8",
    )

    _write_registry(
        registry_path,
        db_name=db_path.name,
        status="canonical",
        gate_summary=gate_summary_name,
    )

    result = validate_canonical_sources(registry_path, [db_path])
    assert result["ok"] is False
    problems = "\n".join(result.get("problems", []))
    assert "failed parity gate" in problems


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_stable_database_digest_rejects_symlink_target_sidecars(tmp_path: Path, suffix: str) -> None:
    """A symlinked DB whose resolved target has a non-empty -wal/-journal must fail closed."""
    target_dir = tmp_path / "target"
    link_dir = tmp_path / "link"
    target_dir.mkdir()
    link_dir.mkdir()

    real_db = target_dir / "real.db"
    with sqlite3.connect(real_db) as conn:
        conn.execute("CREATE TABLE games (id INTEGER)")
        conn.execute("INSERT INTO games VALUES (1)")
    alias = link_dir / "alias.db"
    alias.symlink_to(real_db)

    assert stable_database_digest(alias) is not None
    Path(f"{real_db}{suffix}").write_bytes(b"PENDING-DATA")
    assert stable_database_digest(alias) is None


def test_load_gate_summary_handles_non_utf8_and_non_dict_json(tmp_path: Path) -> None:
    from app.training.canonical_sources import load_gate_summary

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00invalid")
    assert load_gate_summary(tmp_path, bad_utf8.name) is None

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    assert load_gate_summary(tmp_path, list_json.name) is None


def test_parse_registry_handles_directory_and_non_utf8(tmp_path: Path) -> None:
    from app.training.canonical_sources import parse_registry

    dir_reg = tmp_path / "reg_dir"
    dir_reg.mkdir()
    assert parse_registry(dir_reg) == {}

    bad_reg = tmp_path / "bad_reg.md"
    bad_reg.write_bytes(b"\xff\xfe\x00")
    assert parse_registry(bad_reg) == {}


def test_check_database_parity_status_closes_connection_on_query_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.training import canonical_sources

    closed = False

    class _FailingConn:
        def cursor(self):
            return self

        def execute(self, *_args, **_kwargs):
            raise sqlite3.OperationalError("boom")

        def close(self):
            nonlocal closed
            closed = True

    monkeypatch.setattr(canonical_sources, "open_readonly_sqlite", lambda _p: _FailingConn())
    passed, reason = canonical_sources.check_database_parity_status(tmp_path / "any.db")
    assert passed is False
    assert "boom" in reason
    assert closed is True
