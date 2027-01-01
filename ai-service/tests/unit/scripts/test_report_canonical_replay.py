"""Replay report bounds with synthetic metadata only, no games or training."""

import sqlite3
from contextlib import closing

import pytest

from scripts import report_canonical_replay as cli


@pytest.fixture
def reports(tmp_path, monkeypatch):
    paths = []
    for name in ("first", "second"):
        path = tmp_path / f"{name}.db"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE games (game_id TEXT, replay_filter_version INTEGER)")
            conn.executemany(
                "INSERT INTO games VALUES (?, ?)",
                [
                    (f"{name}-current", cli.REPLAY_FILTER_VERSION),
                    (f"{name}-unchecked", None),
                    (f"{name}-older", cli.REPLAY_FILTER_VERSION - 1),
                ],
            )
        paths.append(path)

    seen = []

    def record(conn, game_id):
        assert conn.execute("PRAGMA query_only").fetchone() == (1,)
        seen.append(game_id)
        return None

    monkeypatch.setattr(cli, "find_problem", record)
    return paths, seen


@pytest.mark.parametrize("limit", [-1, -100, 1 << 63])
def test_cli_rejects_out_of_range_before_any_replay(reports, capsys, monkeypatch, limit):
    paths, seen = reports
    monkeypatch.setattr(cli, "_open_read_only", lambda _: pytest.fail("unexpected database access"))
    with pytest.raises(SystemExit) as exc:
        cli.main([*map(str, paths), "--replay", str(limit)])
    assert exc.value.code == 2
    assert seen == []
    output = capsys.readouterr()
    assert "--replay" in output.err
    assert output.out == ""


@pytest.mark.parametrize("limit", [-1, 1 << 63])
def test_report_cannot_bypass_limit_check(reports, limit):
    paths, seen = reports
    with pytest.raises(ValueError, match="replay"):
        cli.report(paths[0], replay=limit)
    assert seen == []


@pytest.mark.parametrize("limit", [0, 1, 2, (1 << 63) - 1])
def test_limit_applies_per_database_only_to_eligible_games(reports, capsys, limit):
    paths, seen = reports
    assert cli.main([*map(str, paths), "--replay", str(limit)]) == 0
    for name in ("first", "second"):
        matches = [key for key in seen if key.startswith(name)]
        assert len(matches) == min(2, limit)
        assert set(matches) <= {f"{name}-older", f"{name}-unchecked"}
    output = capsys.readouterr()
    assert output.out.count("1 games passed the check, 1 passed another version of it, 1 not checked") == 2
    assert output.out.count("replayed ") == (2 if limit else 0)


def test_legacy_table_is_summary_only_by_default(reports, tmp_path, capsys):
    _, seen = reports
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE games (game_id TEXT)")
        conn.executemany("INSERT INTO games VALUES (?)", [("old-1",), ("old-2",)])
    assert cli.main([str(path)]) == 0
    assert "2 not checked" in capsys.readouterr().out
    assert seen == []
    assert cli.main([str(path), "--replay", "1"]) == 0
    assert len(seen) == 1 and seen[0] in {"old-1", "old-2"}
